//! The video stitch on the GPU (feature `gpu`). The shader (video.wgsl) does the steps of
//! [`FrameStitcher::stitch_yuv420_full`] for each frame: the grid of the lens positions, the colour gains of the grid
//! points, the seam blend and the colour fusion. The result is not the same to the byte: approximately 0.04 % of the
//! bytes are different by 1 (a different rounding).
//!
//! The seam flow and the fusion solve stay on the processor. For each frame, the GPU gets the lens planes (two R8
//! textures: one bilinear sample is one `textureGather`) and one buffer with the rotations, the seam flow and the
//! colour gains. One kernel makes a block of 8 x 2 luma pixels and its 4 chroma pixels.
//!
//! The GPU gives the output of a frame one call later: thus the processor sends frame n and copies out frame n - 1
//! while the GPU stitches. Two read buffers hold the two frames.

use std::sync::{mpsc, Mutex, PoisonError};

use super::{FlatView, FrameFlow, FrameFusion, FrameRotation, FrameStitcher};
use crate::blend::{H as GH, W as GW};
use crate::error::{invalid, unsupported, Result};
use crate::gpu::{lost, Fail};
use crate::seamflow::SeamFlow;

/// The most row rotations of a lens (the CLI uses 5).
const MAX_ROWS: usize = 64;
/// The floats of one 200 x 100 map of the seam flow or of the colour gains.
const MAP: usize = GW * GH;
/// The fields of the frame buffer before the maps (see video.wgsl).
const F_MAPS: usize = 32;
/// The field of the view matrix of a flat output.
const F_VIEW: usize = 16;
const F_PANINI: usize = 25;

/// The video stitch on a GPU, for the frames of one [`FrameStitcher`]. Make it with [`FrameStitcher::gpu_video`].
pub struct GpuVideo {
    device: wgpu::Device,
    queue: wgpu::Queue,
    name: String,
    /// The output width, the output height and the lens size of the frame stitcher.
    size: (usize, usize, usize),
    pipelines: [wgpu::ComputePipeline; 3],
    luma: wgpu::Texture,
    chroma: wgpu::Texture,
    frame: wgpu::Buffer,
    out: wgpu::Buffer,
    /// Two read buffers: the GPU fills one while the processor copies the other.
    read: [wgpu::Buffer; 2],
    bind: wgpu::BindGroup,
    /// The frame that the GPU stitches now. The next call gives its output.
    pending: Mutex<Option<Pending>>,
}

/// A frame on the GPU, with the output buffer that it goes into.
struct Pending {
    slot: usize,
    out: Vec<u8>,
    submission: wgpu::SubmissionIndex,
    mapped: mpsc::Receiver<std::result::Result<(), wgpu::BufferAsyncError>>,
}

impl GpuVideo {
    /// The name of the GPU.
    pub fn name(&self) -> &str {
        &self.name
    }
}

impl FrameStitcher {
    /// The video stitch on the fastest GPU, for [`FrameStitcher::stitch_yuv420_gpu`]. The error is
    /// [`crate::Error::Unsupported`] with the reason when there is no GPU for it (also when the environment variable
    /// `INSTA360_STITCH_NO_GPU` is set): then use [`FrameStitcher::stitch_yuv420_full`].
    pub fn gpu_video(&self) -> Result<GpuVideo> {
        if std::env::var_os("INSTA360_STITCH_NO_GPU").is_some() {
            return unsupported("INSTA360_STITCH_NO_GPU is set");
        }
        self.gpu_video_with(false)
            .map_err(|fail| crate::Error::Unsupported(fail.to_string()))
    }

    /// A GPU that is a processor (a software adapter) is used only if `software`.
    pub(crate) fn gpu_video_with(&self, software: bool) -> std::result::Result<GpuVideo, Fail> {
        let (w, h) = (self.width, self.height());
        if !w.is_multiple_of(8) || !h.is_multiple_of(2) {
            return Err(Fail::Unavailable(format!(
                "the GPU needs an output width that is a multiple of 8, not {w}"
            )));
        }
        let (gw, gh) = (self.grid_cols.len(), self.grid_rows.len());
        // The head as in photo.wgsl, the sine and the cosine of the grid angles, the alpha map and the lens masks.
        let blend = self.model.blend.as_ref();
        let (Some(blend), Some(mut t)) = (blend, crate::photo_gpu::head(&self.model)) else {
            return Err(Fail::Unavailable("the GPU needs the seam blend".into()));
        };
        for (s, c) in self.grid_cols.iter().chain(&self.grid_rows) {
            t.extend([*s as f32, *c as f32]);
        }
        t.extend_from_slice(&blend.alpha);
        t.extend_from_slice(&blend.mask[0]);
        t.extend_from_slice(&blend.mask[1]);

        let (adapter, info) = crate::gpu::adapter(software)?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("video"),
            required_limits: adapter.limits(),
            // The performance hint gave the same time on an Intel N355 and on an RTX 4070 Ti, but 140 MB more memory
            // on the RTX 4070 Ti.
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            ..Default::default()
        }))
        .map_err(|e| Fail::Failed(e.to_string()))?;
        let lost = crate::gpu::lost_flag(&device);
        let scope = crate::gpu::Scopes::push(&device);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("video"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(include_str!("../lens.wgsl"), include_str!("../video.wgsl")).into(),
            ),
        });
        let entry = |binding: u32, ty: wgpu::BindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let storage = |binding: u32, read_only: bool| {
            entry(
                binding,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            )
        };
        let texture = |binding: u32| {
            entry(
                binding,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
            )
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("video"),
            entries: &[
                entry(
                    0,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                texture(1),
                storage(2, false),
                storage(3, false),
                storage(4, false),
                storage(5, true),
                storage(6, true),
                texture(7),
                entry(
                    8,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                ),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("video"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipelines = ["make_grid", "make_cells", "stitch"].map(|entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        let buffer = |label: &str, size: usize, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.next_multiple_of(4) as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let input = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let params = buffer(
            "params",
            32,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let values: Vec<u8> = [w, h, self.lens_size, self.step, gw, gh, 0, 0]
            .iter()
            .flat_map(|&v| (v as u32).to_le_bytes())
            .collect();
        queue.write_buffer(&params, 0, &values);
        let planes = |label: &str, size: usize, layers: u32| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size as u32,
                    height: size as u32,
                    depth_or_array_layers: layers,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        // Luma: lens 0, lens 1. Chroma: Cb of lens 0 and 1, then Cr of lens 0 and 1 (the order of the input frame).
        let luma = planes("luma", self.lens_size, 2);
        let chroma = planes("chroma", self.lens_size / 2, 4);
        let view = |t: &wgpu::Texture| {
            t.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            })
        };
        let (luma_view, chroma_view) = (view(&luma), view(&chroma));
        let edge = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("edge"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let grid = buffer("grid", gw * gh * 13 * 4, wgpu::BufferUsages::STORAGE);
        let cells = buffer("cells", gw * gh * 4, wgpu::BufferUsages::STORAGE);
        let table = buffer("table", t.len() * 4, input);
        let bytes: Vec<u8> = t.iter().flat_map(|v| v.to_le_bytes()).collect();
        queue.write_buffer(&table, 0, &bytes);
        let frame = buffer("frame", (F_MAPS + 10 * MAP + 18 * MAX_ROWS) * 4, input);
        let out = buffer(
            "out",
            self.output_frame_bytes(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let read = [0, 1].map(|_| {
            buffer(
                "read",
                self.output_frame_bytes(),
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            )
        });
        let resources = [
            params.as_entire_binding(),
            wgpu::BindingResource::TextureView(&luma_view),
            grid.as_entire_binding(),
            cells.as_entire_binding(),
            out.as_entire_binding(),
            table.as_entire_binding(),
            frame.as_entire_binding(),
            wgpu::BindingResource::TextureView(&chroma_view),
            wgpu::BindingResource::Sampler(&edge),
        ];
        let entries: Vec<wgpu::BindGroupEntry> = resources
            .into_iter()
            .enumerate()
            .map(|(binding, resource)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource,
            })
            .collect();
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("video"),
            layout: &layout,
            entries: &entries,
        });
        scope.finish(&lost)?;
        Ok(GpuVideo {
            device,
            queue,
            name: info.name,
            size: (w, h, self.lens_size),
            pipelines,
            luma,
            chroma,
            frame,
            out,
            read,
            bind,
            pending: Mutex::default(),
        })
    }

    /// As [`FrameStitcher::stitch_yuv420_full`], on the GPU (see [`FrameStitcher::gpu_video`]), one frame late: it
    /// starts the stitch of `src` into `out`, and gives the output of the frame before (`None` at the first frame).
    /// After the last frame, [`FrameStitcher::finish_gpu`] gives the last output. A frame can have at most 64 row
    /// rotations for each lens. Use one `GpuVideo` for one video, from one thread at a time: a call gives the frame
    /// of the call before.
    pub fn stitch_yuv420_gpu(
        &self,
        gpu: &GpuVideo,
        rotation: &FrameRotation,
        flow: Option<&FrameFlow>,
        fusion: Option<&FrameFusion>,
        src: &[u8],
        out: Vec<u8>,
    ) -> Result<Option<Vec<u8>>> {
        if self.flat {
            return invalid("this frame stitcher makes flat views");
        }
        self.stitch_gpu(gpu, None, rotation, flow, fusion, src, out)
    }

    /// As [`FrameStitcher::stitch_yuv420_gpu`], for a flat view directly from the lenses (see
    /// [`FrameStitcher::flat`]). The luma has a Catmull-Rom filter, or the mean of the pixel area where the
    /// lens has more detail than the picture.
    #[allow(clippy::too_many_arguments)]
    pub fn stitch_flat_gpu(
        &self,
        gpu: &GpuVideo,
        view: &FlatView,
        rotation: &FrameRotation,
        flow: Option<&FrameFlow>,
        fusion: Option<&FrameFusion>,
        src: &[u8],
        out: Vec<u8>,
    ) -> Result<Option<Vec<u8>>> {
        if !self.flat || !view.is_valid() {
            return invalid("a flat view needs a stitcher for flat views and a finite view");
        }
        self.stitch_gpu(gpu, Some(view), rotation, flow, fusion, src, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn stitch_gpu(
        &self,
        gpu: &GpuVideo,
        view: Option<&FlatView>,
        rotation: &FrameRotation,
        flow: Option<&FrameFlow>,
        fusion: Option<&FrameFusion>,
        src: &[u8],
        out: Vec<u8>,
    ) -> Result<Option<Vec<u8>>> {
        self.check_frame(rotation, src, &out)?;
        if gpu.size != (self.width, self.height(), self.lens_size) {
            return invalid("the GPU video was made for a frame stitcher of a different size");
        }
        if rotation.rows.iter().any(|rows| rows.len() > MAX_ROWS) {
            return invalid(format!(
                "the GPU takes at most {MAX_ROWS} row rotations of a lens"
            ));
        }
        let seam =
            flow.and_then(|flow| Some(SeamFlow::from_flows(&self.model, self.strips()?, &flow.0)));
        // The frame buffer: the centre rotation, the flags, the seam flow, the gains and the row rotations.
        let mut f = vec![0f32; F_MAPS];
        for (r, row) in rotation.centre.iter().enumerate() {
            for (c, v) in row.iter().enumerate() {
                f[3 * r + c] = *v as f32;
            }
        }
        f[9] = rotation.rows[0].len() as f32;
        f[10] = rotation.rows[1].len() as f32;
        f[11] = if seam.is_some() { 1.0 } else { 0.0 };
        f[12] = if fusion.is_some() { 1.0 } else { 0.0 };
        if let Some(view) = view {
            f[14] = 1.0;
            for (to, v) in f[F_VIEW..].iter_mut().zip(view.matrix.iter().flatten()) {
                *to = *v as f32;
            }
            f[F_PANINI] = view.distance as f32;
            f[F_PANINI + 1] = view.edge as f32;
        }
        match &seam {
            Some(seam) => {
                f[13] = seam.reach();
                let (du, dv) = seam.planes();
                for l in 0..2 {
                    f.extend_from_slice(&du[l]);
                    f.extend_from_slice(&dv[l]);
                }
            }
            None => f.extend(std::iter::repeat_n(0.0, 4 * MAP)),
        }
        match fusion {
            Some(fusion) => {
                for gain in &fusion.0.gain {
                    f.extend(gain.iter().flatten());
                }
            }
            None => f.extend(std::iter::repeat_n(1.0, 6 * MAP)),
        }
        debug_assert_eq!(f.len(), F_MAPS + 10 * MAP);
        for m in rotation.rows.iter().flatten() {
            f.extend(m.iter().flatten().map(|v| *v as f32));
        }
        // The lock is taken before the upload: the pixels of two calls do not mix. The output of a call is the frame
        // of the call before, thus use one `GpuVideo` for one video, from one thread at a time.
        let mut pending = gpu.pending.lock().unwrap_or_else(PoisonError::into_inner);
        // An out-of-memory error of the upload is then an error of the call, not a panic.
        let scope = crate::gpu::Scopes::push(&gpu.device);
        let q = &gpu.queue;
        let bytes: Vec<u8> = f.iter().flat_map(|v| v.to_le_bytes()).collect();
        q.write_buffer(&gpu.frame, 0, &bytes);
        let size = self.lens_size;
        let put = |texture: &wgpu::Texture, data: &[u8], size: usize, layers: usize| {
            q.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size as u32),
                    rows_per_image: Some(size as u32),
                },
                wgpu::Extent3d {
                    width: size as u32,
                    height: size as u32,
                    depth_or_array_layers: layers as u32,
                },
            );
        };
        let luma = size * size;
        put(&gpu.luma, &src[..2 * luma], size, 2);
        put(&gpu.chroma, &src[2 * luma..], size / 2, 4);
        let (w, h) = (self.width, self.height());
        let (gw, gh) = (self.grid_cols.len(), self.grid_rows.len());
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        // The grid points, the grid cells with a colour gain, and the blocks of 8 x 2 luma pixels.
        let groups = [
            ((gw * gh).div_ceil(64), 1),
            (((gw - 1) * (gh - 1)).div_ceil(64), 1),
            ((w / 8).div_ceil(64), h / 2),
        ];
        for (pipeline, (x, y)) in gpu.pipelines.iter().zip(groups) {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &gpu.bind, &[]);
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(x as u32, y as u32, 1);
        }
        let slot = pending.as_ref().map_or(0, |p| 1 - p.slot);
        let read = &gpu.read[slot];
        encoder.copy_buffer_to_buffer(&gpu.out, 0, read, 0, Some(out.len() as u64));
        let submission = q.submit([encoder.finish()]);
        if let Some(e) = scope.pop() {
            return Err(crate::Error::Io(lost(&e)));
        }
        let (send, mapped) = mpsc::channel();
        read.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = send.send(r);
        });
        let earlier = pending.replace(Pending {
            slot,
            out,
            submission,
            mapped,
        });
        earlier.map(|p| collect(gpu, p)).transpose()
    }

    /// The output of the last frame of [`FrameStitcher::stitch_yuv420_gpu`], or `None` if there is no frame on the GPU.
    pub fn finish_gpu(&self, gpu: &GpuVideo) -> Result<Option<Vec<u8>>> {
        let pending = gpu
            .pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        pending.map(|p| collect(gpu, p)).transpose()
    }
}

/// Waits for the frame `p` on the GPU and copies its output.
fn collect(gpu: &GpuVideo, p: Pending) -> Result<Vec<u8>> {
    let lost = |e: &dyn std::fmt::Display| crate::Error::Io(lost(e));
    crate::gpu::wait(
        &gpu.device,
        wgpu::PollType::Wait {
            submission_index: Some(p.submission),
            timeout: None,
        },
    )?;
    p.mapped
        .recv()
        .map_err(|e| lost(&e))?
        .map_err(|e| lost(&e))?;
    let mut out = p.out;
    let read = &gpu.read[p.slot];
    {
        let mapped = read.slice(..).get_mapped_range().map_err(|e| lost(&e))?;
        let len = out.len();
        out.copy_from_slice(&mapped[..len]);
    }
    read.unmap();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fusion::FusionMaps;
    use crate::math::{rotate_matrix, IDENTITY};
    use crate::photo_gpu::common::{self, *};
    use crate::LensModel;

    #[test]
    fn the_gpu_stitch_is_near_the_stitch_on_the_processor() {
        // The first calibration (polynomial) and v6 (MEI projection), a frame with texture in all planes, a rolling
        // shutter, the seam flow and gains that are not flat: all parts of the shader have work.
        let first = trailer(&[metadata(&[field_bytes(5, OFFSET.as_bytes())])]);
        let v6 = trailer(&[metadata(&[
            field_bytes(5, OFFSET.as_bytes()),
            common::field_varint(68, 5),
            field_bytes(111, OFFSET_V6.as_bytes()),
        ])]);
        let (size, width) = (512, 1024);
        let mut state = 11u32;
        let mut noise = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as f32
        };
        let src: Vec<u8> = (0..3 * size * size)
            .map(|i| {
                let (x, y) = ((i % size) as f32, (i / size) as f32);
                (128.0 + 70.0 * (x * 0.05).sin() * (y * 0.03).cos() + noise() * 0.15)
                    .clamp(0.0, 255.0) as u8
            })
            .collect();
        let rows = |a: f64| (0..5).map(move |k| rotate_matrix(a + k as f64 * 0.2, 4.0, -3.0));
        let rotation = FrameRotation {
            centre: rotate_matrix(2.0, 4.0, -3.0),
            rows: [rows(1.6).collect(), rows(2.0).collect()],
        };
        let mut maps = FusionMaps::identity();
        for (l, gain) in maps.gain.iter_mut().enumerate() {
            for (n, g) in gain.iter_mut().enumerate() {
                *g = [
                    1.0 + (n % 97) as f32 * 0.002,
                    1.0 - (n % 53 + l) as f32 * 0.002,
                    1.05,
                ];
            }
        }
        let fusion = FrameFusion(maps);
        for bytes in [&first, &v6] {
            let model =
                LensModel::new(&crate::parse_trailer(bytes).unwrap(), size, IDENTITY).unwrap();
            let stitchers = vec![
                FrameStitcher::new(&model, size, width).unwrap(),
                // With a seam model, the flow has a different reach: the shader must get it from the frame.
                #[cfg(feature = "seam-model")]
                FrameStitcher::new(&model, size, width)
                    .unwrap()
                    .with_seam_model(crate::seam_model::tests::fixture_model())
                    .unwrap(),
            ];
            for frames in &stitchers {
                let gpu = match frames.gpu_video_with(true) {
                    Ok(gpu) => gpu,
                    Err(Fail::Unavailable(reason)) => {
                        eprintln!(
                            "no GPU ({reason}): the test of the GPU video stitch did not run"
                        );
                        return;
                    }
                    Err(fail) => panic!("{fail}"),
                };
                eprintln!("GPU: {}", gpu.name());
                let flow = frames.frame_flow(&src).unwrap();
                assert!(flow.is_some(), "a seam flow");
                for (flow, fusion) in [(None, None), (flow.as_ref(), Some(&fusion))] {
                    let mut cpu = vec![0u8; frames.output_frame_bytes()];
                    frames
                        .stitch_yuv420_full(&rotation, flow, fusion, &src, &mut cpu)
                        .unwrap();
                    // The output comes one call later: the first call gives nothing, `finish_gpu` gives the frame.
                    let none = frames
                        .stitch_yuv420_gpu(&gpu, &rotation, flow, fusion, &src, vec![0; cpu.len()])
                        .unwrap();
                    assert!(none.is_none());
                    let on_gpu = frames.finish_gpu(&gpu).unwrap().unwrap();
                    assert!(frames.finish_gpu(&gpu).unwrap().is_none());
                    let diffs: Vec<u8> = cpu
                        .iter()
                        .zip(&on_gpu)
                        .map(|(a, b)| a.abs_diff(*b))
                        .collect();
                    let max = *diffs.iter().max().unwrap();
                    let different = diffs.iter().filter(|&&d| d > 0).count();
                    eprintln!(
                        "mei {}, flow {}: max {max}, {different} different bytes",
                        model.lenses[0].mei.is_some(),
                        flow.is_some()
                    );
                    assert!(max <= 2, "max difference {max}");
                    // A real GPU rounds 0.04 % of the bytes to the other level, the software adapter on Windows 1.5 %.
                    assert!(different * 20 < diffs.len(), "{different} different bytes");
                }
            }
        }
    }

    #[test]
    fn a_flat_view_agrees_with_the_panorama() {
        // The centre of a flat view and the same direction in the panorama, for two directions of the camera.
        let model = LensModel::new(
            &crate::parse_trailer(&trailer(&[metadata(&[field_bytes(5, OFFSET.as_bytes())])]))
                .unwrap(),
            512,
            IDENTITY,
        )
        .unwrap();
        let (pano, flat) = (
            FrameStitcher::new(&model, 512, 1024).unwrap(),
            FrameStitcher::flat(&model, 512, 128, 72).unwrap(),
        );
        let (Ok(a), Ok(b)) = (pano.gpu_video_with(true), flat.gpu_video_with(true)) else {
            return;
        };
        let src: Vec<u8> = (0..3 * 512 * 512)
            .map(|i| (128.0 + 90.0 * ((i % 512) as f32 * 0.03).sin() * ((i / 512) as f32 * 0.02).cos()) as u8)
            .collect();
        let rotation = FrameRotation::fixed(rotate_matrix(5.0, 4.0, -3.0));
        let out = |s: &FrameStitcher| vec![0; s.output_frame_bytes()];
        pano.stitch_yuv420_gpu(&a, &rotation, None, None, &src, out(&pano)).unwrap();
        let wide = pano.finish_gpu(&a).unwrap().unwrap();
        // Forward (-z) is the centre of the panorama, +x is a quarter to the right.
        let t = 0.3;
        let views = [
            ([[t, 0.0, 0.0], [0.0, t, 0.0], [0.0, 0.0, -1.0]], 512),
            ([[0.0, 0.0, 1.0], [0.0, t, 0.0], [t, 0.0, 0.0]], 768),
        ];
        for (matrix, x) in views {
            let view = FlatView { matrix, distance: 0.0, edge: t };
            flat.stitch_flat_gpu(&b, &view, &rotation, None, None, &src, out(&flat)).unwrap();
            let picture = flat.finish_gpu(&b).unwrap().unwrap();
            let (got, expected) = (picture[128 * 36 + 64], wide[1024 * 256 + x]);
            assert!(got.abs_diff(expected) <= 4, "{got} != {expected}");
        }
        let view = FlatView { matrix: views[0].0, distance: 0.0, edge: t };
        assert!(pano.stitch_flat_gpu(&a, &view, &rotation, None, None, &src, out(&pano)).is_err());
        assert!(flat.stitch_yuv420_gpu(&b, &rotation, None, None, &src, out(&flat)).is_err());
    }

    #[test]
    fn the_gpu_gives_each_output_one_call_later() {
        let model = LensModel::new(
            &crate::parse_trailer(&trailer(&[metadata(&[field_bytes(5, OFFSET.as_bytes())])]))
                .unwrap(),
            128,
            IDENTITY,
        )
        .unwrap();
        let frames = FrameStitcher::new(&model, 128, 256).unwrap();
        let Ok(gpu) = frames.gpu_video_with(true) else {
            return;
        };
        let rotation = FrameRotation::fixed(IDENTITY);
        let bytes = frames.output_frame_bytes();
        // Three flat frames of a different grey: the outputs come back in order, each in its own buffer.
        let frame = |grey: u8| {
            let mut f = vec![grey; frames.input_frame_bytes()];
            f[2 * 128 * 128..].fill(128);
            f
        };
        let mut outputs = Vec::new();
        for grey in [40u8, 120, 200] {
            let done = frames
                .stitch_yuv420_gpu(&gpu, &rotation, None, None, &frame(grey), vec![0; bytes])
                .unwrap();
            outputs.extend(done);
        }
        outputs.extend(frames.finish_gpu(&gpu).unwrap());
        let middle = |o: &Vec<u8>| o[256 * 64 + 64];
        assert_eq!(
            outputs.iter().map(middle).collect::<Vec<_>>(),
            [40, 120, 200]
        );
        // A buffer of the wrong size and a stitcher of another size are refused.
        let wrong = frames.stitch_yuv420_gpu(&gpu, &rotation, None, None, &frame(1), vec![0; 3]);
        assert!(matches!(wrong, Err(crate::Error::InvalidArgument(_))));
        let other = FrameStitcher::new(&model, 128, 128).unwrap();
        let wrong = other.stitch_yuv420_gpu(
            &gpu,
            &rotation,
            None,
            None,
            &frame(1),
            vec![0; other.output_frame_bytes()],
        );
        assert!(matches!(wrong, Err(crate::Error::InvalidArgument(_))));
    }
}
