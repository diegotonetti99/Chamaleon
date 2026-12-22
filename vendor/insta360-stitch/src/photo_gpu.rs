//! The photo stitch on the GPU (feature `gpu`). The shader (photo.wgsl) does the steps of the stitch on the processor
//! for each pixel in f32: the lens projection, the seam flow, the seam blend, the bilinear sample and the colour
//! fusion. The result is not the same to the byte: a pixel can be different by 1 or 2 (a different rounding).
//!
//! The seam flow and the fusion maps stay on the processor ([`PhotoSeam`]). The GPU gets each lens in its own buffer
//! (a lens of the 72 MP X5 photo is 106 MB: less than the 128 MiB that all adapters give) and one table with the lens
//! model, the angles of the rows and the columns, the seam blend, the seam flow and the colour gains.

use std::sync::mpsc;

use crate::blend::{H as GH, MASK, W as GW};
use crate::error::{unsupported, Result};
use crate::gpu::{lost, Fail};
use crate::lens::{column_angles, row_angle, LensModel};
use crate::math::Mat3;
use crate::stitch::{check_source, Image, PhotoSeam};

/// The fields of the head of the table (see photo.wgsl).
const LEVEL: usize = 0;
const ROTATION: usize = 9;
const CENTRE: usize = 27;
const HALF_FOV: usize = 31;
const BLEND_SIZE: usize = 32;
const RADIUS: usize = 33;
const POLY: usize = 35;
const POLY_FOV: usize = 40;
const MEI: usize = 48;
const FLAGS: usize = 80;
const HEAD: usize = 128;
/// The rows that one dispatch makes, at most. The output and the read buffer have this size.
const BAND_ROWS: usize = 256;
/// The bytes of one part of the upload. The copy of each part in the staging memory is released before the next part.
const UPLOAD_BYTES: usize = 4 << 20;

/// The photo stitch on the GPU. Make it one time: it can stitch many photos, one after the other.
pub struct GpuStitcher {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    limits: wgpu::Limits,
    name: String,
    /// Set when the device is lost (driver reset). A lost device stays lost.
    lost: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

/// A photo on the GPU (see [`GpuStitcher::upload`]).
pub struct GpuPhoto<'a> {
    stitcher: &'a GpuStitcher,
    bind: wgpu::BindGroup,
    params: wgpu::Buffer,
    out: wgpu::Buffer,
    read: wgpu::Buffer,
    width: usize,
    height: usize,
    /// 3 (RGB) or 4 (opaque RGBA), as the source.
    channels: usize,
}

impl GpuStitcher {
    /// The photo stitch on the fastest GPU. The error is [`crate::Error::Unsupported`] with the reason when there is
    /// no GPU for it (also when the environment variable `INSTA360_STITCH_NO_GPU` is set): then use the processor.
    pub fn new() -> Result<GpuStitcher> {
        if std::env::var_os("INSTA360_STITCH_NO_GPU").is_some() {
            return unsupported("INSTA360_STITCH_NO_GPU is set");
        }
        Self::with(false).map_err(|fail| crate::Error::Unsupported(fail.to_string()))
    }

    /// A GPU that is a processor (a software adapter) is used only if `software`.
    pub(crate) fn with(software: bool) -> std::result::Result<GpuStitcher, Fail> {
        let (adapter, info) = crate::gpu::adapter(software)?;
        // The buffers of a photo are made for each photo: the device gets the limits of the adapter.
        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("photo"),
            required_limits: limits.clone(),
            // With the default (performance), the allocator keeps large blocks: on the GPU of an Intel N355, 72 MP
            // took 450 MB in place of the 230 MB of its buffers. The time did not change.
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            ..Default::default()
        }))
        .map_err(|e| Fail::Failed(e.to_string()))?;
        let lost = crate::gpu::lost_flag(&device);
        let scope = crate::gpu::Scopes::push(&device);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("photo"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(include_str!("lens.wgsl"), include_str!("photo.wgsl")).into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("photo"),
            layout: None,
            module: &module,
            entry_point: Some("stitch"),
            compilation_options: Default::default(),
            cache: None,
        });
        scope.finish(&lost)?;
        Ok(GpuStitcher {
            device,
            queue,
            pipeline,
            limits,
            name: info.name,
            lost,
        })
    }

    /// The name of the GPU.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Waits for the GPU. After an error the device counts as lost: the next photo makes a new [`GpuStitcher`].
    fn wait(&self) -> std::io::Result<()> {
        crate::gpu::wait(&self.device, wgpu::PollType::wait_indefinitely())
            .inspect_err(|_| self.lost.store(true, std::sync::atomic::Ordering::Relaxed))
    }

    /// Whether the device is lost (driver reset, eGPU removed). Then make a new [`GpuStitcher`].
    pub fn is_lost(&self) -> bool {
        self.lost.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Puts the photo `source` on the GPU, with the lens model and the seam of this photo. The error is
    /// [`crate::Error::Unsupported`] for a photo that the GPU cannot stitch (not RGB or opaque RGBA, an odd height, a
    /// model without the seam blend, or a lens larger than the limits of the GPU): then use the processor.
    /// After the upload, the GPU does not read `source` again.
    pub fn upload(
        &self,
        source: &Image,
        model: &LensModel,
        seam: &PhotoSeam,
    ) -> Result<GpuPhoto<'_>> {
        check_source(source)?;
        let channels = source.channels;
        if channels != 3 && channels != 4 {
            return unsupported(format!(
                "the GPU stitches RGB and RGBA photos, not photos with {channels} channels"
            ));
        }
        // The GPU stitches the colours. An opaque photo gives an opaque stitch, as on the processor.
        if channels == 4 && source.data.as_chunks::<4>().0.iter().any(|p| p[3] != 255) {
            return unsupported("the GPU stitches RGBA photos only when all the pixels are opaque");
        }
        if !source.height.is_multiple_of(2) {
            return unsupported("the GPU stitches photos with an even height");
        }
        let Some(table) = table(source, model, seam) else {
            return unsupported("the GPU needs the seam blend of the lens model");
        };
        let (w, h) = (source.width, source.height);
        let lens_bytes = (h * h * 3).next_multiple_of(4) as u64;
        let out_bytes = (BAND_ROWS.min(h) * w * 3) as u64;
        let table_bytes = 4 * table.len() as u64;
        let biggest = lens_bytes.max(out_bytes).max(table_bytes);
        let have = self
            .limits
            .max_storage_buffer_binding_size
            .min(self.limits.max_buffer_size);
        if have < biggest {
            return unsupported(format!(
                "the GPU {} gives buffers of {have} bytes, the photo needs {biggest}",
                self.name
            ));
        }
        let device = &self.device;
        let scope = crate::gpu::Scopes::push(device);
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let input = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let params = buffer(
            "params",
            16,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let lenses = [
            buffer("lens 0", lens_bytes, input),
            buffer("lens 1", lens_bytes, input),
        ];
        let tables = buffer("table", table_bytes, input);
        let out = buffer(
            "out",
            out_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let read = buffer(
            "read",
            out_bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        let bytes: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.queue.write_buffer(&tables, 0, &bytes);
        drop((table, bytes));
        // Each row of the source has the two lenses side by side: each lens buffer gets its half of the rows. The
        // upload is in parts, thus the staging memory keeps one part and not a copy of the photo.
        let row = h * 3;
        let rows = upload_rows(row);
        let mut part = Vec::with_capacity(rows * row + 4);
        for (l, lens) in lenses.iter().enumerate() {
            for first in (0..h).step_by(rows) {
                part.clear();
                for y in first..(first + rows).min(h) {
                    let from = (y * w + l * h) * channels;
                    let pixels = &source.data[from..from + h * channels];
                    if channels == 3 {
                        part.extend_from_slice(pixels);
                    } else {
                        let at = part.len();
                        part.resize(at + h * 3, 0);
                        for (rgb, rgba) in part[at..]
                            .as_chunks_mut::<3>()
                            .0
                            .iter_mut()
                            .zip(pixels.as_chunks::<4>().0)
                        {
                            *rgb = [rgba[0], rgba[1], rgba[2]];
                        }
                    }
                }
                // The last part of a lens fills its last word.
                part.resize(part.len().next_multiple_of(4), 0);
                self.queue.write_buffer(lens, (first * row) as u64, &part);
                self.queue.submit([]);
                self.wait()?;
            }
        }
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("photo"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[&params, &lenses[0], &lenses[1], &tables, &out]
                .iter()
                .enumerate()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: buffer.as_entire_binding(),
                })
                .collect::<Vec<_>>(),
        });
        if let Some(e) = scope.pop() {
            return unsupported(format!(
                "the GPU {} cannot stitch the photo: {e}",
                self.name
            ));
        }
        Ok(GpuPhoto {
            stitcher: self,
            bind,
            params,
            out,
            read,
            width: w,
            height: h,
            channels,
        })
    }
}

/// The rows of one part of the upload, for rows of `row` bytes. A multiple of 4 rows: the offset of each part in the
/// buffer is then a multiple of 4 bytes, as wgpu needs it (also for an odd row length).
fn upload_rows(row: usize) -> usize {
    (UPLOAD_BYTES / row).max(1).next_multiple_of(4)
}

impl GpuPhoto<'_> {
    /// Stitches the rows `first_row..first_row + n` into `out`, as [`crate::stitch_photo_band_with`]. `out` must
    /// contain exactly n full rows, with the channels of the source.
    pub fn stitch_band(&self, first_row: usize, out: &mut [u8]) -> Result<()> {
        let row_len = self.width * self.channels;
        if !out.len().is_multiple_of(row_len)
            || first_row
                .checked_add(out.len() / row_len)
                .is_none_or(|end| end > self.height)
        {
            return crate::error::invalid("the band is outside the photo, or it is not full rows");
        }
        let (stitcher, queue) = (self.stitcher, &self.stitcher.queue);
        // An out-of-memory error of an upload is then an error of the call (the processor stitches the band), not a
        // panic.
        let scope = crate::gpu::Scopes::push(&stitcher.device);
        // For RGBA: the band in the memory of the processor. The mapped memory can be uncached (Mali): reads of 3
        // bytes from it made the stitch of a 72 MP photo 1.6 s slower than one copy and the reads from this copy.
        let mut copy = Vec::new();
        for (i, chunk) in out.chunks_mut(BAND_ROWS * row_len).enumerate() {
            let first = first_row + i * BAND_ROWS;
            let rows = chunk.len() / row_len;
            // The GPU gives RGB.
            let len = (rows * self.width * 3) as u64;
            let params: Vec<u8> = [self.width, self.height, first, rows]
                .iter()
                .flat_map(|&v| (v as u32).to_le_bytes())
                .collect();
            queue.write_buffer(&self.params, 0, &params);
            let mut encoder = stitcher.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&stitcher.pipeline);
                pass.set_bind_group(0, &self.bind, &[]);
                pass.dispatch_workgroups((self.width / 4).div_ceil(64) as u32, rows as u32, 1);
            }
            encoder.copy_buffer_to_buffer(&self.out, 0, &self.read, 0, Some(len));
            queue.submit([encoder.finish()]);
            let slice = self.read.slice(..len);
            let (send, receive) = mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = send.send(result);
            });
            stitcher.wait()?;
            receive
                .recv()
                .map_err(|e| lost(&e))?
                .map_err(|e| lost(&e))?;
            let rgb = slice.get_mapped_range().map_err(|e| lost(&e))?;
            if self.channels == 3 {
                chunk.copy_from_slice(&rgb);
            } else {
                copy.clear();
                copy.extend_from_slice(&rgb);
            }
            drop(rgb);
            self.read.unmap();
            if self.channels == 4 {
                for (o, p) in chunk
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(copy.as_chunks::<3>().0)
                {
                    *o = [p[0], p[1], p[2], 255];
                }
            }
        }
        match scope.pop() {
            Some(e) => Err(lost(&e).into()),
            None => Ok(()),
        }
    }
}

/// The head of the table of photo.wgsl and video.wgsl: the lens model, and flag 0 (the v6 projection). `None` without
/// the seam blend.
pub(crate) fn head(model: &LensModel) -> Option<Vec<f32>> {
    let blend = model.blend.as_ref()?;
    let mut t = vec![0f32; HEAD];
    let mut put = |at: usize, m: &Mat3| {
        for (r, row) in m.iter().enumerate() {
            for (c, v) in row.iter().enumerate() {
                t[at + 3 * r + c] = *v as f32;
            }
        }
    };
    put(LEVEL, &model.level);
    put(ROTATION, &model.lenses[0].rotation);
    put(ROTATION + 9, &model.lenses[1].rotation);
    for (l, lens) in model.lenses.iter().enumerate() {
        t[CENTRE + 2 * l] = lens.cx as f32;
        t[CENTRE + 2 * l + 1] = lens.cy as f32;
        t[RADIUS + l] = lens.radius as f32;
    }
    t[HALF_FOV] = model.half_fov as f32;
    t[BLEND_SIZE] = blend.size as f32;
    let c = model.coefficients;
    for (k, v) in c.iter().enumerate() {
        t[POLY + k] = *v as f32;
    }
    let f = model.half_fov;
    t[POLY_FOV] = (c[0] + f * (c[1] + f * (c[2] + f * (c[3] + f * c[4])))) as f32;
    // The model has the v6 projection for both lenses, or for none.
    let mei = model.lenses[0].mei.zip(model.lenses[1].mei);
    if let Some(meis) = mei {
        for (l, m) in [meis.0, meis.1].iter().enumerate() {
            let at = MEI + 16 * l;
            t[at] = m.xi as f32;
            t[at + 1] = m.fx as f32;
            t[at + 2] = m.fy as f32;
            for (k, d) in m.distortion.iter().enumerate() {
                t[at + 3 + k] = *d as f32;
            }
        }
    }
    t[FLAGS] = if mei.is_some() { 1.0 } else { 0.0 };
    Some(t)
}

/// The table of the shader: the head (the lens model and the flags), then the angles of the columns and of the rows,
/// the seam blend (alpha map and lens masks), the seam flow and the colour gains. `None` without the seam blend.
fn table(source: &Image, model: &LensModel, seam: &PhotoSeam) -> Option<Vec<f32>> {
    let blend = model.blend.as_ref()?;
    let mut t = head(model)?;
    let flag = |on: bool| if on { 1.0 } else { 0.0 };
    t[FLAGS + 1] = flag(seam.flow.is_some());
    t[FLAGS + 2] = flag(seam.fusion.is_some());
    // The shader gets the sine and the cosine from the processor: the functions of a GPU are less accurate.
    for (s, c) in column_angles(source.width) {
        t.extend([s as f32, c as f32]);
    }
    for y in 0..source.height {
        let (s, c) = row_angle(y, source.height);
        t.extend([s as f32, c as f32]);
    }
    t.extend_from_slice(&blend.alpha);
    t.extend_from_slice(&blend.mask[0]);
    t.extend_from_slice(&blend.mask[1]);
    match &seam.flow {
        Some(flow) => {
            let (du, dv) = flow.planes();
            for l in 0..2 {
                t.extend_from_slice(&du[l]);
                t.extend_from_slice(&dv[l]);
            }
        }
        None => t.extend(std::iter::repeat_n(0.0, 4 * GW * GH)),
    }
    match &seam.fusion {
        Some(fusion) => {
            for gain in &fusion.gain {
                t.extend(gain.iter().flatten());
            }
        }
        None => t.extend(std::iter::repeat_n(1.0, 6 * GW * GH)),
    }
    debug_assert_eq!(blend.mask[0].len(), MASK * MASK);
    Some(t)
}

/// The trailers of the tests (tests/common), for the tests of this module.
#[cfg(test)]
#[path = "../tests/common/mod.rs"]
pub(crate) mod common;

#[cfg(test)]
mod tests {
    use super::common::{self, *};
    use super::*;
    use crate::math::{axis_rotation, mul};
    use crate::stitch::stitch_photo_band_with;

    #[test]
    fn the_gpu_stitch_is_near_the_stitch_on_the_processor() {
        // The first calibration (polynomial) and v6 (MEI projection, premium lens guard), a camera that is not level,
        // and a photo with texture in all channels: the seam flow and the colour fusion have values to use.
        let first = trailer(&[metadata(&[field_bytes(5, OFFSET.as_bytes())])]);
        let v6 = trailer(&[metadata(&[
            field_bytes(5, OFFSET.as_bytes()),
            common::field_varint(68, 5),
            field_bytes(111, OFFSET_V6.as_bytes()),
        ])]);
        let (width, height) = (1024, 512);
        let mut state = 7u32;
        let mut noise = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as f32
        };
        let data: Vec<u8> = (0..width * height)
            .flat_map(|i| {
                let (x, y) = ((i % width) as f32, (i / width) as f32);
                let base = 120.0 + 60.0 * (x * 0.05).sin() * (y * 0.07).cos();
                [
                    base + noise() * 0.2,
                    base * 0.8 + noise() * 0.3,
                    255.0 - base + noise() * 0.1,
                ]
                .map(|v| v.clamp(0.0, 255.0) as u8)
            })
            .collect();
        let source = Image {
            width,
            height,
            channels: 3,
            data: &data,
        };
        let level = mul(&axis_rotation('x', 7.0), &axis_rotation('z', -4.0));
        let gpu = match GpuStitcher::with(true) {
            Ok(gpu) => gpu,
            Err(Fail::Unavailable(reason)) => {
                eprintln!("no GPU ({reason}): the test of the GPU stitch did not run");
                return;
            }
            Err(fail) => panic!("{fail}"),
        };
        eprintln!("GPU: {}", gpu.name());
        // The third model has lens 0 near the edge of its crop: the samples there have only one neighbour in a row.
        for (bytes, shift) in [(&first, 0.0), (&v6, 0.0), (&first, 40.0)] {
            let mut model =
                LensModel::new(&crate::parse_trailer(bytes).unwrap(), height, level).unwrap();
            model.lenses[0].cx += shift;
            let seam = PhotoSeam::new(&source, &model).unwrap();
            let flow = seam.flow.as_ref().expect("a seam flow");
            assert!(flow.planes().0.iter().flatten().any(|&v| v != 0.0));
            let fusion = seam.fusion.as_ref().expect("a colour fusion");
            assert!(fusion.gain.iter().flatten().flatten().any(|&g| g != 1.0));
            let mut cpu = vec![0u8; data.len()];
            stitch_photo_band_with(&source, &model, &seam, 0, &mut cpu).unwrap();
            let photo = gpu.upload(&source, &model, &seam).unwrap();
            let mut on_gpu = vec![0u8; data.len()];
            photo.stitch_band(0, &mut on_gpu).unwrap();
            // A band in the middle gives the same rows as the full photo.
            let mut band = vec![0u8; 37 * width * 3];
            photo.stitch_band(201, &mut band).unwrap();
            assert!(band == on_gpu[201 * width * 3..238 * width * 3]);
            assert!(photo.stitch_band(usize::MAX, &mut band).is_err());
            let diffs: Vec<u8> = cpu
                .iter()
                .zip(&on_gpu)
                .map(|(a, b)| a.abs_diff(*b))
                .collect();
            let (max, different) = (
                diffs.iter().max().unwrap(),
                diffs.iter().filter(|&&d| d > 0).count(),
            );
            eprintln!(
                "mei {}: max {max}, {different} different bytes",
                model.lenses[0].mei.is_some()
            );
            assert!(*max <= 2, "max difference {max}");
            // The software adapter on Windows ARM rounds 2.4 % of the bytes to the other level.
            assert!(different * 20 < diffs.len(), "{different} different bytes");
            // An opaque RGBA photo (an Android bitmap) gives the colours of the RGB photo, and opaque pixels.
            let rgba: Vec<u8> = data
                .as_chunks::<3>()
                .0
                .iter()
                .flat_map(|p| [p[0], p[1], p[2], 255])
                .collect();
            let rgba = Image {
                channels: 4,
                data: &rgba,
                ..source
            };
            let mut stitched = vec![0u8; rgba.data.len()];
            let photo = gpu.upload(&rgba, &model, &seam).unwrap();
            photo.stitch_band(0, &mut stitched).unwrap();
            assert!(stitched
                .as_chunks::<4>()
                .0
                .iter()
                .zip(on_gpu.as_chunks::<3>().0.iter())
                .all(|(a, b)| a[..3] == *b && a[3] == 255));
            let mut band = vec![0u8; 37 * width * 4];
            photo.stitch_band(201, &mut band).unwrap();
            assert!(band == stitched[201 * width * 4..238 * width * 4]);
        }
    }

    #[test]
    fn each_part_of_the_upload_starts_at_a_multiple_of_4_bytes() {
        // A height of 1202: 1163 rows of 3606 bytes in each 4 MiB part.
        for h in [1202, 1203, 5952, 2976] {
            assert_eq!(upload_rows(h * 3) * h * 3 % 4, 0, "{h}");
        }
    }

    #[test]
    fn a_lost_device_is_seen() {
        let Ok(gpu) = GpuStitcher::with(true) else {
            return;
        };
        assert!(!gpu.is_lost());
        gpu.device.destroy();
        // wgpu calls the callback at the next poll.
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        assert!(gpu.is_lost());
    }

    #[test]
    fn a_device_that_is_lost_in_its_setup_is_an_error_of_the_setup() {
        let Ok(gpu) = GpuStitcher::with(true) else {
            return;
        };
        let scope = crate::gpu::Scopes::push(&gpu.device);
        assert!(scope.finish(&gpu.lost).is_ok());
        let scope = crate::gpu::Scopes::push(&gpu.device);
        gpu.device.destroy();
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        assert!(scope.finish(&gpu.lost).is_err());
    }

    #[test]
    fn error_scopes_that_are_not_popped_do_not_panic() {
        let Ok(gpu) = GpuStitcher::with(true) else {
            return;
        };
        // An early return (`?`) inside a scope drops it without `pop`.
        drop(crate::gpu::Scopes::push(&gpu.device));
    }

    #[test]
    fn the_gpu_refuses_a_photo_that_it_cannot_stitch() {
        let Ok(gpu) = GpuStitcher::with(true) else {
            return;
        };
        let bytes = trailer(&[metadata(&[field_bytes(5, OFFSET.as_bytes())])]);
        let trailer = crate::parse_trailer(&bytes).unwrap();
        let grey = vec![0u8; 64 * 32];
        let source = Image {
            width: 64,
            height: 32,
            channels: 1,
            data: &grey,
        };
        let model = LensModel::new(&trailer, 32, crate::math::IDENTITY).unwrap();
        let seam = PhotoSeam::new(&source, &model).unwrap();
        assert!(matches!(
            gpu.upload(&source, &model, &seam),
            Err(crate::Error::Unsupported(_))
        ));
        let rgb = vec![0u8; 62 * 31 * 3];
        let odd = Image {
            width: 62,
            height: 31,
            channels: 3,
            data: &rgb,
        };
        let model = LensModel::new(&trailer, 31, crate::math::IDENTITY).unwrap();
        let seam = PhotoSeam::new(&odd, &model).unwrap();
        assert!(matches!(
            gpu.upload(&odd, &model, &seam),
            Err(crate::Error::Unsupported(_))
        ));
        // One pixel that is not opaque: the GPU does not stitch the transparency.
        let mut rgba = vec![255u8; 64 * 32 * 4];
        rgba[4 * 100 + 3] = 254;
        let rgba = Image {
            width: 64,
            height: 32,
            channels: 4,
            data: &rgba,
        };
        let model = LensModel::new(&trailer, 32, crate::math::IDENTITY).unwrap();
        let seam = PhotoSeam::new(&rgba, &model).unwrap();
        assert!(matches!(
            gpu.upload(&rgba, &model, &seam),
            Err(crate::Error::Unsupported(_))
        ));
    }
}
