//! The block denoise on the GPU (feature `gpu`). The steps are the steps of the processor code, in integers, thus the
//! result is the same to the byte. The only step with a floating point number (the limit of a block from its SAD) uses
//! a table of thresholds from the processor: see [`thresholds`].
//!
//! Each frame stays on the GPU in one of [`SLOTS`] buffers, with its levels of the search pyramid. A filtered frame
//! needs one upload (the new frame) and one download (the result). The shader binds the [`SLOTS`] buffers, the work
//! buffer and the output buffer: an adapter must give [`SLOTS`] + 2 storage buffers per shader stage.

use std::sync::mpsc;

use super::{block_limit, BLOCK, SEARCH_BLOCK};
pub(super) use crate::gpu::Fail;

/// The frames that the GPU keeps: the window of 2 [`super::RADIUS`] + 1 frames. The upload of frame p can overwrite
/// frame p - 7, because [`Gpu::filter`] waits for its result before the next upload: the window of the next filter is
/// p - 6..=p. Do not upload a frame while the filter of an earlier frame runs. The shader has one binding per slot.
const SLOTS: usize = 2 * super::RADIUS + 1;
const _: () = assert!(SLOTS == 7, "denoise.wgsl binds 7 slots (s0..s6)");
/// The bytes of one block of parameters (the alignment of a dynamic uniform offset).
const PARAMS: u64 = 256;
/// The fields of the struct `P` of the shader.
const FIELDS: usize = 40;
/// The largest SAD of a block of 16 x 16 pixels, plus 1.
const NO_SAD: u32 = (BLOCK * BLOCK * 255) as u32 + 1;

// The fields of `P` (see denoise.wgsl).
const W: usize = 0;
const H: usize = 1;
const COLS: usize = 2;
const ROWS: usize = 3;
const CENTRE: usize = 4;
const COUNT: usize = 5;
const N0: usize = 6;
const LW: usize = 12;
const LH: usize = 13;
const LOFF: usize = 14;
const GCOLS: usize = 15;
const GROWS: usize = 16;
const SH: usize = 17;
const COARSER: usize = 18;
const CCOLS: usize = 19;
const CROWS: usize = 20;
const CSH: usize = 21;
const RANGE: usize = 22;
const CRANGE: usize = 23;
const SW: usize = 24;
const SHS: usize = 25;
const SOFF: usize = 26;
const SLOT: usize = 27;
const GLOB: usize = 28;
const FOUND: usize = 29;
const MOTION: usize = 30;
const THR: usize = 31;
const TABLE: usize = 32;
const LIMIT: usize = 33;
const CLIMIT: usize = 34;

/// One level of the search pyramid: its size, its byte offset in a slot, its grid of blocks and the word offset of its
/// shifts in the work buffer.
struct Level {
    width: usize,
    height: usize,
    offset: usize,
    cols: usize,
    rows: usize,
    shifts: usize,
}

impl Level {
    fn range(&self) -> u32 {
        (self.width.max(self.height) / 4) as u32
    }
}

/// For the limits `1..=256`: the smallest SAD whose limit (see [`block_limit`]) is less, or [`NO_SAD`]. The limit of a
/// SAD `s` is thus the largest `L` with `s < thresholds[L]`, or 0. The limit falls with the SAD, so this is exact.
fn thresholds(cap: f64) -> [u32; 257] {
    let mut out = [0u32; 257];
    for (limit, slot) in out.iter_mut().enumerate().skip(1) {
        let (mut lo, mut hi) = (0u32, NO_SAD);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if block_limit(mid, cap) < limit as i32 {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        *slot = lo;
    }
    out
}

pub(super) struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    name: String,
    pipelines: [wgpu::ComputePipeline; 6],
    bind: wgpu::BindGroup,
    params: wgpu::Buffer,
    slots: Vec<wgpu::Buffer>,
    work: wgpu::Buffer,
    out: wgpu::Buffer,
    read: wgpu::Buffer,
    size: (usize, usize),
    cols: usize,
    rows: usize,
    levels: Vec<Level>,
    found: usize,
    motion: usize,
    /// The limits of the change of a luma and a chroma pixel.
    limits: (i32, i32),
}

const HALVE: usize = 0;
const MEDIAN: usize = 1;
const SEARCH: usize = 2;
const FULL: usize = 3;
const SMOOTH: usize = 4;
const STACK: usize = 5;
const ENTRIES: [&str; 6] = ["halve", "median", "search", "full", "median3", "stack"];

const TABLE_AT: usize = 0;
const THR_AT: usize = 512;
const GLOB_AT: usize = THR_AT + 2 * 2 * super::RADIUS * 257;
const SHIFTS_AT: usize = GLOB_AT + 4 * super::RADIUS;

/// A dispatch of `groups` work groups, in two dimensions when there are more than a dimension can take.
fn spread(groups: usize) -> (u32, u32) {
    const MAX: usize = 65535;
    (groups.min(MAX) as u32, groups.div_ceil(MAX) as u32)
}

impl Gpu {
    /// The GPU denoise for frames of `width` x `height` pixels. The error gives the reason. A GPU that is a processor
    /// (a software adapter) is used only if `software`.
    pub(super) fn new(
        width: usize,
        height: usize,
        table: &[i32; 511],
        limits: (i32, i32),
        software: bool,
    ) -> std::result::Result<Gpu, Fail> {
        let (adapter, info) = crate::gpu::adapter(software)?;

        // The levels: the half size, the quarter size, and smaller levels while a level has 4 blocks on each side.
        let (cols, rows) = (width.div_ceil(BLOCK), height.div_ceil(BLOCK));
        let frame = (width * height * 3 / 2).next_multiple_of(4);
        let mut levels: Vec<Level> = Vec::new();
        let mut shifts = SHIFTS_AT;
        loop {
            let (sw, sh) = levels
                .last()
                .map_or((width, height), |l| (l.width, l.height));
            if levels.len() >= 2 && (sw / SEARCH_BLOCK < 4 || sh / SEARCH_BLOCK < 4) {
                break;
            }
            let (w, h) = ((sw / 2).max(1), (sh / 2).max(1));
            let (gc, gr) = if levels.is_empty() {
                (cols, rows)
            } else {
                (w.div_ceil(SEARCH_BLOCK), h.div_ceil(SEARCH_BLOCK))
            };
            let offset = levels.last().map_or(frame, |l| {
                l.offset + (l.width * l.height).next_multiple_of(4)
            });
            levels.push(Level {
                width: w,
                height: h,
                offset,
                cols: gc,
                rows: gr,
                shifts,
            });
            shifts += 2 * super::RADIUS * gc * gr * 2;
        }
        let last = levels
            .last()
            .ok_or_else(|| Fail::Unavailable("the frame has no search level".into()))?;
        let slot_bytes = (last.offset + (last.width * last.height).next_multiple_of(4)) as u64;
        let found = shifts;
        let motion = found + 2 * super::RADIUS * cols * rows * 3;
        let work_bytes = 4 * (motion + 2 * super::RADIUS * cols * rows * 4) as u64;
        let out_bytes = frame as u64;

        let need = wgpu::Limits {
            max_storage_buffers_per_shader_stage: SLOTS as u32 + 2,
            max_storage_buffer_binding_size: slot_bytes.max(work_bytes).max(out_bytes),
            max_buffer_size: slot_bytes.max(work_bytes).max(out_bytes),
            ..wgpu::Limits::default()
        };
        let have = adapter.limits();
        for (limit, have, need) in [
            (
                "max_storage_buffers_per_shader_stage",
                u64::from(have.max_storage_buffers_per_shader_stage),
                u64::from(need.max_storage_buffers_per_shader_stage),
            ),
            (
                "max_storage_buffer_binding_size",
                have.max_storage_buffer_binding_size,
                need.max_storage_buffer_binding_size,
            ),
            (
                "max_buffer_size",
                have.max_buffer_size,
                need.max_buffer_size,
            ),
        ] {
            if have < need {
                return Err(Fail::Unavailable(format!(
                    "the adapter {} gives {limit} {have}, the denoise needs {need}",
                    info.name
                )));
            }
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("denoise"),
            required_limits: need,
            // As the photo stitch: the default allocator keeps large blocks, and an integrated GPU takes them from the
            // main memory.
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            ..Default::default()
        }))
        .map_err(|e| Fail::Failed(e.to_string()))?;

        let lost = crate::gpu::lost_flag(&device);
        let scope = crate::gpu::Scopes::push(&device);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("denoise"),
            source: wgpu::ShaderSource::Wgsl(include_str!("denoise.wgsl").into()),
        });
        let storage = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let mut entries = vec![wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: wgpu::BufferSize::new(4 * FIELDS as u64),
            },
            count: None,
        }];
        entries.extend((1..=SLOTS as u32 + 2).map(storage));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("denoise"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("denoise"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipelines = ENTRIES.map(|entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let storage_usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let calls = levels.len() + 2 * levels.len() + 3;
        let params = buffer(
            "params",
            PARAMS * calls as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let slots: Vec<wgpu::Buffer> = (0..SLOTS)
            .map(|_| buffer("frame", slot_bytes, storage_usage))
            .collect();
        let work = buffer("work", work_bytes, storage_usage);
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
        let mut bindings = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &params,
                offset: 0,
                size: wgpu::BufferSize::new(4 * FIELDS as u64),
            }),
        }];
        for (i, b) in slots.iter().chain([&work, &out]).enumerate() {
            bindings.push(wgpu::BindGroupEntry {
                binding: i as u32 + 1,
                resource: b.as_entire_binding(),
            });
        }
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("denoise"),
            layout: &layout,
            entries: &bindings,
        });
        let table: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
        queue.write_buffer(&work, 4 * TABLE_AT as u64, &table);
        scope.finish(&lost)?;
        Ok(Gpu {
            device,
            queue,
            name: info.name,
            pipelines,
            bind,
            params,
            slots,
            work,
            out,
            read,
            size: (width, height),
            cols,
            rows,
            levels,
            found,
            motion,
            limits,
        })
    }

    /// The name of the GPU.
    pub(super) fn name(&self) -> &str {
        &self.name
    }

    /// The parameters that all steps have.
    fn base(&self) -> [u32; FIELDS] {
        let mut p = [0u32; FIELDS];
        p[W] = self.size.0 as u32;
        p[H] = self.size.1 as u32;
        p[COLS] = self.cols as u32;
        p[ROWS] = self.rows as u32;
        p[GLOB] = GLOB_AT as u32;
        p[FOUND] = self.found as u32;
        p[MOTION] = self.motion as u32;
        p[THR] = THR_AT as u32;
        p[TABLE] = TABLE_AT as u32;
        p[LIMIT] = self.limits.0 as u32;
        p[CLIMIT] = self.limits.1 as u32;
        p
    }

    /// Records the steps `calls` (a pipeline, the parameters and the work groups), from the block of parameters
    /// `first` on.
    fn record(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        first: usize,
        calls: &[(usize, [u32; FIELDS], (u32, u32))],
    ) {
        let mut bytes = vec![0u8; PARAMS as usize * calls.len()];
        for (i, (_, p, _)) in calls.iter().enumerate() {
            for (j, v) in p.iter().enumerate() {
                let at = i * PARAMS as usize + 4 * j;
                bytes[at..at + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        self.queue
            .write_buffer(&self.params, PARAMS * first as u64, &bytes);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        for (i, (pipeline, _, (x, y))) in calls.iter().enumerate() {
            pass.set_pipeline(&self.pipelines[*pipeline]);
            pass.set_bind_group(0, &self.bind, &[(PARAMS as usize * (first + i)) as u32]);
            pass.dispatch_workgroups(*x, *y, 1);
        }
    }

    /// Uploads the frame `index` and makes its levels.
    pub(super) fn push(&mut self, index: usize, frame: &[u8]) -> crate::Result<()> {
        // An out-of-memory error of the upload is then an error of the call, not a panic.
        let scope = crate::gpu::Scopes::push(&self.device);
        let slot = index % SLOTS;
        let whole = frame.len() / 4 * 4;
        self.queue
            .write_buffer(&self.slots[slot], 0, &frame[..whole]);
        if whole < frame.len() {
            let mut tail = [0u8; 4];
            tail[..frame.len() - whole].copy_from_slice(&frame[whole..]);
            self.queue
                .write_buffer(&self.slots[slot], whole as u64, &tail);
        }
        let mut calls = Vec::new();
        for (k, level) in self.levels.iter().enumerate() {
            let mut p = self.base();
            let (sw, sh, soff) = match k {
                0 => (self.size.0, self.size.1, 0),
                _ => {
                    let l = &self.levels[k - 1];
                    (l.width, l.height, l.offset)
                }
            };
            p[SW] = sw as u32;
            p[SHS] = sh as u32;
            p[SOFF] = soff as u32;
            p[SLOT] = slot as u32;
            p[LW] = level.width as u32;
            p[LH] = level.height as u32;
            p[LOFF] = level.offset as u32;
            let words = (level.width * level.height).div_ceil(4);
            calls.push((HALVE, p, spread(words.div_ceil(256))));
        }
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.record(&mut encoder, 0, &calls);
        self.queue.submit([encoder.finish()]);
        match scope.pop() {
            Some(e) => Err(crate::Error::Io(crate::gpu::lost(&e))),
            None => Ok(()),
        }
    }

    /// Filters the frame `centre` with the other frames `neighbours` (the index, and the caps of luma and chroma),
    /// and gives the result in `out`.
    pub(super) fn filter(
        &mut self,
        centre: usize,
        neighbours: &[(usize, f64, f64)],
        out: &mut Vec<u8>,
    ) -> crate::Result<()> {
        let scope = crate::gpu::Scopes::push(&self.device);
        let mut thr = vec![0u8; 4 * 2 * 2 * super::RADIUS * 257];
        for (n, &(_, luma, chroma)) in neighbours.iter().enumerate() {
            for (plane, cap) in [luma, chroma].into_iter().enumerate() {
                for (l, v) in thresholds(cap).iter().enumerate() {
                    let at = 4 * ((2 * n + plane) * 257 + l);
                    thr[at..at + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        self.queue.write_buffer(&self.work, 4 * THR_AT as u64, &thr);
        let mut base = self.base();
        base[CENTRE] = (centre % SLOTS) as u32;
        base[COUNT] = neighbours.len() as u32;
        for (n, &(index, _, _)) in neighbours.iter().enumerate() {
            base[N0 + n] = (index % SLOTS) as u32;
        }
        let count = neighbours.len() as u32;
        let mut calls = Vec::new();
        for k in (0..self.levels.len()).rev() {
            let level = &self.levels[k];
            let mut p = base;
            p[LW] = level.width as u32;
            p[LH] = level.height as u32;
            p[LOFF] = level.offset as u32;
            p[GCOLS] = level.cols as u32;
            p[GROWS] = level.rows as u32;
            p[SH] = level.shifts as u32;
            p[RANGE] = level.range();
            if let Some(coarser) = self.levels.get(k + 1) {
                p[COARSER] = 1;
                p[CCOLS] = coarser.cols as u32;
                p[CROWS] = coarser.rows as u32;
                p[CSH] = coarser.shifts as u32;
                p[CRANGE] = coarser.range();
                calls.push((MEDIAN, p, (count, 1)));
            }
            calls.push((SEARCH, p, (level.rows as u32, count)));
        }
        let mut p = base;
        p[SH] = self.levels[0].shifts as u32;
        let groups = (self.cols * self.rows).div_ceil(64) as u32;
        calls.push((FULL, p, (groups, count)));
        calls.push((SMOOTH, p, (groups, count)));
        let words = (self.size.0 * self.size.1 * 3 / 2).div_ceil(4);
        calls.push((STACK, p, spread(words.div_ceil(256))));
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.record(&mut encoder, self.levels.len(), &calls);
        encoder.copy_buffer_to_buffer(&self.out, 0, &self.read, 0, None);
        self.queue.submit([encoder.finish()]);
        let lost = crate::gpu::lost;
        if let Some(e) = scope.pop() {
            return Err(crate::Error::Io(lost(&e)));
        }

        let slice = self.read.slice(..);
        let (send, receive) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = send.send(result);
        });
        crate::gpu::wait(&self.device, wgpu::PollType::wait_indefinitely())?;
        receive
            .recv()
            .map_err(|e| lost(&e))?
            .map_err(|e| lost(&e))?;
        let bytes = self.size.0 * self.size.1 * 3 / 2;
        out.clear();
        out.extend_from_slice(&slice.get_mapped_range().map_err(|e| lost(&e))?[..bytes]);
        self.read.unmap();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_thresholds_give_the_limit_of_each_sad() {
        for cap in [1.0, 300.0, 2304.0, 9000.5, 64000.0, 300000.0] {
            let thr = thresholds(cap);
            for sad in 0..NO_SAD {
                let limit = thr[1..].partition_point(|&t| sad < t) as i32;
                assert_eq!(limit, block_limit(sad, cap), "cap {cap}, SAD {sad}");
            }
        }
    }
}
