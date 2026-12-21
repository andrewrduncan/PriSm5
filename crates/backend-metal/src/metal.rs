//! Metal compute recording, with shared buffers over the guest's mappings.

use crate::queue::Gpu;
mod archive;
mod draw;
mod image;
mod metadata;
mod present;
pub use present::{DisplayFormat, DisplaySurface};
use gpu_backend::{MapEvent, QueueId, UnmapEvent, WorkList};
use guest_gpu::{
    ir::{Dispatch, Op},
    registers::Bank,
    worklist::Work,
};
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::NSString;
use objc2_metal::*;
use shader_msl::{CODE_BASE_BUFFER, Launch, REGION_BUFFER, SCRATCH_BUFFER, USER_BUFFER};
use std::{
    collections::{BTreeMap, HashMap},
    ops::Range,
    ptr::NonNull,
    sync::{Arc, Mutex, OnceLock},
};

type Device = Retained<ProtocolObject<dyn MTLDevice>>;
type CommandQueue = Retained<ProtocolObject<dyn MTLCommandQueue>>;
type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

fn compile_options() -> Retained<MTLCompileOptions> {
    let opts = MTLCompileOptions::new();
    #[allow(deprecated)]
    opts.setFastMathEnabled(false);
    opts.setLanguageVersion(MTLLanguageVersion::Version3_0);
    opts
}

struct Region {
    size: u64,
    generation: u64,
    buffer: Buffer,
    retire: Option<Box<dyn Fn() -> bool + Send + Sync>>,
}

#[derive(Default)]
struct Regions {
    entries: BTreeMap<u64, Region>,
    dcc: HashMap<u64, (metadata::Dcc, [u64; 2])>,
    fills: BTreeMap<u64, (u64, u64, u32)>,
    // Replaced mappings still referenced by outstanding work.
    retired: Vec<Region>,
    // Immutable buffer for the current mapping version; invalidation allocates a
    // replacement, while recorded command buffers retain the previous version.
    table: Option<Buffer>,
}

impl Regions {
    fn collect(&mut self) {
        let before = self.entries.len();
        self.entries
            .retain(|_, r| !r.retire.as_ref().is_some_and(|ready| ready()));
        self.retired
            .retain(|r| !r.retire.as_ref().is_some_and(|ready| ready()));
        if before != self.entries.len() {
            self.table = None;
            let entries = &self.entries;
            let current = |address, generation| {
                entries.range(..=address).next_back().is_some_and(|(&base, r)| {
                    address - base < r.size && r.generation == generation
                })
            };
            self.fills.retain(|&address, (_, generation, _)| current(address, *generation));
            self.dcc.retain(|&address, (dcc, generations)| {
                current(address, generations[0]) && current(dcc.meta, generations[1])
            });
        }
    }

    fn find(&self, address: u64, bytes: u64) -> Option<(u64, &Region)> {
        let (&base, region) = self.entries.range(..=address).next_back()?;
        (address - base <= region.size && bytes <= region.size - (address - base))
            .then_some((base, region))
    }

    fn table(&mut self, device: &Device) -> Option<Buffer> {
        if self.table.is_none() {
            let mut words = vec![self.entries.len() as u64];
            for (&base, r) in &self.entries {
                words.extend([base, r.size, r.buffer.gpuAddress()]);
            }
            self.table = unsafe {
                device.newBufferWithBytes_length_options(
                    NonNull::new(words.as_mut_ptr().cast())?,
                    words.len() * 8,
                    MTLResourceOptions::StorageModeShared,
                )
            };
        }
        self.table.clone()
    }
}

#[derive(Clone)]
struct Compiled {
    pipeline: Pipeline,
    scratch_per_lane: u32,
    images: Vec<shader_msl::ImageBinding>,
}

type PipelineKey = (Vec<u32>, Launch, u32, bool);

#[derive(Default)]
struct ComputeEntry {
    images: OnceLock<Result<Vec<shader_msl::ImageBinding>, String>>,
    pipeline: OnceLock<Result<Compiled, String>>,
}

#[derive(Default)]
struct Counts {
    dispatches: u64,
    draws: u64,
    skipped_draws: BTreeMap<String, u64>,
    skipped_dispatches: BTreeMap<String, u64>,
    render_passes: u64,
    errors: BTreeMap<String, u64>,
    unaligned: u64,
    gpu_ns: u64,
    command_buffer_wait_ns: u64,
    command_buffers: u64,
    gpu_detile_uploads: u64,
}

// Compiler errors can contain generated source and descriptor failures can contain
// guest addresses. Count those failures by category.
fn record_reason(counts: &mut BTreeMap<String, u64>, reason: String) {
    let category = [
        "MSL compilation",
        "graphics MSL",
        "compute pipeline",
        "mesh pipeline",
        "GPU command buffer",
        "shader decode",
        "unsupported or unmapped descriptor provenance",
    ]
    .into_iter()
    .find(|prefix| reason.starts_with(prefix));
    let key = category.map(str::to_owned).unwrap_or(reason);
    *counts.entry(key).or_default() += 1;
}

pub struct MetalGpu {
    device: Device,
    archive: Option<Mutex<archive::Archive>>,
    queues: Mutex<HashMap<QueueId, CommandQueue>>,
    regions: Mutex<Regions>,
    pipelines: Mutex<HashMap<PipelineKey, Arc<ComputeEntry>>>,
    counts: Mutex<Counts>,
    images: Mutex<image::Cache>,
    graphics: Mutex<draw::Cache>,
    render_active: Mutex<()>,
    rendered_colors: Mutex<BTreeMap<u64, present::RenderedColor>>,
    events: Mutex<HashMap<QueueId, Retained<ProtocolObject<dyn MTLSharedEvent>>>>,
    presenter: present::Presenter,
}

// Metal devices, queues, buffers and pipeline states are thread-safe.
unsafe impl Send for MetalGpu {}
unsafe impl Sync for MetalGpu {}

fn size([x, y, z]: [u32; 3]) -> MTLSize {
    MTLSize {
        width: x as usize,
        height: y as usize,
        depth: z as usize,
    }
}

// Buffer-only dispatches share an encoder. An image dispatch ends the preceding
// span so its CPU descriptor reads and staging uploads see earlier GPU writes.
struct Span<'a> {
    queue: CommandQueue,
    rendered_colors: &'a Mutex<BTreeMap<u64, present::RenderedColor>>,
    pending_colors: Vec<(u64, present::RenderedColor)>,
    cb: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    encoder: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    render: Option<draw::Pass>,
    render_images: Vec<image::Bound>,
    gpu_ns: u64,
    command_buffer_wait_ns: u64,
    command_buffers: u64,
    gpu_detile_uploads: u64,
}

impl<'a> Span<'a> {
    fn new(
        queue: CommandQueue,
        rendered_colors: &'a Mutex<BTreeMap<u64, present::RenderedColor>>,
    ) -> Self {
        Self {
            queue,
            rendered_colors,
            pending_colors: Vec::new(),
            cb: None,
            encoder: None,
            render: None,
            render_images: Vec::new(),
            gpu_ns: 0,
            command_buffer_wait_ns: 0,
            command_buffers: 0,
            gpu_detile_uploads: 0,
        }
    }

    fn command_buffer(&mut self) -> &ProtocolObject<dyn MTLCommandBuffer> {
        self.cb
            .get_or_insert_with(|| self.queue.commandBuffer().expect("Metal command buffer"))
    }

    fn encoder(&mut self) -> &ProtocolObject<dyn MTLComputeCommandEncoder> {
        if self.encoder.is_none() {
            self.encoder = Some(
                self.command_buffer()
                    .computeCommandEncoder()
                    .expect("Metal compute encoder"),
            );
        }
        self.encoder.as_deref().unwrap()
    }

    fn end_encoding(&mut self) {
        if let Some(encoder) = self.encoder.take() {
            encoder.endEncoding();
        }
    }

    fn finish(&mut self) -> Result<(), String> {
        if let Some(pass) = self.render.take() {
            pass.end(self)?;
        }
        self.finish_buffer()
    }

    fn finish_buffer(&mut self) -> Result<(), String> {
        self.end_encoding();
        if let Some(cb) = self.cb.take() {
            let submitted = std::time::Instant::now();
            cb.commit();
            cb.waitUntilCompleted();
            self.command_buffers += 1;
            self.command_buffer_wait_ns += submitted.elapsed().as_nanos() as u64;
            self.gpu_ns += ((cb.GPUEndTime() - cb.GPUStartTime()).max(0.0) * 1e9) as u64;
            self.render_images.clear();
            if cb.status() != MTLCommandBufferStatus::Completed {
                self.pending_colors.clear();
                return Err(format!("GPU command buffer: {:?}", cb.error()));
            }
            if !self.pending_colors.is_empty() {
                self.rendered_colors.lock().unwrap().extend(self.pending_colors.drain(..));
            }
        }
        Ok(())
    }
}

fn archived_compute(
    device: &Device,
    code: &[u32],
    launch: &Launch,
    indirect: bool,
    archive: &mut archive::Archive,
) -> Option<Compiled> {
    let state_key = archive::program_state_key(&(code, launch, indirect), &[code]);
    let library = archive.indexed_library(device, &state_key)?;
    let function = library.newFunctionWithName(&NSString::from_str("rdna_main"))?;
    let desc = MTLComputePipelineDescriptor::new();
    desc.setComputeFunction(Some(&function));
    desc.setBinaryArchives(Some(&archive.binaries()));
    let started = std::time::Instant::now();
    let pipeline = device
        .newComputePipelineStateWithDescriptor_options_reflection_error(
            &desc,
            MTLPipelineOption::FailOnBinaryArchiveMiss,
            None,
        )
        .ok()?;
    let duration = started.elapsed();
    if pipeline.threadExecutionWidth() != 32 {
        return None;
    }
    let (scratch_per_lane, images) = shader_msl::dispatch_metadata(code, launch, indirect).ok()?;
    archive.hits.push(duration);
    archive.indexed_hits += 1;
    Some(Compiled {
        pipeline,
        scratch_per_lane,
        images,
    })
}

fn compile_compute(
    device: &Device,
    code: &[u32],
    launch: &Launch,
    indirect: bool,
    msl: shader_msl::Msl,
    mut archive: Option<&mut archive::Archive>,
) -> Result<Compiled, String> {
    let key = archive::key(&(code, launch, indirect), &msl.source);
    let cached = archive
        .as_ref()
        .and_then(|a| a.libraries(&device, &key, &msl.source));
    if cached.is_none() && archive.as_ref().is_some_and(|a| a.strict) {
        return Err("missing archive library".into());
    }
    let persisted = cached.is_some();
    let library = match cached {
        Some(library) => library,
        None => device
            .newLibraryWithSource_options_error(
                &NSString::from_str(&msl.source),
                Some(&compile_options()),
            )
            .map_err(|e| format!("MSL compilation: {}", e.localizedDescription()))?,
    };
    let function = library
        .newFunctionWithName(&NSString::from_str(msl.entry))
        .ok_or("missing MSL entry")?;
    let desc = MTLComputePipelineDescriptor::new();
    desc.setComputeFunction(Some(&function));
    let mut hit = None;
    let mut indexed = false;
    if let Some(a) = archive.as_mut().filter(|_| persisted) {
        desc.setBinaryArchives(Some(&a.binaries()));
        let started = std::time::Instant::now();
        hit = device
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &desc,
                MTLPipelineOption::FailOnBinaryArchiveMiss,
                None,
            )
            .ok();
        if hit.is_some() {
            a.hits.push(started.elapsed());
            indexed = true;
        } else if a.strict {
            return Err("compute archive miss".into());
        } else {
            indexed = a.compute(&desc);
        }
    }
    let pipeline = match hit {
        Some(p) => p,
        None => device
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &desc,
                MTLPipelineOption::None,
                None,
            )
            .map_err(|e| format!("compute pipeline: {}", e.localizedDescription()))?,
    };
    if pipeline.threadExecutionWidth() != msl.simd_width as usize {
        return Err("unexpected Metal SIMD width".into());
    }
    if let Some(a) = archive.as_mut().filter(|_| indexed) {
        a.record(
            &archive::program_state_key(&(code, launch, indirect), &[code]),
            format!(
                "{key} compute {}.metallib {} launch={launch:?} indirect={indirect}",
                key, msl.entry
            ),
        );
    }
    Ok(Compiled {
        pipeline,
        scratch_per_lane: msl.scratch_bytes_per_lane,
        images: msl.images,
    })
}

impl MetalGpu {
    pub fn open(cache_dir: Option<std::path::PathBuf>) -> Result<Self, String> {
        let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
        let archive = cache_dir.and_then(|dir| archive::Archive::open(&device, dir));
        Ok(Self {
            presenter: present::Presenter::new(&device)?,
            events: Mutex::default(),
            device,
            archive: archive.map(Mutex::new),
            queues: Mutex::default(),
            regions: Mutex::default(),
            pipelines: Mutex::default(),
            counts: Mutex::default(),
            images: Mutex::default(),
            graphics: Mutex::default(),
            render_active: Mutex::default(),
            rendered_colors: Mutex::default(),
        })
    }

    pub fn flush_archive(&self) {
        if let Some(archive) = &self.archive { archive.lock().unwrap().save(); }
    }

    pub fn name(&self) -> String {
        self.device.name().to_string()
    }

    pub fn memory(&self) -> (u64, u64) {
        (
            self.device.recommendedMaxWorkingSetSize(),
            self.device.currentAllocatedSize() as u64,
        )
    }

    fn queue(&self, q: QueueId) -> CommandQueue {
        self.queues
            .lock()
            .unwrap()
            .entry(q)
            .or_insert_with(|| {
                self.device
                    .newCommandQueue()
                    .expect("a Metal command queue")
            })
            .clone()
    }

    fn compile(&self, code: &[u32], launch: &Launch, indirect: bool) -> Result<Compiled, String> {
        if let Some(a) = self.archive.as_ref() {
            if let Some(compiled) =
                archived_compute(&self.device, code, launch, indirect, &mut a.lock().unwrap())
            {
                return Ok(compiled);
            }
        }
        let msl = if indirect {
            shader_msl::translate_indirect_dispatch(code, launch)
        } else {
            shader_msl::translate_dispatch(code, launch)
        }
        .map_err(|e| e.feature)?;
        compile_compute(
            &self.device,
            code,
            launch,
            indirect,
            msl,
            self.archive
                .as_ref()
                .map(|a| a.lock().unwrap())
                .as_deref_mut(),
        )
    }

    fn dispatch(
        &self,
        span: &mut Span,
        list: &WorkList,
        work: &Work,
        dispatch: Dispatch,
    ) -> Result<(), String> {
        if span.render.is_some() {
            span.finish()?;
        }
        let r = |addr: u32| list.register(work.state, Bank::Shader, ((addr - 0xB000) / 4) as usize);
        let base = (r(0xB830) as u64) << 8 | ((r(0xB834) & 0xff) as u64) << 40;
        let initiator = match dispatch {
            Dispatch::Direct { initiator, .. } | Dispatch::Indirect { initiator, .. } => initiator,
        };
        let rsrc2 = r(0xB84C);
        let launch = Launch {
            user_sgprs: ((rsrc2 >> 1) & 31) as u16,
            rsrc1: r(0xB848),
            rsrc2,
            threads: [r(0xB81C), r(0xB820), r(0xB824)].map(|x| x & 0xffff),
            wave64: initiator & 0x8000 == 0,
        };
        let threads = launch.metal_threads().ok_or("workgroup size")?;
        let code = {
            let mut regions = self.regions.lock().unwrap();
            regions.collect();
            let (region_base, region) = regions.find(base, 4).ok_or("unmapped compute program")?;
            let code = unsafe {
                std::slice::from_raw_parts(
                    (region.buffer.contents().as_ptr() as *const u8)
                        .add((base - region_base) as usize)
                        .cast::<u32>(),
                    ((region.size - (base - region_base)) / 4) as usize,
                )
            };
            let insts = rdna::decode_words(code).map_err(|_| "shader decode")?;
            let last = insts.last().ok_or("empty compute program")?;
            code[..(last.pc / 4 + last.len as u32) as usize].to_vec()
        };
        let user: [u32; 16] = std::array::from_fn(|i| r(0xB900 + i as u32 * 4));
        if let Dispatch::Direct { groups, .. } = dispatch {
            if [r(0xB810), r(0xB814), r(0xB818)] == [0; 3] && r(0xB81C) >> 16 == 0 {
                if let Some((address, size, value)) = metadata::full_fill(&code, launch, groups, user) {
                    span.finish()?;
                    if self.regions.lock().unwrap().fill_metadata(address, size, value) {
                        return Ok(());
                    }
                }
            }
        }
        let indirect = matches!(dispatch, Dispatch::Indirect { .. });
        let key = (code, launch, shader_msl::VERSION, indirect);
        let cached = self
            .pipelines
            .lock()
            .unwrap()
            .entry(key.clone())
            .or_default()
            .clone();
        // A cold shader can take seconds to compile. Known unsupported DCC
        // layouts can be refused once their descriptors are available.
        if cached.pipeline.get().is_none() {
            let bindings = cached.images.get_or_init(|| {
                shader_msl::dispatch_metadata(&key.0, &launch, indirect)
                    .map(|(_, images)| images)
                    .map_err(|e| e.feature)
            }).as_ref().map_err(Clone::clone)?;
            if !bindings.is_empty() {
                span.finish()?;
                let mut regions = self.regions.lock().unwrap();
                regions.collect();
                image::validate_dcc_layouts(bindings, &regions, &user, base)?;
            }
        }
        let compiled = cached.pipeline
            .get_or_init(|| {
                std::thread::scope(|scope| {
                    scope
                        .spawn(|| autoreleasepool(|_| self.compile(&key.0, &launch, indirect)))
                        .join()
                        .expect("Metal compiler worker")
                })
            })
            .clone()?;
        if threads as usize > compiled.pipeline.maxTotalThreadsPerThreadgroup() {
            return Err("Metal workgroup size".into());
        }
        let scratch = if compiled.scratch_per_lane == 0 {
            None
        } else {
            let Dispatch::Direct { groups, .. } = dispatch else {
                return Err("indirect dispatch scratch".into());
            };
            let bytes = groups
                .into_iter()
                .try_fold(
                    threads as usize * compiled.scratch_per_lane as usize,
                    |n, x| n.checked_mul(x as usize),
                )
                .ok_or("scratch size overflow")?
                .max(4);
            if bytes > self.device.maxBufferLength() {
                return Err("scratch size".into());
            }
            let buffer = self
                .device
                .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
                .ok_or("scratch allocation")?;
            unsafe {
                buffer
                    .contents()
                    .as_ptr()
                    .cast::<u8>()
                    .write_bytes(0, bytes);
            }
            Some(buffer)
        };
        let has_images = !compiled.images.is_empty();
        if has_images {
            span.finish()?;
        }
        let mut regions = self.regions.lock().unwrap();
        regions.collect();
        let indirect_args = if let Dispatch::Indirect { arguments, .. } = dispatch {
            let address = arguments.resolve(list.control(work.state).dispatch_indirect_base);
            let (base, region) = regions
                .find(address, 12)
                .ok_or("unmapped indirect arguments")?;
            if address % 4 != 0 {
                return Err("unaligned indirect arguments".into());
            }
            Some((region.buffer.clone(), (address - base) as usize))
        } else {
            None
        };
        let table = regions
            .table(&self.device)
            .ok_or("region table allocation")?;
        let mut cache = has_images.then(|| self.images.lock().unwrap());
        let images = match &mut cache {
            Some(cache) => cache.prepare(&self.device, &compiled.images, &regions, &user, base)?,
            None => None,
        };
        if let Some(images) = &images {
            let uploads = images.blit(span.command_buffer(), false);
            span.gpu_detile_uploads += uploads;
        }
        let encoder = span.encoder();
        if let Some(images) = &images {
            images.bind(encoder);
        }
        for region in regions.entries.values() {
            encoder.useResource_usage(
                ProtocolObject::from_ref(&*region.buffer),
                MTLResourceUsage::Read | MTLResourceUsage::Write,
            );
        }
        encoder.setComputePipelineState(&compiled.pipeline);
        unsafe {
            encoder.setBytes_length_atIndex(
                NonNull::new(user.as_ptr() as *mut _).unwrap(),
                64,
                USER_BUFFER,
            );
            encoder.setBytes_length_atIndex(NonNull::from(&base).cast(), 8, CODE_BASE_BUFFER);
            encoder.setBuffer_offset_atIndex(Some(&table), 0, REGION_BUFFER);
            encoder.setBuffer_offset_atIndex(scratch.as_deref(), 0, SCRATCH_BUFFER);
        }
        let local = size([threads, 1, 1]);
        match dispatch {
            Dispatch::Direct { groups, .. } => {
                if !groups.contains(&0) {
                    encoder.dispatchThreadgroups_threadsPerThreadgroup(size(groups), local);
                }
            }
            Dispatch::Indirect { .. } => {
                let (buffer, offset) = indirect_args.as_ref().unwrap();
                unsafe {
                    encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                        buffer, *offset, local);
                }
            }
        }
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        drop(regions);
        if let Some(images) = images {
            span.end_encoding();
            images.blit(span.command_buffer(), true);
            span.finish()?;
            images.download();
        }
        Ok(())
    }
}

impl Gpu for MetalGpu {
    fn complete_ticket(&self, ticket: gpu_backend::Ticket) {
        self.event(ticket.queue).setSignaledValue(ticket.seq);
    }

    fn present(
        self: Arc<Self>,
        host: &dyn crate::engine::MetalHost,
        flip: &gpu_backend::FlipItem,
        after: gpu_backend::Ticket,
    ) -> Option<gpu_backend::PresentResult> {
        let surface = host.metal_display(flip)?;
        if let Some(target) = host.metal_present_target() {
            return Some(autoreleasepool(|_| match self.encode_present(flip.address, surface, &target, after, true) {
                Ok((cb, _)) => {
                    cb.commit();
                    gpu_backend::PresentResult::Presented
                }
                Err(e) => {
                    eprintln!("Metal present: {e}");
                    gpu_backend::PresentResult::Failed
                }
            }));
        }
        let Some(layer) = host.metal_layer() else {
            return Some(gpu_backend::PresentResult::Deferred);
        };
        Some(self.submit_layer(flip.address, surface, layer, after))
    }

    fn mapped(&self, mapping: &MapEvent<'_>) {
        if mapping.kind == gpu_backend::MappingKind::Reserved { return; }
        let (base, size) = (mapping.range.start, mapping.range.size);
        if base % 16384 != 0 || size % 16384 != 0 || size == 0 {
            self.counts.lock().unwrap().unaligned += 1;
            eprintln!("Metal: unaligned mapping {base:#x}+{size:#x}");
            return;
        }
        let Some(pointer) = NonNull::new(base as *mut _) else {
            return;
        };
        let Some(buffer) = (unsafe {
            self.device
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    pointer,
                    size as usize,
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
        }) else {
            eprintln!("Metal: mapping allocation failed for {base:#x}+{size:#x} ({:?}, buffer limit {:#x})", mapping.kind, self.device.maxBufferLength());
            *self
                .counts
                .lock()
                .unwrap()
                .errors
                .entry("mapping allocation".into())
                .or_default() += 1;
            return;
        };
        let mut regions = self.regions.lock().unwrap();
        regions.collect();
        self.rendered_colors.lock().unwrap().retain(|&address, _| {
            address < base || address - base >= size
        });
        self.images.lock().unwrap().clear_textures();
        if let Some(old) = regions.entries.insert(
            base,
            Region {
                size,
                generation: mapping.generation,
                buffer,
                retire: None,
            },
        ) {
            if old.retire.is_some() {
                regions.retired.push(old);
            }
        }
        regions.table = None;
    }

    fn unmapping(&self, mapping: &UnmapEvent<'_>, ready: Box<dyn Fn() -> bool + Send + Sync>) {
        let mut regions = self.regions.lock().unwrap();
        // Kept in the table until the work submitted before the unmapping is done: that work
        // may still be recorded after this (held behind a wait). Work submitted later that
        // reaches the range is the title's error, as on the console (a remap replaces it).
        if let Some(r) = regions.entries.get_mut(&mapping.mapping.range.start) {
            if r.generation == mapping.mapping.generation {
                r.retire = Some(ready);
            }
        }
        regions.collect();
        self.images.lock().unwrap().clear_textures();
    }

    fn make_current(&self) {
        // An active image dispatch holds this lock until its private writes
        // have been copied into guest memory.
        drop(self.render_active.lock().unwrap());
        drop(self.images.lock().unwrap());
    }

    fn collect_mappings(&self) {
        let mut regions = self.regions.lock().unwrap();
        let before = regions.entries.len();
        regions.collect();
        if before != regions.entries.len() {
            self.images.lock().unwrap().clear_textures();
            self.rendered_colors.lock().unwrap().retain(|&address, color| {
                regions.find(address, 1).is_some_and(|(_, region)| region.generation == color.generation)
            });
        }
    }

    fn shut_down(&self) {
        self.presenter.shut_down();
        if let Some(archive) = self.archive.as_ref() {
            archive.lock().unwrap().save();
        }
    }

    fn status(&self, out: &mut String) {
        use std::fmt::Write;
        let c = self.counts.lock().unwrap();
        let _ = write!(
            out,
            "{} dispatches, {} draws, {} skipped dispatches, {} skipped draws, {} render passes, {} unaligned mappings; GPU span time {} ms, {} command buffers waited {} ms, {} GPU detile uploads; dispatch skip reasons {:?}; draw skip reasons {:?}; other errors {:?}; ",
            c.dispatches, c.draws, c.skipped_dispatches.values().sum::<u64>(),
            c.skipped_draws.values().sum::<u64>(), c.render_passes, c.unaligned,
            c.gpu_ns / 1_000_000, c.command_buffers, c.command_buffer_wait_ns / 1_000_000, c.gpu_detile_uploads,
            c.skipped_dispatches, c.skipped_draws, c.errors
        );
        drop(c);
        if let Some(a) = self.archive.as_ref().and_then(|a| a.try_lock().ok()) {
            let _ = write!(
                out,
                "archive hits {}, misses {}, indexed hits {}, add errors {}, save errors {}; ",
                a.hits.len(),
                a.misses,
                a.indexed_hits,
                a.add_errors,
                a.save_errors
            );
        }
    }

    fn execute(&self, queue: QueueId, list: &WorkList, nodes: Range<usize>) {
        autoreleasepool(|_| {
            let _render_guard = list.work()[nodes.clone()]
                .iter()
                .any(|w| matches!(w.node.op, Op::Draw(_)))
                .then(|| self.render_active.lock().unwrap());
            let mut span = Span::new(self.queue(queue), &self.rendered_colors);
            for work in &list.work()[nodes] {
                match work.node.op {
                    Op::Dispatch(dispatch) => {
                        let result = self.dispatch(&mut span, list, work, dispatch);
                        let mut c = self.counts.lock().unwrap();
                        match result {
                            Ok(()) => c.dispatches += 1,
                            Err(reason) => record_reason(&mut c.skipped_dispatches, reason),
                        }
                    }
                    Op::Draw(draw) => {
                        let result = self.draw(&mut span, list, work, draw);
                        let mut c = self.counts.lock().unwrap();
                        match result {
                            Ok(()) => c.draws += 1,
                            Err(reason) => record_reason(&mut c.skipped_draws, reason),
                        }
                    }
                    _ => {}
                }
            }
            if let Err(reason) = span.finish() {
                record_reason(&mut self.counts.lock().unwrap().errors, reason);
            }
            let mut counts = self.counts.lock().unwrap();
            counts.gpu_ns += span.gpu_ns;
            counts.command_buffers += span.command_buffers;
            counts.command_buffer_wait_ns += span.command_buffer_wait_ns;
            counts.gpu_detile_uploads += span.gpu_detile_uploads;
        });
    }
}
