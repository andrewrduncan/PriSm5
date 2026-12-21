//! A guest queue's recorder and its native command processor.

use super::*;

pub(super) struct MetalRecorder<'a> {
    gpu: &'a MetalGpu,
    span: Span<'a>,
    label_events: Option<LabelEvents>,
    wait_event: Option<(Event, u64)>,
    held_labels: Vec<(u64, Arc<Completed>)>,
    label_observer: Option<std::sync::mpsc::Sender<Completion>>,
    cp_literals: HashMap<[u32; 2], Buffer>,
    audit: label_audit::Audit,
    deferred_values: HashMap<u32, u32>,
}

struct LabelEvents {
    reached: Event,
    published: Event,
    listener: Retained<MTLSharedEventListener>,
    sequence: u64,
}

fn store_label(guest: &dyn cp::Guest, id: QueueId, address: u64, words: usize, value: u64) {
    for i in 0..words {
        unsafe { std::sync::atomic::AtomicU32::from_ptr((address as *mut u32).add(i)) }
            .store((value >> (32 * i)) as u32, Ordering::Release);
    }
    if traces_label(address) {
        trace_label(Instant::now(), id, address, format_args!("listener published {value:#x}"));
    }
    guest.label_written(address, value, words);
}

impl Recorder for MetalRecorder<'_> {
    fn execute(&mut self, list: &WorkList, nodes: Range<usize>) {
        autoreleasepool(|_| {
            let has_draw = list.work()[nodes.clone()]
                .iter()
                .any(|w| matches!(w.node.op, Op::Draw(_)));
            let started = Instant::now();
            let waited_before = self.span.command_buffer_wait_ns;
            // An unresolved label may be produced by a draw on another queue.
            // Resolve it before acquiring locks which would block that producer.
            if self.span.guest_wait.is_some() {
                if let Err(reason) = self.span.finish("guest label dependency") {
                    self.record_error(reason);
                }
            }
            if !has_draw && self.gpu.record_parallel_dispatches(&mut self.span, list, nodes.clone()) {
                self.gpu.profile.record_ns.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
                return;
            }
            let render_lock = Timing::start(&self.gpu.profile.render_lock_ns);
            let _render_guard = has_draw.then(|| self.gpu.render_active.lock().unwrap());
            drop(render_lock);
            let span = &mut self.span;
            for work in &list.work()[nodes] {
                match work.node.op {
                    Op::Dispatch(dispatch) => {
                        let result = self.gpu.dispatch(span, list, work, dispatch);
                        span.has_shader_writes = true;
                        if let Err(reason) = &result
                            && label_audit::enabled()
                        {
                            self.audit.skipped(self.gpu, span.id, list, work, reason);
                        }
                        let mut c = self.gpu.counts.lock().unwrap();
                        match result {
                            Ok(()) => c.dispatches += 1,
                            Err(reason) => record_reason(&mut c.skipped_dispatches, reason),
                        }
                    }
                    Op::Draw(draw) => {
                        let result = self.gpu.draw(span, list, work, draw, &mut self.deferred_values);
                        span.has_shader_writes = true;
                        if let Err(reason) = &result
                            && label_audit::enabled()
                        {
                            self.audit.skipped(self.gpu, span.id, list, work, reason);
                        }
                        let mut c = self.gpu.counts.lock().unwrap();
                        match result {
                            Ok(()) => c.draws += 1,
                            Err(reason) => record_reason(&mut c.skipped_draws, reason),
                        }
                    }
                    _ => {}
                }
            }
            if let Err(reason) = span.end_pass() {
                self.record_error(reason);
            }
            let span = &mut self.span;
            self.gpu.profile.record_ns.fetch_add(
                (started.elapsed().as_nanos() as u64)
                    .saturating_sub(span.command_buffer_wait_ns - waited_before),
                Ordering::Relaxed,
            );
            self.gpu.counts.lock().unwrap().gpu_detile_uploads +=
                std::mem::take(&mut span.gpu_detile_uploads);
        });
    }

    fn encode_cp(&mut self, guest: &Arc<dyn cp::Guest>, list: &WorkList, work: &Work) -> bool {
        let address = match work.node.op {
            Op::Release(r) => r.address,
            Op::Memory(Memory::Write { address, .. }) => address,
            Op::Memory(Memory::Copy { to, .. }) => to,
            Op::Memory(Memory::Dma(d)) => d.to,
            _ => 0,
        };
        if traces_label(address) {
            trace_label(Instant::now(), self.span.id, address, format_args!("encode {:?}", work.node.op));
        }
        let mut label = [0u32; 2];
        let (address, words) = match work.node.op {
            Op::Release(release) => match release.data_kind() {
                0 => return true,
                3 | 4 => {
                    let guest_clock = guest.clone();
                    return self.encode_cpu_label(guest, release.address, 2, None, move || guest_clock.gpu_clock());
                }
                kind @ (1 | 2) => {
                    label = [release.data as u32, (release.data >> 32) as u32];
                    (release.address, &label[..kind as usize])
                }
                _ => return false,
            },
            Op::Memory(Memory::Write {
                destination: 1 | 2 | 5,
                fixed_address,
                address,
                ..
            }) => {
                let words = list.body(work);
                if words.is_empty() {
                    return true;
                }
                (
                    address,
                    if fixed_address {
                        &words[words.len() - 1..]
                    } else {
                        words
                    },
                )
            }
            Op::Memory(Memory::Copy { source: 1 | 2, destination: 0, from, to, .. }) => {
                let register = to as u32;
                let register = if register < 0x10000 && !(0xb000..0xc000).contains(&register) {
                    register * 4
                } else {
                    register
                };
                if (0xb000..0xc000).contains(&register) {
                    let index = (register - 0xb000) / 4;
                    self.deferred_values.remove(&index);
                    let released = guest.valid(from, 4) && self.gpu.images.lock().unwrap()
                        .give_back(&mut self.span, &(from..from + 4), image::GiveBack::CpuRead).is_ok();
                    if released && self.span.finish("shader register copy").is_ok() {
                        let value = unsafe { (from as *const u32).read_unaligned() };
                        self.deferred_values.insert(index, value);
                        return true;
                    }
                }
                return false;
            }
            Op::Memory(Memory::Copy {
                source: 5, destination: 1 | 2 | 5, wide, from, to,
            }) => {
                label = [from as u32, (from >> 32) as u32];
                (to, &label[..if wide { 2 } else { 1 }])
            }
            Op::Memory(Memory::Copy {
                source: 1 | 2, destination: 1 | 2 | 5, wide, from, to,
            }) => return self.encode_copy(&**guest, from, to, if wide { 8 } else { 4 }),
            Op::Memory(Memory::Dma(d))
                if !d.from_register() && !d.to_register() && d.destination() != 1 =>
            {
                if d.bytes() == 0 {
                    return true;
                }
                let bytes = (d.bytes() / 4).max(1) * 4;
                if !d.to_fixed() && !d.from_fixed() && matches!(d.source(), 0 | 3) {
                    return self.encode_copy(&**guest, d.from, d.to, bytes);
                }
                if d.source() != 2 {
                    return false;
                }
                if !d.to_fixed() && bytes > 4 {
                    return self.encode_fill(&**guest, d.to, bytes, d.from as u32);
                }
                label[0] = d.from as u32;
                (d.to, &label[..1])
            }
            Op::Memory(Memory::LodStats { .. }) => return true,
            Op::Memory(_) => return false,
            _ => return true,
        };
        let bytes = std::mem::size_of_val(words);
        if address % 4 != 0 || !guest.valid(address, bytes as u64) {
            return false;
        }
        // Commands can carry their own semaphore storage. Publish inline
        // labels through the same CPU mapping the front end polls, ordered at
        // the packet position by Metal's events. The buffer's GPU mapping can
        // refer to an earlier backing of the guest command page.
        let command_page = work.node.source.address >> 14;
        let embedded = address >> 14 == command_page && (address + bytes as u64 - 1) >> 14 == command_page;
        static CPU_LABELS: OnceLock<bool> = OnceLock::new();
        let cpu_labels = *CPU_LABELS.get_or_init(|| std::env::var_os("DS_METAL_CPU_LABELS").is_some());
        if words.len() <= 2 {
            let value = u64::from(words[0]) | (u64::from(words.get(1).copied().unwrap_or(0)) << 32);
            self.held_labels.retain(|(_, label)| label.is_pending());
            let hold = self.held_labels.iter().any(|(old, _)| old & !7 == address & !7)
                || guest.would_hold_label(self.span.id, address, value, words.len());
            let eop = matches!(work.node.op, Op::Release(release) if release.raises());
            if (embedded || cpu_labels || hold)
                && self.encode_cpu_label(guest, address, words.len(), hold.then_some(eop), move || value)
            {
                if embedded {
                    self.gpu.counts.lock().unwrap().embedded_labels += 1;
                }
                return true;
            }
        }
        autoreleasepool(|_| {
            let target = {
                let regions = self.gpu.regions.lock().unwrap();
                regions
                    .find(address, bytes as u64)
                    .map(|(base, region)| (region.buffer.clone(), (address - base) as usize))
            };
            let Some((target, offset)) = target else {
                return false;
            };
            let allocate = |data: &[u32]| unsafe {
                self.gpu.device.newBufferWithBytes_length_options(
                    NonNull::new(data.as_ptr().cast_mut().cast()).unwrap(),
                    std::mem::size_of_val(data),
                    MTLResourceOptions::StorageModeShared,
                )
            };
            let source = if words.len() <= 2 {
                let key = [words[0], words.get(1).copied().unwrap_or_default()];
                if let Some(buffer) = self.cp_literals.get(&key) {
                    buffer.clone()
                } else {
                    let Some(buffer) = allocate(&key) else { return false };
                    if self.cp_literals.len() < 256 {
                        self.cp_literals.insert(key, buffer.clone());
                    }
                    buffer
                }
            } else {
                let Some(buffer) = allocate(words) else { return false };
                buffer
            };
            if !self.overwrite_buffer(address, bytes as u64) { return false; }
            // Tracked buffers keep CP writes ordered with shader reads and writes
            // in the previous and next encoder.
            self.span.end_encoding();
            let encoder = self
                .span
                .command_buffer(GpuPurpose::CommandProcessor)
                .blitCommandEncoder()
                .expect("CP blit encoder");
            unsafe {
                encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    &source, 0, &target, offset, bytes,
                );
            }
            encoder.endEncoding();
            if words.len() <= 2 && self.gpu.front_observes_waits.load(Ordering::Acquire) {
                let guest = guest.clone();
                let value = u64::from(words[0]) | (u64::from(words.get(1).copied().unwrap_or(0)) << 32);
                let words = words.len();
                self.span.successful.push(Box::new(move || guest.label_written(address, value, words)));
            }
            self.note_write(address, bytes as u64);
            self.gpu.counts.lock().unwrap().gpu_cp_writes += 1;
            true
        })
    }

    fn encode_wait(&mut self, guest: Arc<dyn cp::Guest>, wait: Wait, stop: Arc<AtomicBool>) {
        // A successful wait is latched by the runtime front end. Its
        // producer or the CPU can change the word before this node records.
        if self.gpu.front_observes_waits.load(Ordering::Acquire) || !wait.at.compares_memory() {
            return;
        }
        autoreleasepool(|_| {
            if self.span.can_observe_label(wait.at.address, if wait.at.wide { 8 } else { 4 })
                && cp::memory_wait_met(&*guest, &wait)
            {
                return;
            }
            self.span.submit_buffer();
            let preceding = self
                .span
                .in_flight
                .as_ref()
                .is_some_and(|(_, c)| c.is_pending());
            let earlier_label = self.span.guest_wait.as_ref().is_some_and(|label| label.is_pending());
            if !preceding && !earlier_label && cp::memory_wait_met(&*guest, &wait) {
                return;
            }
            let (event, sequence) = self.wait_event.get_or_insert_with(|| {
                (self.gpu.device.newSharedEvent().expect("label wait event"), 0)
            });
            *sequence += 1;
            let sequence = *sequence;
            let fence = Fence(event.clone());
            let gate = event.clone();
            let (ready, start) = std::sync::mpsc::channel();
            self.span.on_complete(Box::new(move || {
                let _ = ready.send(());
            }));
            // Observe the real guest word. A shader, the CPU or either CP
            // queue may write it, so an address alone cannot identify a producer.
            let label = Arc::new(Completed::pending(Vec::new()));
            let reached = label.clone();
            let id = self.span.id;
            let observer = self.label_observer.get_or_insert_with(|| {
                let (send, receive) = std::sync::mpsc::channel::<Completion>();
                std::thread::Builder::new().name(format!("metal-label-q{}", id.0)).spawn(move || {
                    for observe in receive {
                        autoreleasepool(|_| observe());
                    }
                }).expect("Metal label observer");
                send
            });
            observer.send(Box::new(move || {
                let _ = start.recv();
                cp::poll_wait(&*guest, &wait, &stop);
                fence.signal(sequence);
                reached.publish();
            })).expect("Metal label observer disconnected");
            self.span.gate = Some((gate, sequence));
            self.span.guest_wait = Some(label);
            self.gpu.counts.lock().unwrap().gpu_label_waits += 1;
        });
    }

    fn synchronize(&mut self, reason: &'static str) {
        autoreleasepool(|_| {
            if let Err(reason) = self.span.finish(reason) {
                self.record_error(reason);
            }
        });
    }

    fn on_gpu_complete(&mut self, complete: Completion) {
        self.span.on_complete(complete);
    }

    fn on_complete(&mut self, complete: Completion) {
        self.held_labels.retain(|(_, label)| label.is_pending());
        // The GPU reaches completion independently. Keep the ticket (and the
        // guest mapping) live until label publication, and deliver the EOP
        // through the same ordered retirement path as the other items.
        let mut completion = complete;
        for (_, label) in &self.held_labels {
            let label = label.clone();
            completion = Box::new(move || label.subscribe(completion));
        }
        self.span.on_complete(completion);
    }

    fn flush(&mut self) {
        autoreleasepool(|_| self.span.submit_buffer());
    }
}

impl<'a> MetalRecorder<'a> {
    pub(super) fn new(gpu: &'a MetalGpu, queue: QueueId) -> Self {
        Self {
            gpu,
            span: Span::new(gpu, queue),
            label_events: None,
            held_labels: Vec::new(),
            wait_event: None,
            label_observer: None,
            cp_literals: HashMap::new(),
            audit: label_audit::Audit::default(),
            deferred_values: HashMap::new(),
        }
    }

    fn encode_cpu_label(
        &mut self,
        guest: &Arc<dyn cp::Guest>,
        address: u64,
        words: usize,
        hold: Option<bool>,
        value: impl FnOnce() -> u64 + Send + 'static,
    ) -> bool {
        let bytes = (words * 4) as u64;
        if address % 4 != 0 || !guest.valid(address, bytes) {
            return false;
        }
        autoreleasepool(|_| {
            if !self.overwrite_buffer(address, bytes) { return false; }
            if let Some(eop) = hold {
                self.span.end_encoding();
                self.span.command_buffer(GpuPurpose::CommandProcessor);
                let done = Arc::new(Completed::pending(Vec::new()));
                self.held_labels.push((address, done.clone()));
                let id = self.span.id;
                let guest = guest.clone();
                let progress = self.gpu.label_progress.clone();
                // As on the old path, hand the CPU publication to labelhold
                // when preceding GPU work completes. GPU work recorded after
                // this packet can run while publication is private.
                self.span.ordered.push(Box::new(move || {
                    let value = value();
                    let history = guest.clone();
                    guest.publish_label(id, address, value, words, eop, Box::new(move || {
                        store_label(&*history, id, address, words, value);
                        progress.notify();
                        done.publish();
                    }));
                }));
                self.note_write(address, bytes);
                self.span.submit_buffer();
                self.gpu.counts.lock().unwrap().completion_labels += 1;
                return true;
            }
            if self.label_events.is_none() {
                let (Some(reached), Some(published)) =
                    (self.gpu.device.newSharedEvent(), self.gpu.device.newSharedEvent())
                else { return false };
                self.label_events = Some(LabelEvents {
                    reached, published, listener: MTLSharedEventListener::new(), sequence: 0,
                });
            }
            let events = self.label_events.as_mut().unwrap();
            events.sequence += 1;
            let sequence = events.sequence;
            let published = Fence(events.published.clone());
            let progress = self.gpu.label_progress.clone();
            // The queue ticket keeps this guest mapping alive until the
            // listener has published the word and Metal can retire the buffer.
            let id = self.span.id;
            let guest = guest.clone();
            let write: Completion = Box::new(move || {
                let value = value();
                store_label(&*guest, id, address, words, value);
                published.signal(sequence);
                progress.notify();
            });
            let write = Arc::new(Mutex::new(Some(write)));
            let notify = write.clone();
            let block = block2::RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLSharedEvent>>, _| {
                if let Some(write) = notify.lock().unwrap().take() {
                    write();
                }
            });
            unsafe { events.reached.notifyListener_atValue_block(&events.listener, sequence, block2::RcBlock::as_ptr(&block)); }
            self.span.end_encoding();
            let cb = self.span.command_buffer(GpuPurpose::CommandProcessor);
            cb.encodeSignalEvent_value(ProtocolObject::from_ref(&*events.reached), sequence);
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*events.published), sequence);
            if profile_gpu_purposes() {
                self.gpu.counts.lock().unwrap().observe_dependency(PendingGpuDependency {
                    waiter: id, producer: id, event: Fence(events.published.clone()), value: sequence,
                    submitted: None,
                });
            }
            // A device error may prevent the event from reaching the listener.
            self.span.on_complete(Box::new(move || {
                if let Some(write) = write.lock().unwrap().take() {
                    write();
                }
            }));
            self.note_write(address, bytes);
            self.gpu.counts.lock().unwrap().completion_labels += 1;
            true
        })
    }

    fn encode_copy(&mut self, guest: &dyn cp::Guest, from: u64, to: u64, bytes: u64) -> bool {
        if from % 4 != 0 || to % 4 != 0 || !guest.valid(from, bytes) || !guest.valid(to, bytes) {
            return false;
        }
        if from == to {
            return true;
        }
        // The CPU implementation copies words forward. Metal blits require
        // disjoint regions and cannot implement overlapping DMA that way.
        if from.abs_diff(to) < bytes {
            return false;
        }
        autoreleasepool(|_| {
            let (source, source_offset, target, target_offset) = {
                let regions = self.gpu.regions.lock().unwrap();
                let Some((base, source)) = regions.find(from, bytes) else { return false };
                let Some((target_base, target)) = regions.find(to, bytes) else { return false };
                (source.buffer.clone(), (from - base) as usize,
                    target.buffer.clone(), (to - target_base) as usize)
            };
            {
                let mut images = self.gpu.images.lock().unwrap();
                if images.give_back(&mut self.span, &(from..from + bytes), image::GiveBack::BufferRead).is_err()
                    || images.give_back(&mut self.span, &(to..to + bytes), image::GiveBack::BufferOverwrite).is_err()
                {
                    return false;
                }
            }
            self.span.end_encoding();
            let encoder = self.span.command_buffer(GpuPurpose::CommandProcessor).blitCommandEncoder().expect("CP copy encoder");
            unsafe {
                encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    &source, source_offset, &target, target_offset, bytes as usize,
                );
            }
            encoder.endEncoding();
            self.note_write(to, bytes);
            self.gpu.counts.lock().unwrap().gpu_cp_writes += 1;
            true
        })
    }

    fn encode_fill(&mut self, guest: &dyn cp::Guest, to: u64, bytes: u64, value: u32) -> bool {
        if to % 4 != 0 || !guest.valid(to, bytes) {
            return false;
        }
        autoreleasepool(|_| {
            let (target, offset) = {
                let regions = self.gpu.regions.lock().unwrap();
                let Some((base, region)) = regions.find(to, bytes) else { return false };
                (region.buffer.clone(), (to - base) as usize)
            };
            if !self.overwrite_buffer(to, bytes) { return false; }
            self.span.end_encoding();
            if value == u32::from_le_bytes([value as u8; 4]) {
                let encoder = self.span.command_buffer(GpuPurpose::CommandProcessor).blitCommandEncoder().expect("CP fill encoder");
                encoder.fillBuffer_range_value(&target, NSRange::new(offset, bytes as usize), value as u8);
                encoder.endEncoding();
            } else {
                let pipeline = self.gpu.cp_fill_pipeline.get_or_init(|| {
                    let source = NSString::from_str(r#"
                        #include <metal_stdlib>
                        using namespace metal;
                        kernel void fill_words(device uint* out [[buffer(0)]],
                                               constant uint2& args [[buffer(1)]],
                                               uint i [[thread_position_in_grid]]) {
                            if (i < args.x) out[i] = args.y;
                        }
                    "#);
                    let library = self.gpu.device.newLibraryWithSource_options_error(&source, Some(&compile_options())).ok()?;
                    let function = library.newFunctionWithName(&NSString::from_str("fill_words"))?;
                    self.gpu.device.newComputePipelineStateWithFunction_error(&function).ok()
                });
                let Some(pipeline) = pipeline else { return false };
                let encoder = self.span.encoder(GpuPurpose::CommandProcessor);
                encoder.setComputePipelineState(pipeline);
                let args = [(bytes / 4) as u32, value];
                unsafe {
                    encoder.setBuffer_offset_atIndex(Some(&target), offset, 0);
                    encoder.setBytes_length_atIndex(NonNull::from(&args).cast(), 8, 1);
                }
                encoder.dispatchThreads_threadsPerThreadgroup(size([args[0], 1, 1]), size([64, 1, 1]));
                self.span.end_encoding();
            }
            self.note_write(to, bytes);
            self.gpu.regions.lock().unwrap().note_metadata_fill(to, bytes, value);
            self.gpu.counts.lock().unwrap().gpu_cp_writes += 1;
            true
        })
    }

    fn overwrite_buffer(&mut self, address: u64, bytes: u64) -> bool {
        self.gpu.images.lock().unwrap().give_back(
            &mut self.span, &(address..address + bytes), image::GiveBack::BufferOverwrite,
        ).is_ok()
    }

    fn note_write(&mut self, address: u64, bytes: u64) {
        self.span.cp_write(address..address + bytes);
        label_audit::encoded_cp(self.span.id, address, bytes);
        if let Some(label) = traced_write(address, bytes) {
            trace_label(Instant::now(), self.span.id, label, format_args!("CP write {address:#x}+{bytes:#x}"));
            self.span.traced_writes.push(label);
        }
        self.gpu.host_wrote(gpu_backend::GuestRange { start: address, size: bytes });
    }

    fn record_error(&self, reason: String) {
        // Buffer failures are counted once, by the completion callback.
        if reason != "GPU command buffer" {
            record_reason(&mut self.gpu.counts.lock().unwrap().errors, reason);
        }
    }
}

#[cfg(test)]
#[test]
fn cp_effects_stay_ordered_in_one_command_buffer() {
    struct Guest(Range<u64>);
    impl cp::Guest for Guest {
        fn valid(&self, address: u64, bytes: u64) -> bool {
            address >= self.0.start && address + bytes <= self.0.end
        }

        fn gpu_clock(&self) -> u64 {
            0x1122_3344_5566_7788
        }
    }

    let Some(device) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    let gpu = MetalGpu::open(None).unwrap();
    let buffer = device.newBufferWithLength_options(64, MTLResourceOptions::StorageModeShared).unwrap();
    let words = buffer.contents().cast::<u32>().as_ptr();
    let address = words as u64;
    let guest: Arc<dyn cp::Guest> = Arc::new(Guest(address..address + 64));
    gpu.regions.lock().unwrap().entries.insert(address, Region {
        size: 64, generation: 1, buffer, retire: None,
    });
    let mut recorder = MetalRecorder::new(&gpu, QueueId(0));
    assert!(recorder.encode_fill(&*guest, address, 16, 0xdead_beef));
    assert!(recorder.encode_copy(&*guest, address, address + 16, 16));
    let time = guest.gpu_clock();
    assert!(recorder.encode_cpu_label(&guest, address + 32, 2, None, move || time));
    assert!(recorder.encode_copy(&*guest, address + 32, address + 40, 8));
    recorder.span.finish("CP GPU oracle").unwrap();
    let result = unsafe { std::slice::from_raw_parts(words, 12) };
    assert_eq!(&result[..8], &[0xdead_beef; 8]);
    assert_eq!(&result[8..], &[0x5566_7788, 0x1122_3344, 0x5566_7788, 0x1122_3344]);
    let counts = gpu.counts.lock().unwrap();
    assert_eq!(counts.command_buffers, 1);
    assert_eq!(counts.completion_labels, 1);
}

#[cfg(test)]
#[test]
fn held_label_stays_private_until_publication() {
    struct HeldGuest {
        range: Range<u64>,
        hold: std::sync::mpsc::Sender<Completion>,
    }

    impl cp::Guest for HeldGuest {
        fn valid(&self, address: u64, bytes: u64) -> bool {
            self.range.start <= address && address + bytes <= self.range.end
        }
        fn gpu_clock(&self) -> u64 { 0 }
        fn publish_label(&self, _: QueueId, _: u64, _: u64, _: usize, _: bool, publish: Completion) {
            self.hold.send(publish).unwrap();
        }
    }

    let gpu = MetalGpu::open(None).expect("Metal device");
    let buffer = gpu.device.newBufferWithLength_options(64, MTLResourceOptions::StorageModeShared).unwrap();
    let word = unsafe { std::sync::atomic::AtomicU32::from_ptr(buffer.contents().cast::<u32>().as_ptr()) };
    word.store(0, Ordering::Release);
    let address = word as *const _ as u64;
    let (hold, held) = std::sync::mpsc::channel();
    let guest: Arc<dyn cp::Guest> = Arc::new(HeldGuest { range: address..address + 64, hold });
    let mut recorder = MetalRecorder::new(&gpu, QueueId(0));
    assert!(recorder.encode_cpu_label(&guest, address, 1, Some(false), || 11));
    recorder.flush();
    let publish = held.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
    let (ready, retired) = std::sync::mpsc::channel();
    recorder.on_complete(Box::new(move || ready.send(()).unwrap()));
    assert!(recorder.encode_cpu_label(&guest, address + 4, 1, None, || 23));
    recorder.span.finish("GPU progress past held label").unwrap();
    assert_eq!(word.load(Ordering::Acquire), 0);
    let later = unsafe { std::sync::atomic::AtomicU32::from_ptr((address as *mut u32).add(1)) };
    assert_eq!(later.load(Ordering::Acquire), 23);
    assert!(retired.try_recv().is_err());
    publish();
    retired.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
    assert_eq!(word.load(Ordering::Acquire), 11);
}
