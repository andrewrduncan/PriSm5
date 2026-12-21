//! A guest queue's recorder and its native command processor.

use super::*;

pub(super) struct MetalRecorder<'a> {
    gpu: &'a MetalGpu,
    span: Span<'a>,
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
            if self.span.guest_wait {
                self.synchronize();
            }
            let render_lock = Timing::start(&self.gpu.profile.render_lock_ns);
            let _render_guard = has_draw.then(|| self.gpu.render_active.lock().unwrap());
            drop(render_lock);
            let span = &mut self.span;
            for work in &list.work()[nodes] {
                match work.node.op {
                    Op::Dispatch(dispatch) => {
                        let result = self.gpu.dispatch(span, list, work, dispatch);
                        let mut c = self.gpu.counts.lock().unwrap();
                        match result {
                            Ok(()) => c.dispatches += 1,
                            Err(reason) => record_reason(&mut c.skipped_dispatches, reason),
                        }
                    }
                    Op::Draw(draw) => {
                        let result = self.gpu.draw(span, list, work, draw);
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

    fn encode_cp(&mut self, guest: &dyn cp::Guest, list: &WorkList, work: &Work) -> bool {
        let mut label = [0u32; 2];
        let (address, words, cpu_label) = match work.node.op {
            Op::Release(release) => match release.data_kind() {
                0 => return true,
                kind @ (1 | 2) => {
                    label = [release.data as u32, (release.data >> 32) as u32];
                    (release.address, &label[..kind as usize], release.raises())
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
                    false,
                )
            }
            Op::Memory(_) => return false,
            _ => return true,
        };
        let bytes = std::mem::size_of_val(words);
        if address % 4 != 0 || !guest.valid(address, bytes as u64) {
            return false;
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
            if cpu_label {
                let Some(fence) = self.gpu.device.newSharedEvent() else {
                    return false;
                };
                let publish = Fence(fence.clone());
                let words = words.len();
                // The queue ticket retains this mapped range until the handler
                // publishes the label and its completion item.
                let release = Box::new(move || {
                    for (i, word) in label[..words].iter().enumerate() {
                        unsafe {
                            std::sync::atomic::AtomicU32::from_ptr((address as *mut u32).add(i))
                        }
                        .store(*word, Ordering::Release);
                    }
                    publish.signal();
                });
                self.span.command_buffer();
                self.span.submit_buffer(Some(release));
                self.span.gate = Some(fence);
                self.span.cp_write(address..address + bytes as u64);
                self.gpu.counts.lock().unwrap().completion_labels += 1;
                return true;
            }
            let source = unsafe {
                self.gpu.device.newBufferWithBytes_length_options(
                    NonNull::new(words.as_ptr().cast_mut().cast()).unwrap(),
                    bytes,
                    MTLResourceOptions::StorageModeShared,
                )
            };
            let Some(source) = source else { return false };
            // Tracked buffers keep CP writes ordered with shader reads and writes
            // in the previous and next encoder.
            self.span.end_encoding();
            let encoder = self
                .span
                .command_buffer()
                .blitCommandEncoder()
                .expect("CP blit encoder");
            unsafe {
                encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    &source, 0, &target, offset, bytes,
                );
            }
            encoder.endEncoding();
            self.span.cp_write(address..address + bytes as u64);
            self.gpu.counts.lock().unwrap().gpu_cp_writes += 1;
            true
        })
    }

    fn encode_wait(&mut self, guest: Arc<dyn cp::Guest>, wait: Wait, stop: Arc<AtomicBool>) {
        if !wait.at.compares_memory() {
            return;
        }
        autoreleasepool(|_| {
            self.span.submit_buffer(None);
            let preceding = self
                .span
                .in_flight
                .as_ref()
                .is_some_and(|(_, c)| c.is_pending());
            if !preceding && cp::memory_wait_met(&*guest, &wait) {
                return;
            }
            let event = self.gpu.device.newSharedEvent().expect("label wait event");
            let fence = Fence(event.clone());
            let (ready, start) = std::sync::mpsc::channel();
            self.span.on_complete(Box::new(move || {
                let _ = ready.send(());
            }));
            // Observe the real guest word. A shader, the CPU or either CP
            // queue may write it, so an address alone cannot identify a producer.
            std::thread::spawn(move || {
                let _ = start.recv();
                cp::poll_wait(&*guest, &wait, &stop);
                fence.signal();
            });
            self.span.gate = Some(event);
            self.span.guest_wait = true;
            self.span.command_buffer();
            self.gpu.counts.lock().unwrap().gpu_label_waits += 1;
        });
    }

    fn synchronize(&mut self) {
        autoreleasepool(|_| {
            if let Err(reason) = self.span.finish() {
                self.record_error(reason);
            }
        });
    }

    fn on_complete(&mut self, complete: Completion) {
        self.span.on_complete(complete);
    }

    fn flush(&mut self) {
        autoreleasepool(|_| self.span.submit_buffer(None));
    }
}

impl<'a> MetalRecorder<'a> {
    pub(super) fn new(gpu: &'a MetalGpu, queue: QueueId) -> Self {
        Self {
            gpu,
            span: Span::new(gpu, queue),
        }
    }

    fn record_error(&self, reason: String) {
        // Buffer failures are counted once, by the completion callback.
        if reason != "GPU command buffer" {
            record_reason(&mut self.gpu.counts.lock().unwrap().errors, reason);
        }
    }
}
