//! Split synchronization-free recording into contiguous chunks.

use super::*;

const MIN_CHUNK: usize = 16;

pub(super) fn chunk_size(records: usize) -> usize {
    if records < MIN_CHUNK * 2 {
        return records.max(1);
    }
    let workers = std::thread::available_parallelism().map_or(2, |n| (n.get() / 2).clamp(2, 8));
    records.div_ceil(workers).max(MIN_CHUNK)
}

struct RecordedCommand(Command);

// Workers own their command buffers and all encoders until recording ends.
// The queue thread then becomes the sole owner and commits in work-list order.
unsafe impl Send for RecordedCommand {}

struct DispatchRecord {
    state: DispatchState,
    compiled: Compiled,
    groups: [u32; 3],
    threads: u32,
    accesses: Vec<image::BufferAccess>,
    program: Range<u64>,
    snapshot: Option<(Buffer, Buffer)>,
}

struct Recording<'a> {
    queue: CommandQueue,
    table: &'a Buffer,
    resources: &'a [Buffer],
    records: &'a [DispatchRecord],
}

// The worker only binds retained resources. Imported contents are accessed
// by the GPU, and the worker creates its own encoder and command buffer.
unsafe impl Send for Recording<'_> {}

impl Recording<'_> {
    fn record(self) -> Option<RecordedCommand> {
        autoreleasepool(|_| encode(&self.queue, self.table, self.resources, self.records))
    }
}

impl MetalGpu {
    pub(super) fn record_parallel_dispatches(
        &self, span: &mut Span, list: &WorkList, work: Range<usize>,
    ) -> bool {
        if work.len() < MIN_CHUNK * 2 || span.render.is_some()
            || span.guest_wait.is_some() || span.gate.is_some()
        {
            return false;
        }
        let mut regions = self.regions.lock().unwrap();
        regions.collect();
        let mut images = self.images.lock().unwrap();
        regions.retire_images(&mut images);
        let mut records = Vec::<DispatchRecord>::new();
        for node in &list.work()[work] {
            let (dispatch, groups) = match node.node.op {
                Op::Dispatch(d @ Dispatch::Direct { groups, .. }) => (d, groups),
                Op::State(_) | Op::Marker(_) | Op::Nop | Op::Control(_) => continue,
                _ => return false,
            };
            let state = DispatchState::read(list, node, dispatch);
            let Some(threads) = state.launch.metal_threads() else { return false };
            let Ok(code) = regions.program(span, state.base, "unmapped compute program") else { return false };
            let program = state.base..state.base + code.words.len() as u64 * 4;
            if state.full && metadata::full_fill(&code.words, state.launch, groups, state.user).is_some() {
                return false;
            }
            let Some(entry) = self.pipelines.lock().unwrap().get(&(code, state.launch, false)).cloned()
                else { return false };
            let Some(Ok(compiled)) = entry.pipeline.get() else { return false };
            if !compiled.images.is_empty() || compiled.scratch_per_lane != 0
                || threads as usize > compiled.pipeline.maxTotalThreadsPerThreadgroup()
            {
                return false;
            }
            let accesses = image::buffer_ranges(&compiled.buffers, &regions, &state.user, state.base);
            if compiled.buffers.untracked_accesses || accesses.len() != compiled.buffers.resources.len()
                || accesses.iter().any(|a| !a.sized || images.overlaps_owned(&a.range))
            {
                return false;
            }
            let intersects = |a: &Range<u64>, b: &Range<u64>| a.start < b.end && b.start < a.end;
            for previous in &records {
                if previous.accesses.iter().any(|a| a.written && intersects(&a.range, &program))
                    || accesses.iter().any(|a| a.written && intersects(&a.range, &previous.program))
                    || accesses.iter().any(|a| previous.accesses.iter().any(|b| {
                        (a.written || b.written) && intersects(&a.range, &b.range)
                    }))
                {
                    return false;
                }
            }
            let snapshot = regions.snapshot_table(span, &self.device, &accesses);
            records.push(DispatchRecord { state, compiled: compiled.clone(), groups, threads, accesses, program, snapshot });
        }
        if records.len() < MIN_CHUNK * 2 {
            return false;
        }
        let Some(table) = regions.table(&self.device, &self.profile) else { return false };
        let resources: Vec<_> = regions.entries.values().map(|r| r.buffer.clone()).collect();
        let chunk_size = chunk_size(records.len());
        let commands = std::thread::scope(|scope| {
            let recordings: Vec<_> = records.chunks(chunk_size).map(|chunk| {
                let recording = Recording {
                    queue: span.queue.clone(), table: &table, resources: &resources, records: chunk,
                };
                scope.spawn(move || recording.record())
            }).collect();
            recordings.into_iter().map(|job| job.join().expect("Metal recording worker"))
                .collect::<Option<Vec<_>>>()
        });
        let Some(commands) = commands else { return false };
        span.submit_buffer();
        for (command, chunk) in commands.into_iter().zip(records.chunks(chunk_size)) {
            span.cb = Some(command.0);
            span.purpose = Some(GpuPurpose::Dispatch);
            span.has_shader_writes = true;
            for dispatch in chunk {
                span.snapshots.extend(dispatch.snapshot.as_ref().map(|(_, buffer)| buffer.clone()));
                images.buffer_writes(span, &dispatch.accesses);
            }
            span.submit_buffer();
        }
        self.counts.lock().unwrap().dispatches += records.len() as u64;
        true
    }
}

fn encode(queue: &CommandQueue, table: &Buffer, resources: &[Buffer], records: &[DispatchRecord]) -> Option<RecordedCommand> {
    let command = queue.commandBuffer()?;
    let enc = command.computeCommandEncoder()?;
    for resource in resources {
        enc.useResource_usage(ProtocolObject::from_ref(&**resource), MTLResourceUsage::Read | MTLResourceUsage::Write);
    }
    for record in records {
        let (table, snapshot) = record.snapshot.as_ref().map_or((table, None), |(table, snapshot)| (table, Some(snapshot)));
        if let Some(snapshot) = snapshot {
            enc.useResource_usage(ProtocolObject::from_ref(&**snapshot), MTLResourceUsage::Read);
        }
        enc.setComputePipelineState(&record.compiled.pipeline);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(table), 0, REGION_BUFFER);
            enc.setBytes_length_atIndex(NonNull::from(&record.state.user).cast(), 64, USER_BUFFER);
            enc.setBytes_length_atIndex(NonNull::from(&record.state.base).cast(), 8, CODE_BASE_BUFFER);
        }
        if !record.groups.contains(&0) {
            enc.dispatchThreadgroups_threadsPerThreadgroup(size(record.groups), size([record.threads, 1, 1]));
        }
    }
    enc.endEncoding();
    Some(RecordedCommand(command))
}

#[cfg(test)]
#[test]
fn records_independent_dispatches_and_keeps_record_time_inputs() {
    use guest_gpu::{ir::{Body, Node, Source, State}, worklist::Builder};
    use rdna::asm::{Asm, Src::*};

    let gpu = MetalGpu::open(None).expect("Metal device");
    let buffer = gpu.device.newBufferWithLength_options(16384, MTLResourceOptions::StorageModeShared).unwrap();
    let base = 0x10000;
    let words = buffer.contents().cast::<u32>().as_ptr();
    let mut shader = Asm::new();
    shader.mubuf("buffer_load_dword", 1, 0, 0, I(0), 0, false, false);
    shader.sopp("s_waitcnt", 0);
    shader.mubuf("buffer_store_dword", 1, 0, 4, I(0), 0, false, false);
    shader.end();
    let shader = shader.words();
    unsafe {
        std::ptr::copy_nonoverlapping(shader.as_ptr(), words, shader.len());
        words.add(256).write(7);
    }
    gpu.regions.lock().unwrap().entries.insert(base, Region { size: 16384, generation: 1, buffer, retire: None });

    let work = |outputs: Range<usize>| {
        let mut list = Builder::new(1024, 1024, 1024, &[]);
        let source = Source { address: base, words: 1 };
        let set = |list: &mut Builder, byte: u32, words: &[u32]| {
            list.push(Node { source, header: 0, op: Op::State(State::Set {
                bank: Bank::Shader, first: (byte - 0xb000) / 4,
                values: Body { first: 0, count: words.len() as u32 },
            }) }, &|i| words[i as usize]).unwrap();
        };
        set(&mut list, 0xb81c, &[1, 1, 1]);
        set(&mut list, 0xb830, &[(base >> 8) as u32, 0]);
        set(&mut list, 0xb848, &[0, 16]);
        let dispatch = Dispatch::Direct { groups: [1, 1, 1], initiator: 0x8001 };
        for i in outputs {
            let inputs = rdna::conformance::raw_buffer(base + 1024, 4);
            let output = rdna::conformance::raw_buffer(base + (i * 4) as u64, 4);
            set(&mut list, 0xb900, &[inputs, output].concat());
            list.push(Node { source, header: 0, op: Op::Dispatch(dispatch) }, &|_| 0).unwrap();
        }
        list.take(None).0
    };

    let mut span = Span::new(&gpu, QueueId(0));
    let first = work(512..513);
    let node = first.work().last().unwrap();
    let Op::Dispatch(dispatch) = node.node.op else { unreachable!() };
    gpu.dispatch(&mut span, &first, node, dispatch).unwrap();
    unsafe { words.add(256).write(13); }
    span.finish("test snapshot").unwrap();
    assert_eq!(unsafe { words.add(512).read() }, 7);

    let run = work(513..545);
    assert!(gpu.record_parallel_dispatches(&mut span, &run, 0..run.work().len()));
    span.finish("test parallel dispatches").unwrap();
    for i in 513..545 {
        assert_eq!(unsafe { words.add(i).read() }, 13);
    }
}
