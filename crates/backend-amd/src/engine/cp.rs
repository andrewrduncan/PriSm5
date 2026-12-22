//! Guest CP packets encoded by the standalone AMD backend.
use super::NativeBackend;
use crate::submit::{Entry, Item};
use crate::sync::QueueId;
use gpu_backend::WorkList;
use guest_gpu::ir::{Control, Memory, Op, Sync};
use guest_gpu::registers::Bank;
use guest_gpu::worklist::Work;

/// The wait as a ring poll, if the last item of `out` touching its word is a label write
/// whose value satisfies it (bounded: that write is ahead on the same ring). Shader work or any
/// other access between ends the search unproved.
pub(super) fn in_list_label(out: &[Entry], wait: guest_gpu::ir::Wait, lane: QueueId) -> Option<Item> {
    let bytes = if wait.at.wide { 8 } else { 4 };
    let addr = wait.at.address;
    for e in out.iter().rev() {
        match &e.item {
            Item::LabelWrite { va, value, wide, .. } if (*va == addr && *wide == wait.at.wide) || (*wide && !wait.at.wide && (*va == addr || va.checked_add(4) == Some(addr))) => {
                // (A 32-bit wait on a half of a 64-bit label: that half's value.)
                let value = if *wide && !wait.at.wide { if *va == addr { *value & 0xffff_ffff } else { *value >> 32 } } else { *value };
                if !wait.test.satisfied(value) {
                    return None;
                }
                let (reference, mask) = super::narrow(wait.at.wide, wait.test.reference, wait.test.mask)?;
                let cmp = super::cmp(wait.test.function)?;
                let high = wait.at.wide && wait.test.mask & 0xffff_ffff == 0;
                return Some(Item::LabelWait { va: addr + if high { 4 } else { 0 }, reference, mask, cmp, writer: Some(crate::sync::Ticket { queue: lane, seq: 0 }) });
            }
            Item::Barrier | Item::CpBarrier { .. } | Item::Notify | Item::PfpSyncMe => {}
            other if matches!(other, Item::LabelWrite { .. } | Item::WriteData { .. })
                && other.cp_memory_ranges().all(|(a, n)| a + n <= addr || addr + bytes <= a) => {}
            _ => return None,
        }
    }
    None
}

#[derive(Clone, Copy, Default)]
pub(super) enum Predicate {
    #[default]
    Off,
    Memory { address: u64, control: u32, width: u64 },
    Unsupported,
}

impl NativeBackend {
    /// Returns false for operations owned by another part of the native engine.
    pub(super) fn append_cp(
        &self, lane: QueueId, list: &WorkList, work: &Work, completion: Option<u64>,
        out: &mut Vec<Entry>,
    ) -> Result<bool, String> {
        let node = work.node;
        if let Op::Control(Control::Predication { control, address, count }) = node.op {
            let mode = (control >> 16) & 7;
            let predicate = match mode {
                0 => Predicate::Off,
                3 | 4 if lane == QueueId(0) && count == 0 => Predicate::Memory {
                    address,
                    control: control & ((7 << 16) | (1 << 8)),
                    width: if mode == 3 { 8 } else { 4 },
                },
                _ => Predicate::Unsupported,
            };
            self.cp_predicates.lock().unwrap()[lane.0 as usize] = predicate;
            if matches!(predicate, Predicate::Unsupported) {
                return Err(format!("{:#x}: unsupported SET_PREDICATION mode", node.source.address));
            }
            return Ok(true);
        }
        if !matches!(node.op, Op::Memory(_) | Op::Release(_) | Op::Sync(_) | Op::Wait(_)) {
            return Ok(false);
        }
        let source = node.source.address;
        let error = |reason| format!("{source:#x}: {reason}");
        let mapped = |at, bytes| {
            let start = std::time::Instant::now();
            let live = self.queues.vm().gpu_live(at, bytes);
            let elapsed = start.elapsed();
            if elapsed.as_micros() >= 50 {
                super::time("other: VM checks >=50us (nested)", elapsed);
            }
            live
        };
        let validate = |item: &Item| {
            if item.cp_memory_ranges().all(|(at, bytes)| mapped(at, bytes)) {
                Ok(())
            } else {
                Err(error("CP memory range is not resident in the native VM"))
            }
        };
        let predicate = if node.predicated() {
            self.cp_predicates.lock().unwrap()[lane.0 as usize]
        } else {
            Predicate::Off
        };
        if let Op::Release(release) = node.op {
            if !matches!(predicate, Predicate::Off) {
                return Err(error("predicated RELEASE_MEM needs a conditional fence"));
            }
            let bytes = match release.data_kind() {
                0 => 0,
                1 => 4,
                2 | 3 => 8,
                _ => return Err(error("unsupported RELEASE_MEM data selection")),
            };
            if bytes != 0 {
                check_range(release.address, bytes, bytes).map_err(error)?;
            }
            if release.raises() && completion.is_none() {
                return Err(error("RELEASE_MEM interrupt has no work-list completion item"));
            }
            let first = out.len();
            self.release(out, release, completion, source)?;
            for entry in &out[first..] {
                validate(&entry.item)?;
            }
            return Ok(true);
        }
        let item = match node.op {
            Op::Memory(memory) => memory_item(
                memory, || list.body(work),
                |at| register_shadow(list, work, at),
            ).map_err(error)?,
            Op::Sync(Sync::PfpSyncMe) => (lane == QueueId(0)).then_some(Item::PfpSyncMe),
            Op::Sync(Sync::Acquire { .. }) => Some(Item::CpBarrier {
                // Host GCR layout is encoded by Ib, including gfx12's different
                // caches. Honor the guest instruction-cache invalidate while
                // conservatively synchronizing the data caches.
                instruction: list.body(work).get(6).is_none_or(|gcr| gcr & 3 != 0),
            }),
            Op::Sync(Sync::Event { counters: None, .. }) => Some(Item::CpBarrier { instruction: false }),
            Op::Sync(Sync::Event { event, counters: Some(va) })
                if lane == QueueId(0) && matches!(event & 0x3f, Sync::ZPASS_DONE | Sync::PIXEL_PIPE_STAT_DUMP) =>
            {
                check_range(va, 256, 8).map_err(error)?;
                Some(Item::OcclusionSample { va })
            }
            Op::Sync(Sync::Event { counters: Some(_), .. }) => return Err(error("event needs native graphics counter state")),
            Op::Wait(wait) if wait.at.compares_memory() => {
                let bytes = if wait.at.wide { 8 } else { 4 };
                check_range(wait.at.address, bytes, 4).map_err(error)?;
                // A resolved comparison emits only a cache barrier. Real ring
                // polls still pass validate() below and the final VM guard.
                if !super::stream::enabled() && !mapped(wait.at.address, bytes) {
                    return Err(error("WAIT_REG_MEM address is not resident in the native VM"));
                }
                // In-list (walk's Host::in_list_waits): this list's own label write, earlier
                // on this ring with nothing between, satisfies it. Poll on the ring: it ends,
                // and later work sees all the release ordered. Otherwise the walker sealed
                // and tested it on the CPU already: no second, unbounded poll.
                Some(in_list_label(out, wait, lane).unwrap_or(Item::CpBarrier { instruction: false }))
            }
            // The guest CP does not block on register comparisons. In native
            // mode those register values live in the work-list state shadow.
            Op::Wait(_) => None,
            _ => unreachable!(),
        };
        if let Some(item) = item {
            let item = match (predicate, item) {
                (Predicate::Off, item) => item,
                (Predicate::Memory { address, control, width }, Item::WriteData { va, data }) => {
                    check_range(address, width, width).map_err(error)?;
                    out.push(Entry { item_seq: 0, item: Item::CpBarrier { instruction: false } });
                    Item::PredicatedWriteData { va, data, address, control }
                }
                _ => return Err(error("unsupported predicated CP operation")),
            };
            validate(&item)?;
            if matches!(item, Item::DmaCopy { .. } | Item::DmaFill { .. } | Item::CopyData { .. }) {
                out.push(Entry { item_seq: 0, item: Item::CpBarrier { instruction: false } });
            }
            out.push(Entry { item_seq: 0, item });
        }
        if let Some(seq) = completion {
            out.push(Entry { item_seq: seq, item: Item::Notify });
        }
        Ok(true)
    }
}

fn register_shadow(list: &WorkList, work: &Work, address: u64) -> Result<u32, &'static str> {
    let address = u32::try_from(address).map_err(|_| "CP register address exceeds 32 bits")?;
    let address = if address < 0x10000 && !(0xb000..0xc000).contains(&address) { address * 4 } else { address };
    let (bank, base) = match address {
        0xb000..=0xbfff => (Bank::Shader, 0xb000),
        0x28000..=0x2ffff => (Bank::Context, 0x28000),
        0x30000..=0x3ffff => (Bank::Uconfig, 0x30000),
        _ => return Err("CP register source is outside the native register shadow"),
    };
    let register = (address - base) / 4;
    if bank == Bank::Shader && list.deferred(work.state).iter().any(|pending| pending.register == register) {
        return Err("CP register source is produced by earlier native work");
    }
    Ok(list.register(work.state, bank, register as usize))
}

fn check_range(at: u64, bytes: u64, alignment: u64) -> Result<(), &'static str> {
    // The VM interval lookup itself assumes addition cannot wrap.
    if at == 0 || bytes == 0 || at % alignment != 0 || at.checked_add(bytes).is_none() {
        return Err("invalid CP memory range or alignment");
    }
    Ok(())
}

fn memory_item<'a>(
    memory: Memory, body: impl FnOnce() -> &'a [u32],
    register: impl Fn(u64) -> Result<u32, &'static str>,
) -> Result<Option<Item>, &'static str> {
    let item = match memory {
        // The walker folds register WRITE_DATA and resolved COPY_DATA into
        // the guest register snapshots consumed by subsequent work.
        Memory::Write { destination: 0, .. } | Memory::Copy { destination: 0, .. } => return Ok(None),
        Memory::Write { destination: 1 | 2 | 5, fixed_address, address, .. } => {
            let words = body();
            if words.is_empty() {
                return Ok(None);
            }
            let words = if fixed_address { &words[words.len() - 1..] } else { words };
            if words.len() > 0x3ffd {
                return Err("WRITE_DATA payload exceeds the PM4 packet limit");
            }
            check_range(address, words.len() as u64 * 4, 4)?;
            Item::WriteData { va: address, data: words.to_vec() }
        }
        Memory::Copy { source, destination: 1 | 2 | 5, wide, from, to } => {
            let bytes = if wide { 8 } else { 4 };
            check_range(to, bytes, bytes)?;
            match source {
                1 | 2 => {
                    check_range(from, bytes, bytes)?;
                    if from == to {
                        return Ok(None);
                    }
                    Item::CopyData { src: from, dst: to, wide }
                }
                0 | 5 => {
                    let value = if source == 0 { u64::from(register(from)?) } else { from };
                    let data = if wide { vec![value as u32, (value >> 32) as u32] } else { vec![value as u32] };
                    Item::WriteData { va: to, data }
                }
                // The guest compatibility path exposes the GPU clock for
                // both the free-running counter and timestamp selectors.
                4 | 9 => Item::ClockCopy { va: to, wide },
                _ => return Err("unsupported COPY_DATA source"),
            }
        }
        Memory::Dma(dma) => {
            if dma.to_register() {
                // The guest CP ignores DMA writes to the register address space.
                return Ok(None);
            }
            if !matches!(dma.destination(), 0 | 3) {
                return Err("CP DMA destination needs native GDS");
            }
            let bytes = dma.bytes();
            if bytes == 0 {
                return Ok(None);
            }
            if dma.from_register() || dma.source() == 2 {
                let value = if dma.source() == 2 { dma.from as u32 } else { register(dma.from)? };
                // Register copies write at least one word for any nonzero size.
                // Immediate fills write whole words unless the destination is fixed.
                let fill_bytes = if dma.to_fixed() {
                    4
                } else if dma.source() == 2 {
                    bytes & !3
                } else {
                    (bytes & !3).max(4)
                };
                if fill_bytes == 0 {
                    return Ok(None);
                }
                check_range(dma.to, fill_bytes, 4)?;
                return Ok(Some(Item::DmaFill { dst: dma.to, bytes: fill_bytes, value }));
            }
            if !matches!(dma.source(), 0 | 3) || dma.from_fixed() && !dma.to_fixed() {
                return Err("CP DMA source needs native GDS or has fixed addressing");
            }
            if dma.to_fixed() {
                let words = bytes / 4;
                if words == 0 {
                    return Ok(None);
                }
                let mut source = if dma.from_fixed() {
                    dma.from
                } else {
                    dma.from.checked_add((words - 1) * 4).ok_or("CP DMA fixed-destination source overflows")?
                };
                check_range(source, 4, 4)?;
                check_range(dma.to, 4, 4)?;
                if source == dma.to {
                    if dma.from_fixed() || words == 1 {
                        return Ok(None);
                    }
                    // The penultimate iteration already overwrote the final source
                    // word. The final iteration reads that newly written value.
                    source -= 4;
                    check_range(source, 4, 4)?;
                }
                return Ok(Some(Item::CopyData { src: source, dst: dma.to, wide: false }));
            }
            check_range(dma.from, bytes, 1)?;
            check_range(dma.to, bytes, 1)?;
            if dma.from == dma.to {
                return Ok(None);
            }
            if bytes.div_ceil(dma.from.abs_diff(dma.to)) > crate::pm4::MAX_DMA_MOVE_PIECES {
                return Err("overlapping CP DMA needs a native staging buffer");
            }
            Item::DmaCopy { src: dma.from, dst: dma.to, bytes }
        }
        Memory::LodStats { buffer, size, .. } => {
            if buffer == 0 {
                return Ok(None);
            }
            // Standalone uses the existing all-banks-sampled stand-in until native draws
            // collect LOD counters. The caller owns the 64-byte header.
            const HEADER_BYTES: u64 = 64;
            const BANK_BYTES: u64 = 8 * 256;
            if u64::from(size) < HEADER_BYTES + BANK_BYTES {
                return Err("LOD statistics buffer is too short");
            }
            let banks = buffer.checked_add(HEADER_BYTES).ok_or("LOD statistics address overflows")?;
            check_range(banks, BANK_BYTES, 4)?;
            Item::WriteData { va: banks, data: [0, 0x00ff_ffff].repeat(256) }
        }
        Memory::Write { .. } | Memory::Copy { .. } => return Err("unsupported CP destination"),
    };
    Ok(Some(item))
}

#[cfg(test)]
mod tests {
    use super::*;
    use guest_gpu::ir::{Body, Dma};

    #[test]
    fn graphics_predication_is_scoped_to_its_native_write() {
        use crate::pm4::{pkt3, Ib, SET_PREDICATION, WRITE_DATA};

        let mut ib = Ib::new(false);
        ib.predicated_write_data(0x2000, &[42], 0x1100, (4 << 16) | (1 << 8));
        ib.write_data(0x2004, &[43]);
        assert_eq!(ib.w[0], pkt3(SET_PREDICATION, 2));
        assert_eq!(ib.w[4], pkt3(WRITE_DATA, 3) | 1);
        assert_eq!(&ib.w[9..13], &[pkt3(SET_PREDICATION, 2), 0, 0, 0]);
        assert_eq!(ib.w[13], pkt3(WRITE_DATA, 3));

        let item = Item::PredicatedWriteData {
            va: 0x2000, data: vec![42], address: 0x1100, control: 3 << 16,
        };
        assert_eq!(item.cp_memory_ranges().collect::<Vec<_>>(), [(0x1100, 8), (0x2000, 4)]);
    }

    #[test]
    fn fixed_write_and_copy_use_only_the_encoded_width() {
        let fixed = Memory::Write {
            destination: 5, fixed_address: true, address: 0x2ffc, data: Body { first: 3, count: 2 },
        };
        assert!(matches!(memory_item(fixed, || &[1, 2], |_| Ok(0)),
            Ok(Some(Item::WriteData { va: 0x2ffc, data })) if data == [2]));
        let copy = Memory::Copy { source: 1, destination: 5, wide: true, from: 0x1000, to: 0x2ff8 };
        assert!(matches!(memory_item(copy, || &[], |_| Ok(0)),
            Ok(Some(Item::CopyData { src: 0x1000, dst: 0x2ff8, wide: true }))));
    }

    #[test]
    fn dma_keeps_native_bounds_and_ring_constraints() {
        let fill = Dma { control: 2 << 29, command: 4096, from: 0, to: 0x2000 };
        assert!(matches!(memory_item(Memory::Dma(fill), || &[], |_| Ok(0)),
            Ok(Some(Item::DmaFill { dst: 0x2000, bytes: 4096, value: 0 }))));
        let mut mec = crate::pm4::Ib::new(false);
        mec.dma_fill_on_ring(0x2000, 4096, 0, true);
        assert_eq!(mec.w[1] >> 31, 0);
        assert_eq!(mec.w[6], 4096);
        let wrapping = Dma { to: u64::MAX - 4095, ..fill };
        assert!(memory_item(Memory::Dma(wrapping), || &[], |_| Ok(0)).is_err());
        let overlap = Dma { control: 0, command: 4096, from: 0x1000, to: 0x1800 };
        assert!(matches!(memory_item(Memory::Dma(overlap), || &[], |_| Ok(0)),
            Ok(Some(Item::DmaCopy { src: 0x1000, dst: 0x1800, bytes: 4096 }))));
        let small_gap = Dma { to: 0x1001, ..overlap };
        assert!(memory_item(Memory::Dma(small_gap), || &[], |_| Ok(0)).is_err());
        let byte_copy = Dma { command: 3, from: 0x1001, to: 0x2003, ..overlap };
        assert!(matches!(memory_item(Memory::Dma(byte_copy), || &[], |_| Ok(0)),
            Ok(Some(Item::DmaCopy { src: 0x1001, dst: 0x2003, bytes: 3 }))));
        let fixed_dst = Dma { command: (1 << 29) | 4096, to: 0x2000, ..overlap };
        assert!(matches!(memory_item(Memory::Dma(fixed_dst), || &[], |_| Ok(0)),
            Ok(Some(Item::CopyData { src: 0x1ffc, dst: 0x2000, wide: false }))));
    }

    #[test]
    fn native_cp_access_distinguishes_sources_from_destinations() {
        let packets = [
            (Item::DmaCopy { src: 0x1000, dst: 0x2000, bytes: 7 },
                (Some((0x1000, 7)), Some((0x2000, 7)))),
            (Item::PredicatedWriteData { va: 0x2000, data: vec![42], address: 0x3000, control: 3 << 16 },
                (Some((0x3000, 8)), Some((0x2000, 4)))),
            (Item::DmaFill { dst: 0x2000, bytes: 8, value: 0 },
                (None, Some((0x2000, 8)))),
            (Item::LabelWait { va: 0x3000, reference: 1, mask: !0, cmp: crate::pm4::Cmp::Equal, writer: None },
                (Some((0x3000, 4)), None)),
        ];
        for (item, access) in packets {
            assert_eq!(item.cp_access(), access, "{item:?}");
        }
    }

    #[test]
    fn fixed_destination_dma_matches_the_sequential_guest_copy() {
        let addr = |word: usize| 0x2000 + word as u64 * 4;
        let index = |va: u64| ((va - 0x2000) / 4) as usize;
        for fixed_source in [false, true] {
            for words in 0..=4 {
                for destination in 0..6 {
                    let packet = Dma {
                        control: 0,
                        command: (1 << 29) | (u32::from(fixed_source) << 28) | (words as u32 * 4 + 3),
                        from: addr(1),
                        to: addr(destination),
                    };
                    let mut expected = [11, 22, 33, 44, 55, 66];
                    let mut actual = expected;
                    for i in 0..words {
                        expected[destination] = expected[if fixed_source { 1 } else { 1 + i }];
                    }
                    if let Some(item) = memory_item(Memory::Dma(packet), || &[], |_| Ok(0)).unwrap() {
                        let Item::CopyData { src, dst, wide: false } = item else { panic!("{item:?}") };
                        actual[index(dst)] = actual[index(src)];
                    }
                    assert_eq!(actual, expected, "{packet:?}");
                }
            }
        }
    }

    #[test]
    fn short_dma_from_a_register_writes_one_dword() {
        let dma = Dma { control: 0, command: (1 << 26) | 3, from: 0xb000, to: 0x2000 };
        let item = memory_item(Memory::Dma(dma), || &[], |reg| {
            assert_eq!(reg, 0xb000);
            Ok(0xdead_beef)
        });
        assert!(matches!(item, Ok(Some(Item::DmaFill { dst: 0x2000, bytes: 4, value: 0xdead_beef }))));
        let immediate = Dma { control: 2 << 29, command: 3, ..dma };
        assert!(matches!(memory_item(Memory::Dma(immediate), || &[], |_| unreachable!()), Ok(None)));
    }

    #[test]
    fn an_in_list_wait_polls_on_the_ring_only_after_its_own_satisfying_label_write() {
        use crate::submit::When;
        use guest_gpu::ir::Wait;
        use guest_gpu::pm4::{WaitAddress, WaitComparison};
        let wait = |value: u64| Wait { at: WaitAddress { control: 3 | 1 << 4, address: 0x5000, wide: false }, test: WaitComparison { function: 3, reference: value, mask: 0xffff_ffff } };
        let e = |item: Item| Entry { item_seq: 0, item };
        let label = |va: u64, value: u64| e(Item::LabelWrite { va, value, wide: false, when: When::EndOfPipe, cpu_visible: false });
        let lane = QueueId(0);
        // Its release, then a barrier and another label: a ring poll on this lane.
        let out = [label(0x5000, 1), e(Item::Barrier), label(0x6000, 9)];
        match in_list_label(&out, wait(1), lane) {
            Some(Item::LabelWait { va: 0x5000, reference: 1, writer: Some(w), .. }) => assert_eq!(w.queue, lane),
            other => panic!("{other:?}"),
        }
        // A 32-bit wait on the high half of a 64-bit label.
        let wide = [e(Item::LabelWrite { va: 0x4ffc, value: 1 << 32 | 9, wide: true, when: When::EndOfPipe, cpu_visible: false })];
        assert!(matches!(in_list_label(&wide, wait(1), lane), Some(Item::LabelWait { va: 0x5000, reference: 1, .. })));
        assert!(in_list_label(&wide, wait(9), lane).is_none());
        let resolved = in_list_label(&out, wait(2), lane).unwrap_or(Item::CpBarrier { instruction: false });
        assert_eq!(resolved.cp_memory_ranges().count(), 0);
        assert_eq!(in_list_label(&out, wait(1), lane).unwrap().cp_memory_ranges().collect::<Vec<_>>(), [(0x5000, 4)]);
        // Another value: unproved (the CPU tested it; no poll).
        assert!(in_list_label(&out, wait(2), lane).is_none());
        // No write of it in the list (the release was skipped): unproved, never an unbounded poll.
        assert!(in_list_label(&out[1..], wait(1), lane).is_none());
        // An overlapping later write, or any other work between: unproved.
        let over = [label(0x5000, 1), e(Item::WriteData { va: 0x5000, data: vec![3] })];
        assert!(in_list_label(&over, wait(1), lane).is_none());
        let work = [label(0x5000, 1), e(Item::DmaFill { dst: 0x9000, bytes: 4, value: 0 })];
        assert!(in_list_label(&work, wait(1), lane).is_none());
    }

}
