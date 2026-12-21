//! State restoration for the Vulkan work-list consumer. Immediate packet recording continues to
//! use the same register setters, recording strategy and Exec without this state materialization.

use super::{Cp, Flow, Space, CTX_DWORDS, SH_DWORDS, UC_DWORDS};
use gpu_backend::{CompletionSink, QueueId, WaitCond};
use guest_gpu::ir::{Control, Dispatch, Draw, Memory, Marker, Op, Sync};
use guest_gpu::pm4::DispatchIndirectAddress;
use std::sync::Arc;
use guest_gpu::{registers::Bank, worklist::{GROUP_WORDS, StateId, Work, WorkList}};

impl Cp {
    /// Materialize the guest state of a work node. Group identities are local to a list; compare
    /// them only within that list. Indirect draw registers belong to the preceding draw until the
    /// guest overwrites them, and must retain the value the executor actually observed.
    pub(super) fn restore_work_state(&mut self, list: &WorkList, state: StateId, previous: Option<StateId>) {
        let deferred = list.deferred(state);
        let mut words = [0; GROUP_WORDS];
        for (bank, count) in [(Bank::Context, CTX_DWORDS), (Bank::Shader, SH_DWORDS), (Bank::Uconfig, UC_DWORDS)] {
            let space = Space::of(bank);
            for first in (0..count).step_by(GROUP_WORDS) {
                let range = first..(first + GROUP_WORDS).min(count);
                if previous.is_some_and(|p| list.unchanged(p, state, bank, range.clone())) {
                    continue;
                }
                list.copy_register_group(state, bank, first / GROUP_WORDS, &mut words);
                let current = match space {
                    Space::Ctx => &self.regs.ctx,
                    Space::Sh => &self.regs.sh,
                    Space::Uc => &self.regs.uc,
                };
                if current[range.clone()] == words[..range.len()] {
                    continue;
                }
                for index in range {
                    if bank == Bank::Shader && deferred.iter().any(|d| d.register as usize == index) {
                        continue;
                    }
                    let value = words[index - first];
                    if self.reg(space, index as u32) != value {
                        self.repeat_ok = false;
                        self.set_reg(space, index as u32, value);
                    }
                }
            }
        }
        let c = list.control(state);
        if self.control_state() != *c { self.repeat_ok = false; }
        self.index_base = c.index_base;
        self.index_count = c.index_count;
        self.num_instances = c.num_instances;
        self.draw_indirect_base = c.draw_indirect_base;
        self.dispatch_indirect_base = c.dispatch_indirect_base;
    }
}

pub(super) struct ListCompletion {
    sink: Arc<dyn CompletionSink>,
    queue: QueueId,
    item: u64,
    _retire_guard: Option<crate::gpu::retire::Item>,
}

impl ListCompletion {
    pub(super) fn reached(self) { self.sink.reached(self.queue, self.item); }
}

/// Own the list's as-yet unconsumed completion registrations. Once a node takes one, the
/// callback owns its cancellation guard until the actual completion arrives.
struct ListItems<'a> {
    queue: QueueId,
    remaining: &'a [(u32, u64)],
}

impl ListItems<'_> {
    fn take(&mut self, index: usize, sink: &Arc<dyn CompletionSink>) -> Option<ListCompletion> {
        let (&(at, item), rest) = self.remaining.split_first()?;
        if at as usize != index { return None; }
        self.remaining = rest;
        Some(ListCompletion { sink: Arc::clone(sink), queue: self.queue, item, _retire_guard: crate::gpu::retire::adopt(self.queue, item) })
    }
}

impl Drop for ListItems<'_> {
    fn drop(&mut self) {
        for &(_, item) in self.remaining {
            drop(crate::gpu::retire::adopt(self.queue, item));
        }
    }
}

pub(super) enum Completion {
    Immediate(crate::gpu::retire::Item),
    List(ListCompletion),
}

impl Completion {
    pub(super) fn reached(self) {
        match self {
            Self::Immediate(item) => item.reached(),
            Self::List(item) => item.reached(),
        }
    }
}

/// Words the old recorder still needs. The guest IR already holds draw and dispatch arguments,
/// and owns the payload of memory writes and markers. Never reread the command buffer.
fn packet_word(list: &WorkList, work: &Work, index: u64) -> u32 {
    let body = match work.node.op {
        Op::Memory(Memory::Write { data, .. }) => Some(data),
        Op::Sync(Sync::Acquire { words }) => Some(words),
        Op::Marker(Marker::Push { text } | Marker::Set { text }) => Some(text),
        _ => None,
    };
    if let Some(b) = body {
        if let Some(i) = index.checked_sub(u64::from(b.first)).filter(|i| *i < u64::from(b.count)) {
            return list.body(work)[i as usize];
        }
    }
    match work.node.op {
        Op::Draw(Draw::Indirect { offset, .. } | Draw::IndirectMulti { offset, .. }) if index == 0 => offset,
        Op::Dispatch(Dispatch::Direct { groups, initiator }) => [groups[0], groups[1], groups[2], initiator][index as usize],
        Op::Dispatch(Dispatch::Indirect { arguments: DispatchIndirectAddress::Offset(offset), initiator }) => [offset, initiator][index as usize],
        Op::Dispatch(Dispatch::Indirect { arguments: DispatchIndirectAddress::Absolute(address), initiator }) => [address as u32, (address >> 32) as u32, initiator][index as usize],
        _ => panic!("work-list node {:?} has no packet word {index}", work.node.op),
    }
}

impl Cp {
    pub(in crate::gpu) fn new_work_queue(queue: QueueId) -> Self {
        let name = if queue.0 == 0 { "gpu-gfx".into() } else { format!("gpu-acb{:#x}", queue.0) };
        let mut cp = Self::new(&name, queue.0 != 0);
        cp.ir_check = None;
        cp.list_mode = true;
        cp
    }

    /// Match the immediate executor's title-submission boundary, not every work list. CPU writes
    /// between submissions invalidate old copy scopes and advance the residency view.
    pub(in crate::gpu) fn begin_work_submission(&mut self, index: u64, submitted_at: std::time::Instant) {
        self.sub_index = index;
        self.submitted_at = Some(submitted_at);
        self.new_submission();
    }

    /// Execute the immutable list once, on this queue's recorder. Memory-dependent control
    /// barriers are handled by the front end before they can enter a list.
    pub(in crate::gpu) fn execute_work_list(&mut self, queue: QueueId, list: WorkList, sink: &Arc<dyn CompletionSink>) -> u64 {
        let mut previous = None;
        let mut items = ListItems { queue, remaining: list.items() };
        for (index, work) in list.work().iter().enumerate() {
            assert!(!matches!(work.node.op, Op::State(_) | Op::Control(Control::Buffer { .. } | Control::Branch { .. } | Control::Conditional { .. } | Control::Rewind { .. })), "front-end barrier in submitted work list: {:?}", work.node.op);
            self.cur_packet = work.node.source.address;
            self.cur_opcode = work.node.opcode();
            self.restore_work_state(&list, work.state, previous);
            previous = Some(work.state);
            self.list_completion = items.take(index, sink);
            let flow = match work.node.op {
                Op::Wait(wait) if wait.at.compares_memory() => {
                    // The front end has already tested this wait, including any promised value.
                    self.repeat_ok = false;
                    if super::guest_readable(wait.at.address, if wait.at.wide { 8 } else { 4 }) {
                        self.end_copy_scope_after_wait(wait.at.address, wait.at.wide);
                    }
                    Flow::Next
                }
                _ => self.packet_counted(&work.node, &|i| packet_word(&list, work, i)),
            };
            if matches!(flow, Flow::Stop) && crate::gpu::shutting_down() {
                self.list_completion.take();
                self.submit_gpu("work list shutdown");
                return self.exec.as_ref().map_or(0, |e| e.last_submitted());
            }
            assert!(matches!(flow, Flow::Next), "control flow in Vulkan work list");
            assert!(self.list_completion.is_none(), "work-list completion item was not consumed");
        }
        assert!(items.remaining.is_empty(), "completion item outside work list");
        self.submit_gpu("work list");
        self.exec.as_ref().map_or(0, |e| e.last_submitted())
    }

    /// Close open work before the recorder waits for foreign invalidation.
    pub(in crate::gpu) fn flush_work_queue(&mut self) {
        self.submit_gpu("native raw invalidation");
    }

    /// Writes the stale parts of guest [a, a+bytes) back from their homes and waits for that.
    pub(in crate::gpu) fn write_back(&mut self, a: u64, bytes: u64) {
        // A different queue may have made the home stale before this queue records its first
        // dispatch. The guest-memory read still needs the copy back.
        if self.exec.is_none() {
            let e = crate::gpu::backend::VulkanQueue::new(&self.name)
                .unwrap_or_else(|e| panic!("Vulkan work-list readback for {} failed: {e}", self.name));
            self.exec = Some(Box::new(e));
        }
        self.exec.as_mut().unwrap().flush_if_writes(&[(a, bytes)]);
    }

    /// Test a front-end memory barrier without speculative recording. A satisfied submitted
    /// promise orders this queue's subsequent GPU work through the existing Exec dependency.
    pub(in crate::gpu) fn work_wait_satisfied(&mut self, wait: &WaitCond) -> bool {
        let at = wait.at;
        let test = wait.test;
        if !at.compares_memory() {
            return test.satisfied(self.reg_by_addr(at.address as u32) as u64);
        }
        let a = at.address;
        self.last_wait_gpu = false;
        self.last_wait_kind = b'I';
        self.last_wait_func = test.function;
        let n = if at.wide { 8 } else { 4 };
        if !super::valid(a, n) { return false; }
        // make_current has put any home contents back first. If it became stale again,
        // the caller will run make_current on the next poll instead of reading old bytes.
        if crate::gpu::homes::any_stale(&[(a, n)]) { return false; }
        let mut observed = None;
        if super::guest_readable(a, n) {
            let value = if at.wide { unsafe { super::rd64(a) } } else { (unsafe { super::rd32(a) }) as u64 };
            observed = Some(value);
            if test.satisfied(value) {
                if let Some(e) = self.exec.as_mut() { e.xq_label(a, at.wide, value); }
                return true;
            }
        }
        if let Some((seq, by_cpu, epoch)) = super::promised(a, at.wide, test.function, test.mask, test.reference) {
            if let Some(e) = self.exec.as_mut() {
                e.depend_on(seq, by_cpu);
                self.last_wait_gpu = true;
                self.last_wait_kind = b'P';
                self.last_wait_epoch = epoch;
                return true;
            }
        }
        if let Some(value) = observed.filter(|_| self.submitted_at.is_some_and(|since| super::missed_write(a, at.wide, test.function, test.mask, test.reference, since))) {
            super::MISSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.last_wait_kind = b'M';
            if let Some(e) = self.exec.as_mut() { e.xq_label(a, at.wide, value); }
            return true;
        }
        if let Some(value) = observed.filter(|_| super::counter_passed(a, at.wide, test.function, test.mask, test.reference, false)) {
            super::COUNTER_PASSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.last_wait_kind = b'K';
            if let Some(e) = self.exec.as_mut() { e.xq_label(a, at.wide, value); }
            return true;
        }
        crate::gpu::exec::request_label_submit(a);
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use guest_gpu::{ir::{Node, Source}, worklist::Builder};

    fn draw() -> Node {
        Node { source: Source { address: 0x1000, words: 1 }, header: 0, op: Op::Draw(Draw::Auto { count: 3 }) }
    }

    #[test]
    fn restore_preserves_live_deferred_shader_registers() {
        let mut builder = Builder::new(CTX_DWORDS, SH_DWORDS, UC_DWORDS, super::super::context_defaults());
        builder.write(Bank::Shader, 8, 11);
        let by = builder.push(draw(), &|_| 0).unwrap().unwrap();
        builder.defer(by, &[8]);
        builder.write(Bank::Shader, 9, 22);
        builder.push(draw(), &|_| 0).unwrap();
        let (list, _) = builder.take(None);
        let mut cp = Cp::new_work_queue(QueueId(0x900));
        let first = list.work()[0].state;
        let second = list.work()[1].state;
        cp.restore_work_state(&list, first, None);
        assert_eq!(cp.reg(Space::Sh, 8), 11);
        cp.set_reg(Space::Sh, 8, 99); // Value supplied by the indirect draw at execution time.
        cp.restore_work_state(&list, second, Some(first));
        assert_eq!(cp.reg(Space::Sh, 8), 99);
        assert_eq!(cp.reg(Space::Sh, 9), 22);
    }
}
