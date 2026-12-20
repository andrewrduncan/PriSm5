//! The guest state a queue's packets build up, advanced from IR nodes alone.

use crate::ir::{ContextStack, Draw, State};
use crate::opcodes::REG_VGT_INDEX_TYPE;
use crate::registers::{Bank, RegisterState, Registers};

#[derive(Clone)]
pub struct GuestState<R: Registers = RegisterState> {
    pub registers: R,
    contexts: Vec<R::Saved>,
    /// The context bank's clear state, where it is not 0.
    defaults: &'static [(u32, u32)],
}

fn clear_context<R: Registers>(registers: &mut R, defaults: &[(u32, u32)]) {
    registers.replace(Bank::Context, &[]);
    for &(i, v) in defaults {
        registers.write(Bank::Context, i as usize, v);
    }
}

/// Applies a state node to a register file and its saved contexts; `read` gives its packet's
/// payload words, `defaults` the context bank's clear state where it is not 0. A `Load`'s pairs
/// are in memory: whoever reads them applies them. False: a pop without a push, or an operation
/// the node does not define; the state is unchanged.
pub fn apply<R: Registers>(registers: &mut R, contexts: &mut Vec<R::Saved>, defaults: &[(u32, u32)], state: &State, read: &(impl Fn(u64) -> u32 + ?Sized)) -> bool {
    match *state {
        State::Set { bank, first, values } => {
            for i in 0..values.count {
                registers.write(bank, (first + i) as usize, read(values.word(i)));
            }
        }
        State::Load { .. } | State::ContextControl => {}
        State::IndexType(v) => registers.write(Bank::Uconfig, REG_VGT_INDEX_TYPE as usize, v),
        State::IndexBase(a) => registers.control_mut().index_base = a,
        State::IndexCount(n) => registers.control_mut().index_count = n,
        State::Instances(n) => registers.control_mut().num_instances = n,
        State::DrawIndirectBase(a) => registers.control_mut().draw_indirect_base = a,
        State::DispatchIndirectBase(a) => registers.control_mut().dispatch_indirect_base = a,
        State::ClearContext | State::Context(ContextStack::Clear) => clear_context(registers, defaults),
        State::Context(ContextStack::Push) => contexts.push(registers.save_context()),
        State::Context(ContextStack::PushClear) => {
            contexts.push(registers.save_context());
            clear_context(registers, defaults);
        }
        State::Context(ContextStack::Pop) => match contexts.pop() {
            Some(c) => registers.restore_context(c),
            None => return false,
        },
        State::Context(ContextStack::Unknown(_)) => return false,
        State::ResetShader => registers.replace(Bank::Shader, &[]),
    }
    true
}

/// A draw's arguments in guest units: what a direct draw's packet and the state before it say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectArguments {
    pub count: u32,
    pub instances: u32,
    /// Address of the first index and its size in bytes.
    pub index: Option<(u64, u32)>,
}

impl GuestState {
    pub fn new(context: usize, shader: usize, uconfig: usize, defaults: &'static [(u32, u32)]) -> Self {
        Self::over(RegisterState::new(context, shader, uconfig), defaults)
    }
}

impl<R: Registers> GuestState<R> {
    /// The clear state over `registers`, all 0.
    pub fn over(registers: R, defaults: &'static [(u32, u32)]) -> Self {
        let mut s = Self { registers, contexts: Vec::new(), defaults };
        clear_context(&mut s.registers, defaults);
        s
    }

    /// `apply` on this state and its saved contexts.
    pub fn apply(&mut self, state: &State, read: &impl Fn(u64) -> u32) -> bool {
        apply(&mut self.registers, &mut self.contexts, self.defaults, state, read)
    }

    /// One pair of a `State::Load`, as read from memory: {offset, value}.
    #[inline]
    pub fn load(&mut self, bank: Bank, pair: (u32, u32)) {
        self.registers.write(bank, (pair.0 & 0xffff) as usize, pair.1);
    }

    /// The saved contexts replaced by whole banks (a walk that goes back to an earlier point).
    pub fn set_contexts(&mut self, banks: &[Vec<u32>]) {
        self.contexts.clear();
        let now = self.registers.save_context();
        for b in banks {
            self.registers.replace(Bank::Context, b);
            self.contexts.push(self.registers.save_context());
        }
        self.registers.restore_context(now);
    }

    /// Bytes of one index. 8-bit indices have none here: no backend draws them.
    pub fn index_size(&self) -> Option<u32> {
        match self.registers.read(Bank::Uconfig, REG_VGT_INDEX_TYPE as usize) & 3 {
            0 => Some(2),
            1 => Some(4),
            _ => None,
        }
    }

    /// A direct draw's arguments against the state before it; None for the other kinds and for
    /// indices of a size no backend draws.
    pub fn direct(&self, draw: &Draw) -> Option<DirectArguments> {
        let c = self.registers.control();
        let (count, index) = match *draw {
            Draw::Auto { count } => (count, None),
            Draw::Indexed { count, address } => (count, Some((address, self.index_size()?))),
            Draw::IndexOffset { count, first } => {
                let size = self.index_size()?;
                (count, Some((c.index_base + u64::from(first) * u64::from(size), size)))
            }
            _ => return None,
        };
        Some(DirectArguments { count, instances: c.num_instances, index })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Body;

    static DEFAULTS: [(u32, u32); 1] = [(2, 0xcc)];

    fn none(_: u64) -> u32 {
        panic!("no payload word is needed")
    }

    #[test]
    fn contexts_push_clear_and_pop() {
        let mut s = GuestState::new(8, 8, 0x400, &DEFAULTS);
        let reg = |s: &GuestState, i| s.registers.read(Bank::Context, i);
        assert_eq!(reg(&s, 2), 0xcc, "a new queue starts in the clear state");
        assert!(s.apply(&State::Set { bank: Bank::Context, first: 1, values: Body { first: 1, count: 2 } }, &|i| 10 + i as u32));
        assert_eq!((reg(&s, 1), reg(&s, 2)), (11, 12));
        assert!(s.apply(&State::Context(ContextStack::PushClear), &none));
        assert_eq!((reg(&s, 1), reg(&s, 2)), (0, 0xcc));
        assert!(s.apply(&State::Context(ContextStack::Pop), &none));
        assert_eq!((reg(&s, 1), reg(&s, 2)), (11, 12));
        assert!(!s.apply(&State::Context(ContextStack::Pop), &none), "nothing left to pop");
        assert_eq!(reg(&s, 1), 11);
        s.set_contexts(&[vec![0, 7]]);
        assert_eq!(reg(&s, 1), 11);
        assert!(s.apply(&State::Context(ContextStack::Pop), &none));
        assert_eq!((reg(&s, 1), reg(&s, 2)), (7, 0));
    }

    #[test]
    fn direct_draws_resolve_against_the_state_before_them() {
        let mut s = GuestState::new(8, 8, 0x400, &DEFAULTS);
        for x in [State::IndexBase(0x1000), State::Instances(3), State::IndexType(1)] {
            assert!(s.apply(&x, &none));
        }
        let want = |count, index| Some(DirectArguments { count, instances: 3, index });
        assert_eq!(s.direct(&Draw::Auto { count: 4 }), want(4, None));
        assert_eq!(s.direct(&Draw::Indexed { count: 5, address: 0x40 }), want(5, Some((0x40, 4))));
        assert_eq!(s.direct(&Draw::IndexOffset { count: 6, first: 2 }), want(6, Some((0x1008, 4))));
        assert!(s.apply(&State::IndexType(2), &none));
        assert_eq!(s.direct(&Draw::Indexed { count: 5, address: 0x40 }), None);
        assert_eq!(s.direct(&Draw::Auto { count: 4 }), want(4, None));
    }

    #[test]
    fn loaded_pairs_use_the_low_half_of_their_offset() {
        let mut s = GuestState::new(8, 8, 8, &DEFAULTS);
        s.load(Bank::Shader, (0x4000_0003, 9));
        s.load(Bank::Shader, (0x20, 9));
        assert_eq!((s.registers.read(Bank::Shader, 3), s.registers.read(Bank::Shader, 0x20)), (9, 0));
        assert!(s.apply(&State::ResetShader, &none));
        assert_eq!(s.registers.read(Bank::Shader, 3), 0);
    }
}
