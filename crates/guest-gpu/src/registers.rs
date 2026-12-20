//! Immutable snapshots of the guest's register banks. Blocks are shared across
//! snapshots and replaced only when a write changes a word. Semantic state
//! groups can reference the blocks covering their register ranges.

use std::sync::Arc;

const BLOCK_WORDS: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bank {
    Context,
    Shader,
    Uconfig,
}

impl Bank {
    pub(crate) const fn index(self) -> usize {
        match self {
            Self::Context => 0,
            Self::Shader => 1,
            Self::Uconfig => 2,
        }
    }
}

/// SET_*_REG state payload decoded from the packet's observed words.
pub struct RegisterWrite {
    pub bank: Bank,
    pub first: u32,
    pub words: Vec<u32>,
}

impl RegisterWrite {
    pub fn decode(bank: Bank, payload: &[u32]) -> Option<Self> {
        let (&address, words) = payload.split_first()?;
        Some(Self { bank, first: address & 0xffff, words: words.to_vec() })
    }
}

/// Non-register state set by the guest's index, instance and base packets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ControlState {
    pub index_base: u64,
    pub index_count: u32,
    pub num_instances: u32,
    pub draw_indirect_base: u64,
    pub dispatch_indirect_base: u64,
}

impl Default for ControlState {
    fn default() -> Self {
        Self { index_base: 0, index_count: 0, num_instances: 1, draw_indirect_base: 0, dispatch_indirect_base: 0 }
    }
}

#[derive(Clone, Copy)]
pub enum ControlPacket {
    IndexBase,
    IndexCount,
    Instances,
    SetBase,
}

impl ControlState {
    /// Decode a state-only packet from its already observed payload words.
    pub fn apply(&mut self, packet: ControlPacket, header: u32, read: &dyn Fn(u64) -> u32) {
        match packet {
            ControlPacket::IndexBase => self.index_base = u64::from(read(0)) | (u64::from(read(1)) << 32),
            ControlPacket::IndexCount => self.index_count = read(0),
            ControlPacket::Instances => self.num_instances = read(0).max(1),
            ControlPacket::SetBase => {
                let base = u64::from(read(1)) | (u64::from(read(2)) << 32);
                let index = read(0) & 0xf;
                if index == 2 || (index == 1 && header & 2 != 0) {
                    self.dispatch_indirect_base = base;
                } else {
                    self.draw_indirect_base = base;
                }
            }
        }
    }
}

#[derive(Clone)]
struct Block {
    words: [u32; BLOCK_WORDS],
    hash: u64,
}

impl Block {
    fn new(words: [u32; BLOCK_WORDS]) -> Self {
        let hash = words.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, word| {
            (h ^ u64::from(*word)).wrapping_mul(0x100_0000_01b3)
        });
        Self { words, hash }
    }
}

#[derive(Clone)]
struct RegisterBank {
    len: usize,
    blocks: Vec<Arc<Block>>,
}

impl RegisterBank {
    fn new(len: usize) -> Self {
        let zero = Arc::new(Block::new([0; BLOCK_WORDS]));
        Self { len, blocks: vec![zero; len.div_ceil(BLOCK_WORDS)] }
    }

    fn write(&mut self, index: usize, value: u32) {
        if index >= self.len {
            return;
        }
        let block = &mut self.blocks[index / BLOCK_WORDS];
        let offset = index % BLOCK_WORDS;
        if block.words[offset] != value {
            let mut words = block.words;
            words[offset] = value;
            *block = Arc::new(Block::new(words));
        }
    }

    /// A restored bank may omit its known-zero tail, as the legacy CP's
    /// chunk state does. Existing block references are kept for unchanged words.
    fn replace(&mut self, words: &[u32]) {
        for (i, block) in self.blocks.iter_mut().enumerate() {
            let begin = i * BLOCK_WORDS;
            let end = (begin + BLOCK_WORDS).min(words.len()).min(self.len);
            let mut next = [0; BLOCK_WORDS];
            if begin < end {
                next[..end - begin].copy_from_slice(&words[begin..end]);
            }
            if block.words != next {
                *block = Arc::new(Block::new(next));
            }
        }
    }

    fn first_mismatch(&self, legacy: &[u32]) -> Option<(usize, u32, u32)> {
        for (i, block) in self.blocks.iter().enumerate() {
            for (j, &value) in block.words.iter().enumerate() {
                let index = i * BLOCK_WORDS + j;
                if index == self.len { return None; }
                let expected = legacy.get(index).copied().unwrap_or(0);
                if value != expected {
                    return Some((index, value, expected));
                }
            }
        }
        None
    }

    fn fingerprint(&self) -> u64 {
        self.blocks.iter().fold(self.len as u64, |h, block| {
            (h ^ block.hash).wrapping_mul(0x100_0000_01b3)
        })
    }
}

/// A store of the three register banks and the control state, as `state::GuestState` drives it.
pub trait Registers {
    /// The context bank, saved whole.
    type Saved: Clone;
    fn read(&self, bank: Bank, index: usize) -> u32;
    /// Writes past the bank's end are dropped, as the CP drops them.
    fn write(&mut self, bank: Bank, index: usize, value: u32);
    /// The bank becomes `words`, 0 past their end.
    fn replace(&mut self, bank: Bank, words: &[u32]);
    fn save_context(&self) -> Self::Saved;
    fn restore_context(&mut self, saved: Self::Saved);
    fn control(&self) -> &ControlState;
    fn control_mut(&mut self) -> &mut ControlState;
}

impl Registers for RegisterState {
    type Saved = SavedBank;
    #[inline]
    fn read(&self, bank: Bank, index: usize) -> u32 {
        Self::read(self, bank, index)
    }
    #[inline]
    fn write(&mut self, bank: Bank, index: usize, value: u32) {
        Self::write(self, bank, index, value);
    }
    fn replace(&mut self, bank: Bank, words: &[u32]) {
        Self::replace(self, bank, words);
    }
    fn save_context(&self) -> SavedBank {
        self.save(Bank::Context)
    }
    fn restore_context(&mut self, saved: SavedBank) {
        self.restore(saved);
    }
    #[inline]
    fn control(&self) -> &ControlState {
        &self.control
    }
    #[inline]
    fn control_mut(&mut self) -> &mut ControlState {
        &mut self.control
    }
}

/// One bank of a [`RegisterState`], saved whole.
#[derive(Clone)]
pub struct SavedBank(Bank, RegisterBank);

/// A snapshot is cheap to clone: it holds references to immutable blocks.
#[derive(Clone)]
pub struct RegisterState {
    banks: [RegisterBank; 3],
    pub control: ControlState,
}

impl RegisterState {
    pub fn new(context_words: usize, shader_words: usize, uconfig_words: usize) -> Self {
        Self {
            control: ControlState::default(),
            banks: [
                RegisterBank::new(context_words),
                RegisterBank::new(shader_words),
                RegisterBank::new(uconfig_words),
            ],
        }
    }

    pub fn write(&mut self, bank: Bank, index: usize, value: u32) {
        self.banks[bank.index()].write(index, value);
    }

    pub fn apply(&mut self, write: &RegisterWrite) {
        for (i, &word) in write.words.iter().enumerate() {
            self.write(write.bank, write.first as usize + i, word);
        }
    }

    pub fn replace(&mut self, bank: Bank, words: &[u32]) {
        self.banks[bank.index()].replace(words);
    }

    /// A register's value; 0 past the bank's end, as the CP reads it.
    #[inline]
    pub fn read(&self, bank: Bank, index: usize) -> u32 {
        let b = &self.banks[bank.index()];
        if index < b.len { b.blocks[index / BLOCK_WORDS].words[index % BLOCK_WORDS] } else { 0 }
    }

    /// The whole bank as it is now (shared blocks), to be put back by `restore`.
    pub fn save(&self, bank: Bank) -> SavedBank {
        SavedBank(bank, self.banks[bank.index()].clone())
    }

    pub fn restore(&mut self, saved: SavedBank) {
        self.banks[saved.0.index()] = saved.1;
    }

    pub fn first_mismatch(&self, bank: Bank, legacy: &[u32]) -> Option<(usize, u32, u32)> {
        self.banks[bank.index()].first_mismatch(legacy)
    }

    pub fn fingerprint(&self, bank: Bank) -> u64 {
        self.banks[bank.index()].fingerprint()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_state_tracks_distinct_indirect_bases() {
        let mut state = ControlState::default();
        state.apply(ControlPacket::Instances, 0, &|_| 0);
        assert_eq!(state.num_instances, 1);
        state.apply(ControlPacket::IndexBase, 0, &|i| [0x1234, 0x56][i as usize]);
        state.apply(ControlPacket::IndexCount, 0, &|_| 42);
        assert_eq!(state.index_base, 0x56_0000_1234);
        assert_eq!(state.index_count, 42);
        state.apply(ControlPacket::SetBase, 0, &|i| [1, 12, 0][i as usize]);
        state.apply(ControlPacket::SetBase, 2, &|i| [1, 34, 0][i as usize]);
        assert_eq!((state.draw_indirect_base, state.dispatch_indirect_base), (12, 34));
        state.apply(ControlPacket::SetBase, 0, &|i| [2, 56, 0][i as usize]);
        assert_eq!((state.draw_indirect_base, state.dispatch_indirect_base), (12, 56));
    }

    #[test]
    fn register_write_decodes_index_bits_and_clips_to_bank() {
        let mut state = RegisterState::new(4, 4, 4);
        let write = RegisterWrite::decode(Bank::Shader, &[0x2000_0002, 1, 2, 3]).unwrap();
        assert_eq!(write.first, 2);
        state.apply(&write);
        assert_eq!(state.first_mismatch(Bank::Shader, &[0, 0, 1, 2]), None);
        assert_eq!(state.first_mismatch(Bank::Context, &[]), None);
        assert!(RegisterWrite::decode(Bank::Context, &[]).is_none());
    }

    #[test]
    fn snapshots_share_unchanged_blocks_and_keep_old_values() {
        let mut state = RegisterState::new(65, 32, 32);
        let old = state.clone();
        state.write(Bank::Context, 32, 7);
        assert!(Arc::ptr_eq(&old.banks[0].blocks[0], &state.banks[0].blocks[0]));
        assert!(!Arc::ptr_eq(&old.banks[0].blocks[1], &state.banks[0].blocks[1]));
        assert!(Arc::ptr_eq(&old.banks[0].blocks[2], &state.banks[0].blocks[2]));
        assert_eq!(old.first_mismatch(Bank::Context, &[]), None);
        assert_eq!(state.first_mismatch(Bank::Context, &[]), Some((32, 7, 0)));
        assert_ne!(old.fingerprint(Bank::Context), state.fingerprint(Bank::Context));
        state.replace(Bank::Context, &[]);
        assert_eq!(state.fingerprint(Bank::Context), old.fingerprint(Bank::Context));
    }
}
