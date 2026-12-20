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
    const fn index(self) -> usize {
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

/// A snapshot is cheap to clone: it holds references to immutable blocks.
#[derive(Clone)]
pub struct RegisterState {
    banks: [RegisterBank; 3],
}

impl RegisterState {
    pub fn new(context_words: usize, shader_words: usize, uconfig_words: usize) -> Self {
        Self {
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
