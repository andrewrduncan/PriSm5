//! Fixed-size control from the base revision, for CPU races only.
const PLAN_SLOTS: usize = 1024;
fn slot(key: u64) -> usize {
    ((key ^ (key >> 21) ^ (key >> 43)) as usize) & (PLAN_SLOTS - 1)
}

/// Compiled plans by key in `PLAN_SLOTS` entries: a key's set is the `ways` entries from its slot
/// rounded down (1: direct-mapped); a full set gives up its least recently used entry.
pub(super) struct Table<T> {
    pub(super) v: Vec<Option<(u64, T)>>,
    used: Vec<u32>,
    clock: u32,
}

impl<T: Clone> Table<T> {
    pub(super) const fn new() -> Self {
        Table {
            v: Vec::new(),
            used: Vec::new(),
            clock: 0,
        }
    }

    fn set(key: u64, ways: usize) -> std::ops::Range<usize> {
        let b = slot(key) & !(ways - 1);
        b..b + ways
    }

    /// The entry at `key` that `ok` accepts.
    pub(super) fn get(&mut self, key: u64, ways: usize, ok: impl Fn(&T) -> bool) -> Option<T> {
        for i in Self::set(key, ways) {
            if let Some(Some((k, t))) = self.v.get(i) {
                if *k == key && ok(t) {
                    let t = t.clone();
                    if ways > 1 {
                        self.clock = self.clock.wrapping_add(1);
                        self.used[i] = self.clock;
                    }
                    return Some(t);
                }
            }
        }
        None
    }

    /// `t` at `key` (in place of one at the same key, else in a free entry of its set, else in
    /// place of the set's least recently used); the other key it displaced.
    pub(super) fn put(&mut self, key: u64, ways: usize, t: T) -> Option<u64> {
        if self.v.is_empty() {
            self.v.resize_with(PLAN_SLOTS, || None);
            self.used.resize(PLAN_SLOTS, 0);
        }
        let set = Self::set(key, ways);
        let i = set
            .clone()
            .find(|&i| matches!(&self.v[i], Some((k, _)) if *k == key))
            .or_else(|| set.clone().find(|&i| self.v[i].is_none()))
            .unwrap_or_else(|| {
                set.max_by_key(|&i| self.clock.wrapping_sub(self.used[i]))
                    .unwrap()
            });
        self.clock = self.clock.wrapping_add(1);
        self.used[i] = self.clock;
        self.v[i]
            .replace((key, t))
            .map(|(k, _)| k)
            .filter(|&k| k != key)
    }
}
