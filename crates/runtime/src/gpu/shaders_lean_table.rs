//! Set-associative plan memo. Payloads stay on their owning recording thread.

pub(super) const INITIAL_SLOTS: usize = 1024;
const MAX_SLOTS: usize = 65536;

#[inline]
pub(super) fn slot<const MIX: bool>(key: u64, slots: usize) -> usize {
    let h = if MIX {
        (key ^ key.rotate_left(21) ^ key.rotate_left(43)).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32
    } else {
        key ^ (key >> 21) ^ (key >> 43)
    };
    h as usize & (slots - 1)
}

/// Four ways by default at the caller. A repeated eviction can double the table;
/// splitting each old set preserves its entries and their last-use ages.
pub(super) struct Table<T, const MIX: bool = false> {
    pub(super) v: Vec<Option<(u64, T)>>,
    used: Vec<u32>,
    clock: u32,
    initial: usize,
    ways: usize,
    mask: usize,
}

impl<T: Clone, const MIX: bool> Table<T, MIX> {
    pub(super) const fn new() -> Self {
        Self::with_slots(INITIAL_SLOTS)
    }

    pub(super) const fn with_slots(initial: usize) -> Self {
        Self {
            v: Vec::new(),
            used: Vec::new(),
            clock: 0,
            initial,
            ways: 0,
            mask: initial - 1,
        }
    }

    fn set(&self, key: u64, ways: usize) -> std::ops::Range<usize> {
        let b = slot::<MIX>(key, self.mask + 1) & !(ways - 1);
        b..b + ways
    }

    pub(super) fn get(&mut self, key: u64, ways: usize, ok: impl Fn(&T) -> bool) -> Option<T> {
        for i in self.set(key, ways) {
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

    /// Rehash without cloning or dropping a payload. With a power-of-two doubling,
    /// each new set contains a subset of one old set, so it cannot overflow.
    fn grow(&mut self, ways: usize) {
        let n = self.v.len() * 2;
        self.mask = n - 1;
        let old = std::mem::replace(&mut self.v, (0..n).map(|_| None).collect());
        let ages = std::mem::replace(&mut self.used, vec![0; n]);
        for (entry, age) in old.into_iter().zip(ages) {
            if let Some((key, t)) = entry {
                let i = self
                    .set(key, ways)
                    .find(|&i| self.v[i].is_none())
                    .expect("split set fits");
                self.v[i] = Some((key, t));
                self.used[i] = age;
            }
        }
    }

    /// Replace the same key, else use a free way, else evict the oldest way.
    /// `repeat` says this thread has previously lost the requested key. Grow
    /// only when that repeated miss would evict another key, up to MAX_SLOTS.
    pub(super) fn put(&mut self, key: u64, ways: usize, t: T, repeat: bool) -> Option<u64> {
        if !self.v.is_empty() && self.ways != ways {
            // A diagnostic associativity change invalidates the old geometry.
            // This is not a capacity eviction; a miss rebuilds the derived payload.
            self.v.iter_mut().for_each(|e| *e = None);
            self.used.fill(0);
        }
        self.ways = ways;
        if self.v.is_empty() {
            self.v.resize_with(self.initial, || None);
            self.used.resize(self.initial, 0);
        }
        let i = loop {
            let set = self.set(key, ways);
            if let Some(i) = set
                .clone()
                .find(|&i| matches!(&self.v[i], Some((k, _)) if *k == key))
                .or_else(|| set.clone().find(|&i| self.v[i].is_none()))
            {
                break i;
            }
            if repeat && self.v.len() < MAX_SLOTS {
                self.grow(ways);
            } else {
                break set
                    .max_by_key(|&i| self.clock.wrapping_sub(self.used[i]))
                    .unwrap();
            }
        };
        self.clock = self.clock.wrapping_add(1);
        self.used[i] = self.clock;
        self.v[i]
            .replace((key, t))
            .map(|(k, _)| k)
            .filter(|&k| k != key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::RefCell, rc::Rc};

    #[test]
    fn growth_preserves_payload_identity_contents_and_age() {
        let mut t: Table<Rc<RefCell<Vec<u64>>>> = Table::new();
        // All five share their original set, but split when the mask grows.
        let keys: Vec<_> = (0..5).map(|n| 1 + n * INITIAL_SLOTS as u64).collect();
        let payloads: Vec<_> = keys
            .iter()
            .map(|&k| Rc::new(RefCell::new(vec![k, !k])))
            .collect();
        for i in 0..4 {
            assert_eq!(t.put(keys[i], 4, payloads[i].clone(), false), None);
        }
        t.clock = u32::MAX - 1;
        assert!(t.get(keys[0], 4, |_| true).is_some());
        assert!(t.get(keys[1], 4, |_| true).is_some());
        let before: Vec<_> =
            t.v.iter()
                .enumerate()
                .filter_map(|(i, e)| e.as_ref().map(|(k, _)| (*k, t.used[i])))
                .collect();
        assert_eq!(t.put(keys[4], 4, payloads[4].clone(), true), None);
        assert!(t.v.len() > INITIAL_SLOTS);
        for (k, age) in before {
            let i = t
                .set(k, 4)
                .find(|&i| t.v[i].as_ref().is_some_and(|(key, _)| *key == k))
                .unwrap();
            assert_eq!(
                t.used[i], age,
                "growth preserves LRU ages through clock wrap"
            );
        }
        for i in 0..5 {
            let got = t.get(keys[i], 4, |_| true).unwrap();
            assert!(
                Rc::ptr_eq(&got, &payloads[i]),
                "translations remain owned by the very same plan"
            );
            assert_eq!(*got.borrow(), vec![keys[i], !keys[i]]);
        }
        let size = t.v.len();
        assert_eq!(
            t.put(keys[0], 4, Rc::new(RefCell::new(vec![99])), true),
            None
        );
        assert_eq!(
            t.v.len(),
            size,
            "mode replacement of the same key does not grow"
        );
        assert!(t.get(keys[0], 4, |p| p.borrow()[0] == 99).is_some());
        assert!(t.get(keys[0], 4, |p| p.borrow()[0] == 0).is_none());
    }

    #[test]
    fn repeated_miss_grows_but_first_eviction_and_small_sets_do_not() {
        let mut t: Table<u64> = Table::new();
        for k in 0..300 {
            assert_eq!(t.put(k, 4, k, false), None);
        }
        assert_eq!(t.v.len(), INITIAL_SLOTS);
        let mut t: Table<u64> = Table::new();
        let keys: Vec<_> = (0..5).map(|n| 1 + n * INITIAL_SLOTS as u64).collect();
        for &k in &keys[..4] {
            t.put(k, 4, k, false);
        }
        assert_eq!(t.put(keys[4], 4, keys[4], false), Some(keys[0]));
        assert_eq!(t.v.len(), INITIAL_SLOTS);
        assert_eq!(t.put(keys[0], 4, keys[0], true), None);
        for &k in &keys {
            assert_eq!(t.get(k, 4, |_| true), Some(k));
        }
    }

    #[test]
    fn growth_is_bounded_and_associativity_changes_are_safe() {
        let mut t: Table<u64> = Table::with_slots(MAX_SLOTS);
        // Five small keys in the same four-way set even at the cap.
        let keys: Vec<_> = (0..)
            .filter(|&k| slot::<false>(k, MAX_SLOTS) & !3 == 0)
            .take(5)
            .collect();
        for &k in &keys[..4] {
            t.put(k, 4, k, false);
        }
        assert_eq!(t.put(keys[4], 4, keys[4], true), Some(keys[0]));
        assert_eq!(t.v.len(), MAX_SLOTS);
        t.put(7, 1, 7, true);
        assert_eq!(t.get(7, 1, |_| true), Some(7));
        t.put(8, 8, 8, true);
        assert_eq!(t.get(8, 8, |_| true), Some(8));
    }
}

/// A plan's translation entries, initially small. Relearning an entry previously
/// evicted by this ring grows it without moving entries out of the memo.
pub(super) struct Ring<T> {
    v: Vec<T>,
    limit: usize,
    max: usize,
    next: usize,
}

impl<T> Ring<T> {
    pub(super) fn new(initial: usize, max: usize) -> Self {
        Self {
            v: Vec::new(),
            limit: initial,
            max,
            next: 0,
        }
    }

    pub(super) fn put(&mut self, value: T, repeated: bool) -> Option<T> {
        if self.v.len() == self.limit && repeated {
            self.limit = (self.limit * 2).min(self.max);
        }
        if self.v.len() < self.limit {
            self.v.push(value);
            None
        } else {
            let i = self.next % self.limit;
            self.next = i + 1;
            Some(std::mem::replace(&mut self.v[i], value))
        }
    }
}

impl<T> std::ops::Deref for Ring<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.v
    }
}

#[cfg(test)]
mod ring_tests {
    use super::Ring;
    use std::rc::Rc;

    #[test]
    fn recurring_translation_grows_without_losing_other_entries() {
        let mut r = Ring::new(16, 256);
        let values: Vec<_> = (0..300).map(Rc::new).collect();
        for v in &values[..16] {
            assert_eq!(r.put(v.clone(), false), None);
        }
        assert_eq!(r.limit, 16);
        assert_eq!(r.put(values[16].clone(), false).as_deref(), Some(&0));
        assert_eq!(r.limit, 16, "first displacement retains the small ring");
        assert_eq!(r.put(values[0].clone(), true), None);
        assert_eq!(r.limit, 32);
        for v in &values[..17] {
            assert!(r.iter().any(|x| Rc::ptr_eq(x, v)));
        }
        for v in &values[17..256] {
            assert_eq!(r.put(v.clone(), true), None);
        }
        assert_eq!(r.limit, 256);
        assert_eq!(r.len(), 256);
        assert_eq!(r.put(values[256].clone(), true).as_deref(), Some(&1));
        assert_eq!(r.len(), 256, "growth is bounded");
        assert_eq!(r.limit, 256);
        assert!(r.iter().any(|x| Rc::ptr_eq(x, &values[0])));
        assert!(r.iter().any(|x| Rc::ptr_eq(x, &values[256])));
    }
}
