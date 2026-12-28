//! Descriptor census for an explicitly armed resident probe. The caller supplies records
//! only after all recording and GPU work is quiet. A missing context is unknown, never clean.
use super::*;

pub(super) struct Snapshot {
    pub directory: u32,
    pub published: HashSet<Key>,
    pub mapped: Vec<(u64, u64)>,
}
impl Snapshot {
    pub fn capture(directory: u32, published: HashSet<Key>) -> Self {
        let mut mapped = Vec::<(u64, u64)>::new();
        let mem = crate::mem::MEM.lock();
        for v in mem.vmas.values().filter(|v| v.kind != crate::mem::VmaKind::Reserved) {
            if let Some(last) = mapped.last_mut() {
                if v.start <= last.1 { last.1 = last.1.max(v.end()); continue; }
            }
            mapped.push((v.start, v.end()));
        }
        Self { directory, published, mapped }
    }
    fn mapped(&self, base: u64, size: u64) -> bool {
        let n = self.mapped.partition_point(|r| r.0 <= base);
        n > 0 && base.checked_add(size).is_some_and(|end| end <= self.mapped[n - 1].1)
    }
    pub fn bytes(&self) -> usize { self.published.capacity() * 64 + self.mapped.capacity() * 16 }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Kind { Null, Dimension, Multisample, Unmapped, RealNotPublished, RealDirectory, RealClass, UnknownContext, UnknownRecord }
impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Null => "null-or-malformed", Self::Dimension => "dimension", Self::Multisample => "multisample",
            Self::Unmapped => "unmapped-at-publication", Self::RealNotPublished => "REAL-not-published", Self::RealDirectory => "REAL-directory",
            Self::RealClass => "REAL-number-class", Self::UnknownContext => "UNKNOWN-publication", Self::UnknownRecord => "UNKNOWN-record",
        }
    }
}

pub(super) fn classify(words: [u32; 8], class: u32, generation: u32, directory: u32, marker: u32, history: &std::collections::BTreeMap<u32, Snapshot>) -> Kind {
    if marker != 0x5253_4944 || class >= CLASSES { return Kind::UnknownRecord; }
    let t = super::super::super::desc::Tsharp::decode(&words);
    if words[3] >> 28 < 8 || !t.has_address() || super::super::super::images::vk_format(t.format).is_none() { return Kind::Null; }
    if matches!(t.ty, 14 | 15) { return Kind::Multisample; }
    let Some(key) = native_key(words) else { return Kind::Null };
    if key.1 / 3 != class / 3 { return Kind::Dimension; }
    if key.1 % 3 != class % 3 { return Kind::RealClass; }
    let Some(context) = history.get(&generation).filter(|h| h.directory == directory) else { return Kind::UnknownContext };
    if context.published.contains(&key) { return Kind::RealDirectory; }
    let Some((t, size)) = valid(&words) else { return Kind::Null };
    if !context.mapped(t.base, size) { return Kind::Unmapped; }
    Kind::RealNotPublished
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn missing_records_are_classified_without_hiding_real_or_unknown_losses() {
        let texture = |a: u64| [(a >> 8) as u32, ((a >> 40) as u32) | 56 << 20, 0, 9 << 28 | 0xfac, 0, 0, 0, 0];
        let t = texture(0x10000);
        let key = native_key(t).unwrap();
        let mut history = std::collections::BTreeMap::new();
        history.insert(7, Snapshot { directory: 131072, published: [key].into_iter().collect(), mapped: vec![(0x10000, 0x20000)] });
        let kind = |w, c, g, d, m| classify(w, c, g, d, m, &history);
        let at = |w| kind(w, key.1, 7, 131072, 0x5253_4944);
        assert_eq!(at([0; 8]), Kind::Null);
        let mut d3 = t; d3[3] = (d3[3] & 0x0fff_ffff) | 10 << 28;
        assert_eq!(at(d3), Kind::Dimension);
        let mut ms = t; ms[3] = (ms[3] & 0x0fff_ffff) | 14 << 28;
        assert_eq!(at(ms), Kind::Multisample);
        assert_eq!(at(texture(0x30000)), Kind::Unmapped);
        assert_eq!(at(t), Kind::RealDirectory, "a reported miss for a published exact descriptor is a real fault");
        let mut another_view = t; another_view[3] ^= 1;
        assert_eq!(at(another_view), Kind::RealNotPublished);
        assert_eq!(kind(t, 1, 7, 131072, 0x5253_4944), Kind::RealClass);
        assert_eq!(kind(t, 0, 8, 131072, 0x5253_4944), Kind::UnknownContext);
        assert_eq!(kind(t, 0, 7, 196608, 0x5253_4944), Kind::UnknownContext);
        assert_eq!(kind(t, 0, 7, 131072, 0), Kind::UnknownRecord);
    }
}
