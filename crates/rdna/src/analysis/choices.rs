//! Complete descriptors copied into subsets of an initialized set of lanes.
//! A partial dword replacement is not a descriptor choice. Reads are admitted
//! only under masks covered by a complete eight-word assignment.
use super::*;
use std::sync::Arc;

const MAX: usize = crate::translate::IMAGE_TABLE_LEN as usize / 8;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Source {
    root: Vec<Prov>,
    offset: u32,
}

#[derive(Clone, Debug, PartialEq)]
struct Known {
    // The active lanes must lie within every one of these masks.
    coverage: Vec<u32>,
    sources: HashSet<Source>,
}

#[derive(Clone, Debug, PartialEq)]
enum Input {
    Zero,
    Words(HashSet<Source>),
}

#[derive(Clone, Debug, PartialEq)]
struct Pending {
    mask: Lanes,
    input: Input,
    bits: u8,
    previous: Option<Known>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Track {
    modeled: u128,
    watched: Arc<Vec<u16>>,
    // Instruction -> first read, descriptor VGPR base, dword.
    reads: Arc<HashMap<u32, (u32, u16, u8)>>,
    // Individual scalar words survive writes to other words of their load.
    scalar: HashMap<u16, (u8, HashSet<Source>)>,
    known: HashMap<u16, Known>,
    pending: HashMap<u16, Pending>,
}

impl Track {
    pub fn new(code: &[Inst]) -> Self {
        if code.iter().any(crate::pcflow::is_pc_op) { return Self::default(); }
        let targets: HashSet<u32> = code.iter().filter_map(Inst::branch_target).collect();
        let mut reads = HashMap::default();
        let mut watched = Vec::new();
        let mut i = 0;
        while i + 8 <= code.len() {
            let first = &code[i];
            let base = first.src(0).checked_sub(crate::OP_VGPR0);
            let plain = |x: &Inst| x.enc == Enc::Vop1 && matches!(x.ext, crate::Ext::None) && x.base_name() == Some("v_readfirstlane_b32");
            if let Some(base) = base.filter(|&b| plain(first) && b <= 248 && first.vdst() + 7 < crate::OP_VCC_LO) {
                if code[i..i + 8].iter().enumerate().all(|(k, x)| (k == 0 || !targets.contains(&x.pc)) && plain(x) && x.src(0) == crate::OP_VGPR0 + base + k as u16 && x.vdst() == first.vdst() + k as u16) {
                    for (k, x) in code[i..i + 8].iter().enumerate() {
                        reads.insert(x.pc, (first.pc, base, k as u8));
                    }
                    watched.push(base);
                    i += 8;
                    continue;
                }
            }
            i += 1;
        }
        watched.sort_unstable();
        watched.dedup();
        Self { reads: Arc::new(reads), watched: Arc::new(watched), ..Self::default() }
    }

    pub fn begin(&mut self) { self.modeled = 0; }

    pub fn modeled(&mut self, r: u16) {
        if self.active() && r < 128 { self.modeled |= 1u128 << r; }
    }

    pub fn missing(&mut self, ins: &Inst) -> Vec<u16> {
        let bits = std::mem::take(&mut self.modeled);
        if !self.active() { return Vec::new(); }
        (0..128).filter(|&r| bits & (1u128 << r) == 0 && crate::translate::may_write_sgpr_word(ins, r)).collect()
    }

    pub fn active(&self) -> bool { !self.watched.is_empty() }

    pub fn scalar_write(&mut self, ins: &Inst) {
        if !self.active() { return; }
        let mut copied = Vec::new();
        if ins.enc == Enc::Sop1 && matches!(ins.base_name(), Some("s_mov_b32" | "s_mov_b64")) {
            let n = if ins.base_name() == Some("s_mov_b64") { 2 } else { 1 };
            for k in 0..n {
                if let Some(v) = self.scalar.get(&(ins.ssrc0() + k)) { copied.push((ins.sdst() + k, v.clone())); }
            }
        }
        self.scalar.retain(|&r, _| !crate::translate::may_write_sgpr_word(ins, r));
        self.scalar.extend(copied);
    }

    pub fn load(&mut self, ins: &Inst, plan: &Plan) {
        if self.watched.is_empty() || ins.base_name() != Some("s_buffer_load_dwordx8") { return; }
        let source = plan.table_loads.get(&ins.pc).filter(|v| v.len() == 4 && v.iter().all(|p| as_expr(p).is_some() && !of_record(p)))
            .zip(plan.table_offsets.get(&ins.pc).and_then(|x| x.1).filter(|offset| offset & 3 == 0))
            .map(|(root, offset)| HashSet::from([Source { root: root.clone(), offset }]));
        if let Some(source) = source {
            for k in 0..8 { self.scalar.insert(ins.sdst() + k, (k as u8, source.clone())); }
        }
    }

    fn input(&self, st: &State, ins: &Inst, word: u16) -> Option<Input> {
        if ins.enc != Enc::Vop1 || !matches!(ins.ext, crate::Ext::None) || ins.base_name() != Some("v_mov_b32") { return None; }
        let reg = ins.src(0);
        if (crate::OP_VCC_LO..128).contains(&reg) { return None; }
        if src_operand(st, ins, reg) == Prov::Const(0) { return Some(Input::Zero); }
        let (k, sources) = self.scalar.get(&reg)?;
        (*k as u16 == word && sources.len() == 1).then(|| Input::Words(sources.clone()))
    }

    pub fn before(&mut self, st: &State, ins: &Inst, writes: &std::ops::Range<u16>, plan: &mut Plan, read: bool) -> Option<Prov> {
        if self.watched.is_empty() { return None; }
        if ins.base_name() == Some("v_readfirstlane_b32") {
            if !read { return None; }
            let &(pc, base, word) = self.reads.get(&ins.pc)?;
            if self.pending.contains_key(&base) { return None; }
            let value = self.known.get(&base)?;
            if !value.coverage.iter().all(|m| st.exec.within.contains(m)) { return None; }
            if value.sources.is_empty() { return Some(Prov::Const(0)); }
            let first = value.sources.iter().next()?;
            if value.sources.len() > MAX || value.sources.iter().any(|s| s.root != first.root) { return None; }
            let mut offsets: Vec<u32> = value.sources.iter().map(|s| s.offset).collect();
            offsets.sort_unstable();
            offsets.dedup();
            plan.table_loads.insert(pc, first.root.clone());
            plan.table_choices.insert(pc, offsets);
            return Some(Prov::Table(pc, word));
        }
        for base in self.watched.iter().copied().collect::<Vec<_>>() {
            if !writes.clone().any(|v| (base..base + 8).contains(&v)) { continue; }
            let word = ins.vdst().checked_sub(base).filter(|&k| k < 8);
            let input = word.and_then(|word| self.input(st, ins, word));
            let Some((word, input)) = word.zip(input) else {
                self.known.remove(&base);
                self.pending.remove(&base);
                continue;
            };
            let mut pending = self.pending.remove(&base).unwrap_or_else(|| Pending {
                mask: st.exec.clone(), input: input.clone(), bits: 0, previous: self.known.remove(&base),
            });
            if pending.mask != st.exec {
                pending.previous = None;
                pending.mask = st.exec.clone();
                pending.bits = 0;
            }
            if pending.input != input { pending.input = input; pending.bits = 0; }
            pending.bits |= 1 << word;
            if pending.bits != 255 { self.pending.insert(base, pending); continue; }
            let mask = if st.full { Some(Lanes::ALL) } else { st.exec.is };
            let Some(mask) = mask else { continue; };
            let sources = match pending.input { Input::Zero => HashSet::new(), Input::Words(s) => s };
            let mut value = Known { coverage: vec![mask], sources };
            if let Some(old) = pending.previous.filter(|old| old.coverage.iter().all(|m| st.exec.within.contains(m))) {
                value.coverage = old.coverage;
                value.sources.extend(old.sources);
            }
            if value.sources.len() <= MAX { self.known.insert(base, value); }
        }
        None
    }

    pub fn forget(&mut self, mask: u32) {
        let has = |m: &u32| *m & !Lanes::QUADS == mask;
        self.known.retain(|_, v| !v.coverage.iter().any(has));
        self.pending.retain(|_, p| !p.mask.within.iter().any(has) && !p.previous.as_ref().is_some_and(|v| v.coverage.iter().any(has)));
    }

    pub fn merge(&mut self, other: &Self) -> bool {
        if self.watched.is_empty() { return false; }
        let before = self.clone();
        self.scalar.retain(|r, (word, sources)| {
            let Some((other_word, other_sources)) = other.scalar.get(r) else { return false };
            // Equal sets of possible words do not prove that independently
            // selected words belong to the same complete descriptor.
            word == other_word && sources == other_sources
        });
        for base in self.watched.iter().copied().collect::<Vec<_>>() {
            if self.pending.get(&base) != other.pending.get(&base) {
                self.pending.remove(&base); self.known.remove(&base); continue;
            }
            match (self.known.get_mut(&base), other.known.get(&base)) {
                (Some(a), Some(b)) => {
                    a.sources.extend(b.sources.iter().cloned());
                    a.coverage.extend(&b.coverage); a.coverage.sort_unstable(); a.coverage.dedup();
                    if a.sources.len() > MAX { self.known.remove(&base); }
                }
                _ => { self.known.remove(&base); }
            }
        }
        *self != before
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renamed_masks_forget_descriptor_quad_coverage_too() {
        let mut track = Track::default();
        track.known.insert(17, Known { coverage: vec![9 | Lanes::QUADS], sources: HashSet::new() });
        track.forget(9);
        assert!(!track.known.contains_key(&17));
    }
}
