//! What a module's code holds, for planning its translation: its functions decoded one by one,
//! and counts of everything a translation must handle beyond plain arithmetic.

use crate::image::Image;
use iced_x86::{Code, CpuidFeature, Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic, OpKind, Register};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write;

#[derive(Default)]
pub struct Inventory {
    pub code_bytes: u64,
    pub functions: usize,
    pub function_bytes: u64,
    /// Bytes of the code segment no function covers, and how many of them are padding.
    pub gap_bytes: u64,
    pub gap_padding: u64,
    pub instructions: u64,
    pub invalid: u64,
    pub flow: BTreeMap<String, u64>,
    pub calls_direct: u64,
    /// Direct calls whose target starts no known function.
    pub calls_to_unknown: u64,
    pub calls_to_unknown_targets: usize,
    pub calls_indirect_reg: u64,
    pub calls_indirect_rip: u64,
    pub calls_indirect_mem: u64,
    pub jumps_indirect_reg: u64,
    pub jumps_indirect_rip: u64,
    pub jumps_indirect_mem: u64,
    /// Indirect jumps of a jump table's shape (`[base + index*scale]`, or through a register
    /// loaded from one a few instructions before).
    pub jumps_table_like: u64,
    /// Direct jumps leaving their function (tail calls), and those whose target starts none.
    pub tail_jumps: u64,
    pub tail_jumps_to_unknown: u64,
    pub returns: u64,
    pub lock_prefixed: u64,
    pub xchg_mem: u64,
    pub fences: u64,
    pub fs_uses: u64,
    pub gs_uses: u64,
    pub syscalls: u64,
    pub ymm_instructions: u64,
    pub x87_instructions: u64,
    /// The functions (starts) holding x87 instructions, with their counts.
    pub x87_functions: std::collections::BTreeMap<u64, u64>,
    pub features: BTreeMap<String, u64>,
    pub mnemonics: HashMap<Mnemonic, u64>,
    /// Functions by size bucket (instructions): `<= 16, 64, 256, 1024, 4096, more`.
    pub size_buckets: [usize; 6],
    pub largest_function: (u64, u64),
}

/// Decodes every function of `img` and counts what its translation has to cover.
pub fn take(img: &Image) -> Result<Inventory, String> {
    let funcs = img.functions()?;
    let starts: HashSet<u64> = funcs.iter().map(|f| f.0).collect();
    let mut inv = Inventory { code_bytes: img.code.1 - img.code.0, functions: funcs.len(), ..Default::default() };
    let mut unknown_targets = HashSet::new();
    let mut covered_end = img.code.0;
    for &(s, e) in &funcs {
        if s > covered_end && s <= img.code.1 {
            let gap = &img.bytes[covered_end as usize..s as usize];
            inv.gap_bytes += gap.len() as u64;
            inv.gap_padding += gap.iter().filter(|&&b| b == 0xcc || b == 0x90 || b == 0).count() as u64;
        }
        covered_end = covered_end.max(e);
        inv.function_bytes += e - s;
        let bytes = &img.bytes[s as usize..e as usize];
        let mut d = Decoder::with_ip(64, bytes, s, DecoderOptions::NONE);
        let mut n = 0u64;
        let mut i = Instruction::default();
        // The last few instructions (for a jump table's load ahead of its `jmp reg`).
        let mut recent: [Instruction; 4] = Default::default();
        while d.can_decode() {
            d.decode_out(&mut i);
            n += 1;
            if i.is_invalid() {
                inv.invalid += 1;
                continue;
            }
            count(&mut inv, &i, (s, e), &starts, &mut unknown_targets, &recent);
            recent.rotate_left(1);
            recent[3] = i;
        }
        inv.instructions += n;
        let b = match n {
            0..=16 => 0,
            17..=64 => 1,
            65..=256 => 2,
            257..=1024 => 3,
            1025..=4096 => 4,
            _ => 5,
        };
        inv.size_buckets[b] += 1;
        if n > inv.largest_function.1 {
            inv.largest_function = (s, n);
        }
    }
    if img.code.1 > covered_end {
        let gap = &img.bytes[covered_end as usize..img.code.1 as usize];
        inv.gap_bytes += gap.len() as u64;
        inv.gap_padding += gap.iter().filter(|&&b| b == 0xcc || b == 0x90 || b == 0).count() as u64;
    }
    inv.calls_to_unknown_targets = unknown_targets.len();
    Ok(inv)
}

fn mem_kind(i: &Instruction) -> Option<&'static str> {
    (0..i.op_count()).find(|&k| i.op_kind(k) == OpKind::Memory).map(|_| {
        if i.is_ip_rel_memory_operand() {
            "rip"
        } else if i.memory_index() != Register::None && i.memory_index_scale() >= 4 {
            "table"
        } else {
            "mem"
        }
    })
}

fn count(inv: &mut Inventory, i: &Instruction, f: (u64, u64), starts: &HashSet<u64>, unknown: &mut HashSet<u64>, recent: &[Instruction; 4]) {
    *inv.mnemonics.entry(i.mnemonic()).or_default() += 1;
    let fc = i.flow_control();
    *inv.flow.entry(format!("{fc:?}")).or_default() += 1;
    match fc {
        FlowControl::Call => {
            inv.calls_direct += 1;
            let t = i.near_branch_target();
            if !starts.contains(&t) {
                inv.calls_to_unknown += 1;
                unknown.insert(t);
            }
        }
        FlowControl::IndirectCall => match mem_kind(i) {
            None => inv.calls_indirect_reg += 1,
            Some("rip") => inv.calls_indirect_rip += 1,
            Some(_) => inv.calls_indirect_mem += 1,
        },
        FlowControl::IndirectBranch => {
            match mem_kind(i) {
                None => inv.jumps_indirect_reg += 1,
                Some("rip") => inv.jumps_indirect_rip += 1,
                Some(_) => inv.jumps_indirect_mem += 1,
            }
            let table = match mem_kind(i) {
                Some("table") => true,
                None => {
                    // `jmp reg` after a load of reg from `[base + index*4/8]` (with an add of
                    // the table's base between, as position-independent tables do).
                    let r = i.op0_register().full_register();
                    recent.iter().any(|p| p.op0_kind() == OpKind::Register && p.op0_register().full_register() == r && mem_kind(p) == Some("table"))
                }
                _ => false,
            };
            if table {
                inv.jumps_table_like += 1;
            }
        }
        FlowControl::UnconditionalBranch if i.op0_kind() == OpKind::NearBranch64 => {
            let t = i.near_branch_target();
            if t < f.0 || t >= f.1 {
                inv.tail_jumps += 1;
                if !starts.contains(&t) {
                    inv.tail_jumps_to_unknown += 1;
                }
            }
        }
        FlowControl::Return => inv.returns += 1,
        _ => {}
    }
    if i.has_lock_prefix() {
        inv.lock_prefixed += 1;
    }
    if i.mnemonic() == Mnemonic::Xchg && mem_kind(i).is_some() {
        inv.xchg_mem += 1;
    }
    if matches!(i.mnemonic(), Mnemonic::Mfence | Mnemonic::Sfence | Mnemonic::Lfence) {
        inv.fences += 1;
    }
    match i.segment_prefix() {
        Register::FS => inv.fs_uses += 1,
        Register::GS => inv.gs_uses += 1,
        _ => {}
    }
    if matches!(i.code(), Code::Syscall) {
        inv.syscalls += 1;
    }
    let ymm = (0..i.op_count()).any(|k| i.op_kind(k) == OpKind::Register && i.op_register(k).is_ymm());
    if ymm {
        inv.ymm_instructions += 1;
    }
    let feats = i.cpuid_features();
    if feats.contains(&CpuidFeature::FPU) {
        inv.x87_instructions += 1;
        *inv.x87_functions.entry(f.0).or_default() += 1;
    }
    for c in feats {
        *inv.features.entry(format!("{c:?}")).or_default() += 1;
    }
}

impl Inventory {
    pub fn report(&self) -> String {
        let mut s = String::new();
        let pct = |a: u64, b: u64| if b == 0 { 0.0 } else { a as f64 * 100.0 / b as f64 };
        let _ = writeln!(s, "code segment      {:>12} bytes ({:.1} MiB)", self.code_bytes, self.code_bytes as f64 / 1048576.0);
        let _ = writeln!(s, "functions         {:>12} covering {} bytes ({:.1}% of the segment)", self.functions, self.function_bytes, pct(self.function_bytes, self.code_bytes));
        let _ = writeln!(s, "  outside them    {:>12} bytes, {} of them padding", self.gap_bytes, self.gap_padding);
        let _ = writeln!(s, "  by size (insns) <=16 {} | <=64 {} | <=256 {} | <=1k {} | <=4k {} | more {}", self.size_buckets[0], self.size_buckets[1], self.size_buckets[2], self.size_buckets[3], self.size_buckets[4], self.size_buckets[5]);
        let _ = writeln!(s, "  largest         {:#x}, {} instructions", self.largest_function.0, self.largest_function.1);
        let _ = writeln!(s, "instructions      {:>12} (invalid {})", self.instructions, self.invalid);
        let _ = writeln!(s, "calls direct      {:>12} (to no known function start: {}, {} targets)", self.calls_direct, self.calls_to_unknown, self.calls_to_unknown_targets);
        let _ = writeln!(s, "calls indirect    reg {} | [rip] {} | [mem] {}", self.calls_indirect_reg, self.calls_indirect_rip, self.calls_indirect_mem);
        let _ = writeln!(s, "jumps indirect    reg {} | [rip] {} | [mem] {} (jump-table shaped: {})", self.jumps_indirect_reg, self.jumps_indirect_rip, self.jumps_indirect_mem, self.jumps_table_like);
        let _ = writeln!(s, "tail jumps        {:>12} (to no known function start: {})", self.tail_jumps, self.tail_jumps_to_unknown);
        let _ = writeln!(s, "returns           {:>12}", self.returns);
        let _ = writeln!(s, "atomics           lock {} | xchg mem {} | fences {}", self.lock_prefixed, self.xchg_mem, self.fences);
        let _ = writeln!(s, "segments          fs {} | gs {} | syscall {}", self.fs_uses, self.gs_uses, self.syscalls);
        let _ = writeln!(s, "ymm (256-bit)     {:>12} ({:.2}%)", self.ymm_instructions, pct(self.ymm_instructions, self.instructions));
        let _ = writeln!(s, "x87               {:>12} in {} functions", self.x87_instructions, self.x87_functions.len());
        if std::env::var_os("RECOMP_LIST_X87").is_some() {
            let mut v: Vec<_> = self.x87_functions.iter().collect();
            v.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
            for (a, n) in v {
                let _ = writeln!(s, "  {a:#x}: {n}");
            }
        }
        let _ = writeln!(s, "distinct mnemonics {}", self.mnemonics.len());
        let mut f: Vec<_> = self.features.iter().collect();
        f.sort_by(|a, b| b.1.cmp(a.1));
        let _ = writeln!(s, "instruction sets  {}", f.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", "));
        let mut m: Vec<_> = self.mnemonics.iter().collect();
        m.sort_by(|a, b| b.1.cmp(a.1));
        let top = if std::env::var_os("RECOMP_ALL_MNEMONICS").is_some() { usize::MAX } else { 40 };
        let _ = writeln!(s, "top mnemonics     {}", m.iter().take(top).map(|(k, v)| format!("{k:?} {v}")).collect::<Vec<_>>().join(", "));
        s
    }
}
