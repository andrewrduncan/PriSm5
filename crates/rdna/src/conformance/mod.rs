//! Conformance cases: small compute programs with inputs and the outputs the hardware gives.
//!
//! Each case runs one workgroup, of one wave (32 or 64 lanes) or of several. User SGPRs s[0:3] hold the V# of the
//! input buffer and s[4:7] the V# of the output buffer (raw dword buffers); v0 is the thread. The
//! output starts filled with `UNWRITTEN`. Outputs are laid out by slot: dword `slot * lanes + lane`.
//!
//! The expected outputs come from reference rules (each documented with what the hardware does),
//! not from running the translator or the interpreter: the interpreter (`run_emu`, the unit tests
//! below) and the GPU path (`prism5 --conformance`, `gpu::rundispatch`) are both checked against
//! them. Every case runs as the titles' programs do (FLOAT_MODE 0xC0: f32 denormals flushed,
//! f16 / f64 kept; DX10_CLAMP; IEEE_MODE off).
//!
//! - `cases`: hand-written cases, one behaviour each.
//! - `rays`: random ray-node tests that compare the ways a ray test can run (`--bvh-check`).
//! - `valu`: per-instruction cases generated from reference models over edge-value grids.
//! - `valu16`: the same for f16 and 16-bit integer instructions (op_sel, packed math).

mod cases;
pub mod doubles;
pub mod masks;
mod partial_wave;
mod relative;
pub mod rays;
pub mod valu;
pub mod valu16;

use crate::emu::{Env, Group, Launch};

/// The float mode every case runs with: the titles' (PGM_RSRC1 FLOAT_MODE).
pub const FLOAT_MODE: u32 = 0xC0;

/// What an output dword holds before the program runs.
pub const UNWRITTEN: u32 = 0xDEAD_BEEF;

/// Where the runners place the buffers (any addresses work: user data carries them).
pub const INPUT_BASE: u64 = 0x1_0000_0000;
pub const OUTPUT_BASE: u64 = 0x2_0000_0000;

pub struct Case {
    pub name: String,
    pub wave64: bool,
    /// Waves in the workgroup.
    pub waves: u32,
    /// LDS bytes.
    pub lds: u32,
    pub code: Vec<u32>,
    pub input: Vec<u32>,
    /// The expected output buffer (its length is the output's).
    pub expect: Vec<u32>,
    /// What each output slot holds, when they differ (a generated case's instruction per slot);
    /// a slot past the list is exact and named by its number.
    pub slots: Vec<Slot>,
}

/// An output slot: its name (an instruction and its inputs' round) and how close a result must be.
#[derive(Clone, Debug, Default)]
pub struct Slot {
    pub name: String,
    /// The result may differ by this many units in the last place (the hardware's
    /// approximations: rcp, rsq, sqrt, exp, log, sin, cos).
    pub ulp: u32,
    /// Integers: no NaN leniency.
    pub int: bool,
    /// Two f16 halves (a 16-bit result sits in the low one, the high one zero): each half
    /// matches on its own, as f16 (any NaN for a NaN, `ulp` f16 units).
    pub half: bool,
    /// A generated case's operands: (the first operand's dword in the input for lane 0, count);
    /// operand k of lane l is at `first + k * lanes + l`.
    pub args: Option<(usize, usize)>,
}

impl Case {
    pub fn lanes(&self) -> u32 {
        if self.wave64 { 64 } else { 32 }
    }

    /// Threads of the workgroup.
    pub fn threads(&self) -> u32 {
        self.lanes() * self.waves
    }

    /// COMPUTE_PGM_RSRC2: 8 user SGPRs, lane ids in v0 only, LDS_SIZE in blocks of 512 bytes.
    pub fn rsrc2(&self) -> u32 {
        8 << 1 | self.lds.div_ceil(512) << 15
    }

    /// The user data for buffers at `input` and `output`.
    pub fn user_data(&self, input: u64, output: u64) -> Vec<u32> {
        let mut u = raw_buffer(input, self.input.len() as u32 * 4).to_vec();
        u.extend(raw_buffer(output, self.expect.len() as u32 * 4));
        u
    }
}

/// A raw dword buffer's V#: base, no stride, `bytes` records, DST_SEL XYZW, FORMAT 32_FLOAT,
/// RESOURCE_LEVEL 1, OOB_SELECT 3 (raw: out-of-range bytes by offset).
pub fn raw_buffer(base: u64, bytes: u32) -> [u32; 4] {
    let dst_sel = 4 | 5 << 3 | 6 << 6 | 7 << 9;
    [base as u32, (base >> 32) as u32 & 0xFFFF, bytes, dst_sel | 22 << 12 | 1 << 24 | 3 << 28]
}

/// A bounded-destination / unknown-source fixture, with reference integer outputs.
pub fn relative_mixed_case(wave64: bool, base: u16, bound: u32, index: u32, offset: u32) -> Case {
    relative::case(wave64, base, bound, index, offset, false)
}

/// The same register mechanism on a grid: enable TGID_X_EN and repeat the expected
/// per-workgroup output for each workgroup. Different groups store to disjoint ranges.
pub fn relative_mixed_race_case() -> Case {
    relative::case(false, 250, 3, 2, 0, true)
}

/// Every case.
pub fn cases() -> Vec<Case> {
    // (`DS_CONF_ONLY_MASKS=1`, diagnosis: the generated mask cases alone, with many seeds.)
    if std::env::var("DS_CONF_ONLY_MASKS").is_ok_and(|v| v == "1") {
        return masks::cases();
    }
    let mut v = cases::all();
    v.extend(valu::cases());
    v.extend(valu16::cases());
    v.extend(masks::cases());
    v
}

/// Cases for the GPU only: they read memory the interpreter has none of.
pub fn gpu_cases() -> Vec<Case> {
    cases::gpu()
}

/// Cases for a dispatch sized in threads that ends inside its workgroup, with that size (the GPU
/// only: the interpreter starts whole workgroups).
pub fn sized_cases() -> Vec<(Case, u32)> {
    cases::sized()
}

/// Partial guest groups: surplus wave lanes start outside EXEC and remain available.
pub fn partial_wave_cases() -> Vec<(Case, [u32; 3])> {
    if BEYOND_MSL { partial_wave::cases() } else { Vec::new() }
}

/// Input-dependent shape race; expected values still come from integer reference operations.
pub fn partial_wave_race_case(wave64: bool, shape: [u32; 3]) -> Case {
    partial_wave::race_case(wave64, shape)
}

/// Whether the cases have the instructions the direct MSL translator (`shader-msl`) does not know
/// yet (v_dot2c_f32_f16, v_ldexp_f16): on a Mac its own test runs every case and allows none it
/// can't translate.
const BEYOND_MSL: bool = cfg!(not(target_os = "macos"));

/// The interpreter's run of `case`: the output buffer.
pub fn run_emu(case: &Case) -> Result<Vec<u32>, String> {
    run_emu_with_shape(case, [case.threads(), 1, 1])
}

/// The independent interpreter, with the actual guest workgroup shape.
pub fn run_emu_with_shape(case: &Case, local_size: [u32; 3]) -> Result<Vec<u32>, String> {
    struct Mem {
        input: Vec<u8>,
        output: Vec<u8>,
    }
    impl Mem {
        fn at(&mut self, addr: u64, len: usize) -> Option<&mut [u8]> {
            for (base, buf) in [(INPUT_BASE, &mut self.input), (OUTPUT_BASE, &mut self.output)] {
                if addr >= base && addr + len as u64 <= base + buf.len() as u64 {
                    let o = (addr - base) as usize;
                    return Some(&mut buf[o..o + len]);
                }
            }
            None
        }
    }
    impl Env for Mem {
        fn read(&mut self, addr: u64, out: &mut [u8]) -> bool {
            match self.at(addr, out.len()) {
                Some(b) => {
                    out.copy_from_slice(b);
                    true
                }
                None => false,
            }
        }
        fn write(&mut self, addr: u64, data: &[u8]) {
            if let Some(b) = self.at(addr, data.len()) {
                b.copy_from_slice(data);
            }
        }
        fn texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32) -> Option<[u32; 4]> {
            None
        }
        fn store_texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32, _: [u32; 4]) {}
    }
    let bytes = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let mut mem = Mem { input: bytes(&case.input), output: bytes(&vec![UNWRITTEN; case.expect.len()]) };
    let prog = crate::decode_program(&case.code).map_err(|e| e.0)?;
    let launch = Launch {
        wave64: case.wave64,
        local_size,
        rsrc2: case.rsrc2() | if local_size[1] > 1 || local_size[2] > 1 { 2 << 11 } else { 0 },
        user: case.user_data(INPUT_BASE, OUTPUT_BASE),
        group: [0; 3],
        threads: [0; 3],
        lds_bytes: case.lds,
        code_base: 0,
        float_mode: FLOAT_MODE,
        probe: None,
    };
    Group::new(&prog, &mut mem, launch).run(1_000_000)?;
    Ok(mem.output.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// Whether `got` passes for `want` under `slot`'s rule: the same bits; for floats any NaN for a
/// NaN (payloads are their own cases) and `ulp` units in the last place.
pub fn matches(slot: &Slot, want: u32, got: u32) -> bool {
    if want == got || slot.int {
        return want == got;
    }
    if slot.half {
        return [0, 16].iter().all(|&sh| {
            let (w, g) = ((want >> sh) & 0xFFFF, (got >> sh) & 0xFFFF);
            let nan = |h: u32| h & 0x7C00 == 0x7C00 && h & 0x3FF != 0;
            if nan(w) || nan(g) {
                return nan(w) && nan(g);
            }
            w == g || (w >> 15 == g >> 15 && w.abs_diff(g) <= slot.ulp)
        });
    }
    let (w, g) = (f32::from_bits(want), f32::from_bits(got));
    if w.is_nan() || g.is_nan() {
        return w.is_nan() && g.is_nan();
    }
    // A zero for the min normal of its sign: the result just below it flushed before rounding
    // (Apple GPUs) rather than rounded up to it, a neighbour on the flushed number line. Exact
    // rounding there would cost every multiply and add a check.
    if got << 1 == 0 && want & 0x7FFF_FFFF == 0x0080_0000 && want >> 31 == got >> 31 {
        return true;
    }
    // (Units in the last place between same-signed values; +0 and -0 differ.)
    (want >> 31 == got >> 31) && want.abs_diff(got) <= slot.ulp
}

/// Every difference between `got` and the case's expected output, as messages (at most `max`).
pub fn check(case: &Case, got: &[u32], max: usize) -> Vec<String> {
    let lanes = case.lanes() as usize;
    if got.len() != case.expect.len() {
        return vec![format!("{}: {} output dwords, expected {}", case.name, got.len(), case.expect.len())];
    }
    let exact = Slot::default();
    let mut out = Vec::new();
    for (i, (&w, &g)) in case.expect.iter().zip(got).enumerate() {
        let (s, l) = (i / lanes, i % lanes);
        let slot = case.slots.get(s).unwrap_or(&exact);
        if !matches(slot, w, g) {
            if out.len() == max {
                out.push(format!("{}: ... more", case.name));
                break;
            }
            let at = if slot.name.is_empty() { format!("slot {s}") } else { slot.name.clone() };
            out.push(format!("{}: {at} lane {l}{} is {g:#010x}, expected {w:#010x}", case.name, inputs(case, s, l)));
        }
    }
    out
}

/// A generated case's operands of slot `s`, lane `l` (" (a, b, c)"); empty for hand cases.
fn inputs(case: &Case, s: usize, l: usize) -> String {
    let Some((first, n)) = case.slots.get(s).and_then(|s| s.args) else { return String::new() };
    let lanes = case.lanes() as usize;
    let v: Vec<String> = (0..n).map(|k| format!("{:#010x}", case.input[first + k * lanes + l])).collect();
    format!(" ({})", v.join(", "))
}

/// The differences grouped by instruction: per slot name (rounds merged) its count and first
/// message.
pub fn summary(case: &Case, got: &[u32]) -> Vec<String> {
    let mut by: Vec<(String, usize, String)> = Vec::new();
    for msg in check(case, got, usize::MAX) {
        let key = msg.split(" round ").next().unwrap_or(&msg).split(" lane ").next().unwrap_or(&msg).to_string();
        match by.iter_mut().find(|e| e.0 == key) {
            Some(e) => e.1 += 1,
            None => by.push((key, 1, msg)),
        }
    }
    by.into_iter().map(|(_, n, first)| format!("{n:>5} x {first}")).collect()
}

#[cfg(test)]
mod tests {
    /// The interpreter matches every case it can run. Cases with instructions it does not
    /// emulate (the 16-bit families: it has no f16) are listed, not failed: the GPU path
    /// (`prism5 --conformance`) checks them against the same reference models.
    #[test]
    fn interpreter_conforms() {
        let mut failures = Vec::new();
        for c in super::cases() {
            match super::run_emu(&c) {
                Ok(o) => failures.extend(super::summary(&c, &o)),
                Err(e) if e.contains("not emulated") => println!("{}: skipped ({e})", c.name),
                Err(e) => failures.push(format!("{}: {e}", c.name)),
            }
        }
        assert!(failures.is_empty(), "{} instructions differ:\n{}", failures.len(), failures.join("\n"));
    }

    /// Every case translates (no instruction the translator lacks) to valid SPIR-V (spirv-val,
    /// when installed): what the GPU runs, checked without a GPU.
    #[test]
    fn cases_translate() {
        translate_all(false);
    }

    /// The same with single waves on the device's own EXEC (`translate::native_waves`), and the
    /// case of spills and a waterfall taken so.
    #[test]
    fn cases_translate_as_native_waves() {
        translate_all(true);
    }

    fn translate_all(native: bool) {
        crate::translate::NATIVE_WAVES_HERE.with(|c| c.set(Some(native)));
        let mut failures = Vec::new();
        let whole = super::cases().into_iter().map(|c| (c, false));
        for (c, partial) in whole.chain(super::sized_cases().into_iter().map(|(c, _)| (c, true))) {
            let code = crate::decode_program(&c.code).unwrap();
            let plan = crate::analysis::analyze(&code, 8, 0);
            let mut spec = crate::translate::tests::cs_spec([c.threads(), 1, 1]);
            spec.wave_sg64 = true;
            spec.partial = partial;
            spec.user_sgprs = 8;
            spec.wave64 = c.wave64;
            spec.cs_rsrc2 = c.rsrc2();
            match crate::translate::translate(&code, &plan, &spec) {
                Err(e) => failures.push(format!("{}: {e}", c.name)),
                Ok(out) => {
                    // (Each lane its own bit alone gives these cases wrong counts, but for programs
                    // of moves, sums and buffer stores, which never look at another lane.)
                    use crate::Enc::{Mubuf, Sopp, Vop1, Vop2};
                    let apart = code.iter().all(|i| matches!(i.enc, Mubuf | Sopp | Vop1 | Vop2));
                    let native_group = out.warnings.iter().any(|w| w.contains("not in lockstep"));
                    // (The generated mask cases: what the card says, `prism5 --conformance`.)
                    // (Lane reads alone, review C34: each lane for itself, in subgroups of 64.)
                    let lane_reads = c.name.starts_with("lanes of both halves");
                    // (Where every lane is there the values go between barriers, as before; where a
                    // wave is not, the module asks for subgroups of 64.)
                    let asks = crate::translate::asks_wave_subgroups(&out.spirv);
                    if lane_reads && (c.name.ends_with("not there") && !asks || out.warnings.iter().any(|w| w.contains("within the 32-lane subgroup"))) {
                        failures.push(format!("{}: lane reads within subgroups of 32: {:?}", c.name, out.warnings));
                    }
                    if c.waves > 1 && !out.sg_waves && !native_group && !apart && !c.name.starts_with("masks ") && !lane_reads && !c.name.starts_with("a wave of 64 summed") {
                        failures.push(format!("{}: waves without whole masks: {:?}", c.name, out.warnings));
                    }
                    // (Its LDS in order without workgroup barriers: the wave is one subgroup.)
                    if partial && !out.sg_waves {
                        failures.push(format!("{}: a started-in-part wave not as a subgroup: {:?}", c.name, out.warnings));
                    }
                    // (The loop's counter needs no whole masks: neither lockstep nor the note.)
                    if native && (c.name.starts_with("spills") || c.name.starts_with("relative reads in a waterfall")) && !out.warnings.iter().any(|w| w.contains("not in lockstep")) {
                        let show = |pc: u32| code.iter().find(|i| i.pc == pc).map(|i| format!("{pc:#x} {}", crate::disasm(i))).unwrap_or_default();
                        let reads: Vec<String> = crate::wavemask::mask_value_reads(&code, c.wave64).into_iter().map(|(w, r)| format!("{} -> {}", show(w), r.map(show).unwrap_or_default())).collect();
                        failures.push(format!("{}: in lockstep: {} {reads:?}", c.name, crate::translate::lockstep_census(&spec, &code)));
                    }
                    if let Err(e) = crate::translate::tests::spirv_val(&out.spirv) {
                        failures.push(format!("{}: spirv-val: {e}", c.name));
                    }
                }
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }
}

#[cfg(test)]
mod partial_wave_tests {
    #[test]
    fn spare_lanes_and_minimum_follow_the_wave_rule() {
        for (case, shape) in super::partial_wave_cases() {
            let got = super::run_emu_with_shape(&case, shape).unwrap();
            assert_eq!(got, case.expect, "{}", case.name);
        }
    }
}
