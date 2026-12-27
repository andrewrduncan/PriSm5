//! Small, independently checked kernels for `DS_PIECE_RACE=1 --dispatch-bench`.
use super::*;

/// Page-span predicate: production's 64-bit subtraction, its equivalent high-word
/// predicate for 4-GiB-aligned endpoints, and a loop with the predicate removed.
#[derive(Clone, Copy, Debug)]
pub enum Bounds {
    Empty,
    Relative64,
    High32,
}

pub const RACE_LOCAL: u32 = 64;
pub const RACE_STEPS: u32 = 4;
pub const RACE_MIX: u64 = 0x9e37_79b9_7f4a_7c15;

/// Four dependent pieces per loop, or four independent chains. Push constants are
/// `{iterations: u32, seed: u32, address_mask: u64}`; binding 0 holds four u64s per
/// invocation. Inputs and iteration count are supplied after pipeline compilation.
pub fn bounds(which: Bounds, dependent: bool) -> Vec<u32> {
    build(which, dependent).expect("bounds race kernel")
}
fn build(which: Bounds, dependent: bool) -> Result<Vec<u32>, rspirv::dr::Error> {
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.extension("SPV_KHR_storage_buffer_storage_class");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let (void, boolean, u, wide) = (
        b.type_void(),
        b.type_bool(),
        b.type_int(32, 0),
        b.type_int(64, 0),
    );
    let v3 = b.type_vector(u, 3);
    let array = b.type_runtime_array(wide);
    b.decorate(array, Decoration::ArrayStride, [lit(8)]);
    let block = b.type_struct([array]);
    b.decorate(block, Decoration::Block, []);
    b.member_decorate(block, 0, Decoration::Offset, [lit(0)]);
    let pb = b.type_pointer(None, StorageClass::StorageBuffer, block);
    let pw = b.type_pointer(None, StorageClass::StorageBuffer, wide);
    let pc = b.type_struct([u, u, wide]);
    b.decorate(pc, Decoration::Block, []);
    for (i, offset) in [0, 4, 8].into_iter().enumerate() {
        b.member_decorate(pc, i as u32, Decoration::Offset, [lit(offset)]);
    }
    let ppc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let ppu = b.type_pointer(None, StorageClass::PushConstant, u);
    let ppw = b.type_pointer(None, StorageClass::PushConstant, wide);
    let pin = b.type_pointer(None, StorageClass::Input, v3);
    let gid = global(&mut b, pin, StorageClass::Input);
    b.decorate(
        gid,
        Decoration::BuiltIn,
        [Operand::BuiltIn(BuiltIn::GlobalInvocationId)],
    );
    let buf = global(&mut b, pb, StorageClass::StorageBuffer);
    b.decorate(buf, Decoration::DescriptorSet, [lit(0)]);
    b.decorate(buf, Decoration::Binding, [lit(0)]);
    let pcs = global(&mut b, ppc, StorageClass::PushConstant);
    let (zero, one, two, four) = (
        b.constant_bit32(u, 0),
        b.constant_bit32(u, 1),
        b.constant_bit32(u, 2),
        b.constant_bit32(u, 4),
    );
    let (z64, mul, add, mix, shift) = (
        b.constant_bit64(wide, 0),
        b.constant_bit64(wide, 1664525),
        b.constant_bit64(wide, 1013904223),
        b.constant_bit64(wide, RACE_MIX),
        b.constant_bit64(wide, 32),
    );
    let (base, span) = (
        b.constant_bit64(wide, crate::translate::PT_BASE),
        b.constant_bit64(wide, crate::translate::PT_END - crate::translate::PT_BASE),
    );
    const {
        assert!(
            crate::translate::PT_BASE & 0xffff_ffff == 0
                && crate::translate::PT_END & 0xffff_ffff == 0
        )
    };
    let (hi_base, hi_span) = (
        b.constant_bit32(u, (crate::translate::PT_BASE >> 32) as u32),
        b.constant_bit32(
            u,
            ((crate::translate::PT_END - crate::translate::PT_BASE) >> 32) as u32,
        ),
    );
    let salts: Vec<_> = (0..4u64)
        .map(|i| b.constant_bit64(wide, i.wrapping_mul(RACE_MIX)))
        .collect();
    let ft = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, ft)?;
    let entry = b.begin_block(None)?;
    let g = b.load(v3, None, gid, None, [])?;
    let id = b.composite_extract(u, None, g, [0])?;
    let pi = b.access_chain(ppu, None, pcs, [zero])?;
    let iterations = b.load(u, None, pi, None, [])?;
    let ps = b.access_chain(ppu, None, pcs, [one])?;
    let seed = b.load(u, None, ps, None, [])?;
    let pm = b.access_chain(ppw, None, pcs, [two])?;
    let mask = b.load(wide, None, pm, None, [])?;
    // A runtime XOR in the empty chain prevents folding its four affine steps
    // into a single multiply/add, independently of the predicate under test.
    let empty_flag = b.u_convert(wide, None, seed)?;
    let empty_flag = b.i_mul(wide, None, empty_flag, mix)?;
    let initial = b.bitwise_xor(u, None, id, seed)?;
    let initial = b.u_convert(wide, None, initial)?;
    let initial: Vec<_> = salts
        .iter()
        .map(|&salt| b.bitwise_xor(wide, None, initial, salt))
        .collect::<Result<_, _>>()?;
    let (head, body, cont, end) = (b.id(), b.id(), b.id(), b.id());
    let next_i = b.id();
    let chains = if dependent { 1 } else { 4 };
    let next: Vec<_> = (0..chains).map(|_| b.id()).collect();
    b.branch(head)?;
    b.begin_block(Some(head))?;
    let i = b.phi(u, None, [(zero, entry), (next_i, cont)])?;
    let states: Vec<_> = initial
        .iter()
        .zip(&next)
        .map(|(&a, &n)| b.phi(wide, None, [(a, entry), (n, cont)]))
        .collect::<Result<_, _>>()?;
    let more = b.u_less_than(boolean, None, i, iterations)?;
    b.loop_merge(end, cont, spirv::LoopControl::DONT_UNROLL, [])?;
    b.branch_conditional(more, body, end, [])?;
    b.begin_block(Some(body))?;
    let mut previous = states[0];
    for k in 0..4 {
        let x = if dependent { previous } else { states[k] };
        let a = b.bitwise_and(wide, None, x, mask)?;
        let flag = match which {
            Bounds::Empty => empty_flag,
            Bounds::Relative64 => {
                let rel = b.i_sub(wide, None, a, base)?;
                let inside = b.u_less_than(boolean, None, rel, span)?;
                b.select(wide, None, inside, mix, z64)?
            }
            Bounds::High32 => {
                let high = b.shift_right_logical(wide, None, a, shift)?;
                let high = b.u_convert(u, None, high)?;
                let rel = b.i_sub(u, None, high, hi_base)?;
                let inside = b.u_less_than(boolean, None, rel, hi_span)?;
                b.select(wide, None, inside, mix, z64)?
            }
        };
        let m = b.i_mul(wide, None, x, mul)?;
        let m = b.i_add(wide, None, m, add)?;
        let destination = if dependent {
            if k == 3 {
                next[0]
            } else {
                b.id()
            }
        } else {
            next[k]
        };
        let v = b.bitwise_xor(wide, Some(destination), m, flag)?;
        previous = v;
    }
    b.branch(cont)?;
    b.begin_block(Some(cont))?;
    b.i_add(u, Some(next_i), i, one)?;
    b.branch(head)?;
    b.begin_block(Some(end))?;
    let at = b.i_mul(u, None, id, four)?;
    for k in 0..4 {
        let state = states[if dependent { 0 } else { k }];
        let ck = b.constant_bit32(u, k as u32);
        let index = b.i_add(u, None, at, ck)?;
        let p = b.access_chain(pw, None, buf, [zero, index])?;
        b.store(p, state, None, [])?;
    }
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [gid]);
    b.execution_mode(f, ExecutionMode::LocalSize, [RACE_LOCAL, 1, 1]);
    Ok(b.module().assemble())
}

/// CPU reference uses the endpoint comparisons, independent of either shader form.
pub fn reference(
    id: u32,
    seed: u32,
    mask: u64,
    iterations: u32,
    dependent: bool,
    empty: bool,
) -> [u64; 4] {
    let mut states =
        std::array::from_fn(|k| (id ^ seed) as u64 ^ (k as u64).wrapping_mul(RACE_MIX));
    if dependent {
        let first = states[0];
        states.fill(first);
    }
    for _ in 0..iterations {
        let mut previous = states[0];
        for state in &mut states {
            let x = if dependent { previous } else { *state };
            let a = x & mask;
            let inside = (crate::translate::PT_BASE..crate::translate::PT_END).contains(&a);
            *state = x.wrapping_mul(1664525).wrapping_add(1013904223)
                ^ if empty {
                    (seed as u64).wrapping_mul(RACE_MIX)
                } else if inside {
                    RACE_MIX
                } else {
                    0
                };
            previous = *state;
        }
        if dependent {
            states.fill(previous);
        }
    }
    states
}

#[cfg(test)]
mod tests {
    #[test]
    fn aligned_bounds_high_word_is_exact() {
        use crate::translate::{PT_BASE, PT_END};
        // Both endpoint-adjacent low words, high-word underflow and the top
        // address exercise all places where a 64-bit borrow could matter.
        for high in (0..=128u64).chain([u32::MAX as u64]) {
            for low in [0, 1, 0x7fff_ffff, 0xffff_ffff] {
                let a = (high << 32) | low;
                let reference = (PT_BASE..PT_END).contains(&a);
                let relative = a.wrapping_sub(PT_BASE) < PT_END - PT_BASE;
                let narrow = (high as u32).wrapping_sub((PT_BASE >> 32) as u32)
                    < ((PT_END - PT_BASE) >> 32) as u32;
                assert_eq!(relative, reference, "{a:#x}");
                assert_eq!(narrow, reference, "{a:#x}");
            }
        }
    }
}
