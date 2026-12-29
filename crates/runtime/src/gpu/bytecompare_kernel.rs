//! Integer-only diagnostic kernel. Serial oracle mode and parallel mode use the
//! SAME SPIR-V. No title shader is changed. Three SSBOs: copied, source, results.
use rspirv::{
    binary::Assemble,
    dr::{Builder, Operand},
    spirv::*,
};
pub const RESULT_WORDS: usize = 4 + 64 * 4;
pub fn shader() -> Vec<u32> {
    build().expect("byte comparison kernel")
}
fn build() -> Result<Vec<u32>, rspirv::dr::Error> {
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.extension("SPV_KHR_storage_buffer_storage_class");
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let void = b.type_void();
    let boolean = b.type_bool();
    let u = b.type_int(32, 0);
    let v3 = b.type_vector(u, 3);
    let arr = b.type_runtime_array(u);
    b.decorate(arr, Decoration::ArrayStride, [lit(4)]);
    let st = b.type_struct([arr]);
    b.decorate(st, Decoration::Block, []);
    b.member_decorate(st, 0, Decoration::Offset, [lit(0)]);
    let pst = b.type_pointer(None, StorageClass::StorageBuffer, st);
    let pu = b.type_pointer(None, StorageClass::StorageBuffer, u);
    let mut buffers = [0; 3];
    for (i, v) in buffers.iter_mut().enumerate() {
        *v = b.variable(pst, None, StorageClass::StorageBuffer, None);
        b.decorate(*v, Decoration::DescriptorSet, [lit(0)]);
        b.decorate(*v, Decoration::Binding, [lit(i as u32)]);
        if i < 2 {
            b.decorate(*v, Decoration::NonWritable, []);
        }
    }
    let pc = b.type_struct([u, u, u, u]);
    b.decorate(pc, Decoration::Block, []);
    for i in 0..4 {
        b.member_decorate(pc, i, Decoration::Offset, [lit(i * 4)]);
    }
    let ppc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let ppu = b.type_pointer(None, StorageClass::PushConstant, u);
    let pcs = b.variable(ppc, None, StorageClass::PushConstant, None);
    let pin = b.type_pointer(None, StorageClass::Input, v3);
    let gid = b.variable(pin, None, StorageClass::Input, None);
    b.decorate(
        gid,
        Decoration::BuiltIn,
        [Operand::BuiltIn(BuiltIn::GlobalInvocationId)],
    );
    let pf = b.type_pointer(None, StorageClass::Function, u);
    let c: Vec<_> = (0..8).map(|i| b.constant_bit32(u, i)).collect();
    let max = b.constant_bit32(u, u32::MAX);
    let ff = b.constant_bit32(u, 255);
    let slots = b.constant_bit32(u, 64);
    let ft = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, ft)?;
    b.begin_block(None)?;
    let index = b.variable(pf, None, StorageClass::Function, None);
    let mut p = Vec::new();
    for i in 0..4 {
        let ptr = b.access_chain(ppu, None, pcs, [c[i]])?;
        p.push(b.load(u, None, ptr, None, [])?);
    }
    let g = b.load(v3, None, gid, None, [])?;
    let id = b.composite_extract(u, None, g, [0])?;
    let lead = b.bitwise_and(u, None, p[0], c[3])?;
    let end = b.i_add(u, None, p[2], lead)?;
    let end3 = b.i_add(u, None, end, c[3])?;
    let words = b.shift_right_logical(u, None, end3, c[2])?;
    let astart = b.shift_right_logical(u, None, p[0], c[2])?;
    let bstart = b.shift_right_logical(u, None, p[1], c[2])?;
    let serial = b.i_equal(boolean, None, p[3], c[0])?;
    let id0 = b.i_equal(boolean, None, id, c[0])?;
    let notserial = b.logical_not(boolean, None, serial)?;
    let eligible = b.logical_or(boolean, None, id0, notserial)?;
    let inside = b.u_less_than(boolean, None, id, words)?;
    let eligible = b.logical_and(boolean, None, eligible, inside)?;
    let stride = b.select(u, None, serial, c[1], words)?;
    b.store(index, id, None, [])?;
    let (hdr, body, cont, exit, done) = (b.id(), b.id(), b.id(), b.id(), b.id());
    b.selection_merge(done, SelectionControl::NONE)?;
    b.branch_conditional(eligible, hdr, done, [])?;
    b.begin_block(Some(hdr))?;
    let i = b.load(u, None, index, None, [])?;
    let inside = b.u_less_than(boolean, None, i, words)?;
    b.loop_merge(exit, cont, LoopControl::NONE, [])?;
    b.branch_conditional(inside, body, exit, [])?;
    b.begin_block(Some(body))?;
    let ai = b.i_add(u, None, astart, i)?;
    let bi = b.i_add(u, None, bstart, i)?;
    let ap = b.access_chain(pu, None, buffers[0], [c[0], ai])?;
    let bp = b.access_chain(pu, None, buffers[1], [c[0], bi])?;
    let a = b.load(u, None, ap, Some(MemoryAccess::VOLATILE), [])?;
    let bv = b.load(u, None, bp, Some(MemoryAccess::VOLATILE), [])?;
    let xor = b.bitwise_xor(u, None, a, bv)?;
    let word_byte = b.i_mul(u, None, i, c[4])?;
    let mut count = c[0];
    let mut mask = c[0];
    let mut first = max;
    for k in 0..4usize {
        let sh = b.constant_bit32(u, (k * 8) as u32);
        let shifted = b.shift_right_logical(u, None, xor, sh)?;
        let byte = b.bitwise_and(u, None, shifted, ff)?;
        let diff = b.i_not_equal(boolean, None, byte, c[0])?;
        let at = b.i_add(u, None, word_byte, c[k])?;
        let after_lead = b.u_greater_than_equal(boolean, None, at, lead)?;
        let logical = b.i_sub(u, None, at, lead)?;
        let below = b.u_less_than(boolean, None, logical, p[2])?;
        let valid = b.logical_and(boolean, None, after_lead, below)?;
        let changed = b.logical_and(boolean, None, valid, diff)?;
        let n = b.select(u, None, changed, c[1], c[0])?;
        count = b.i_add(u, None, count, n)?;
        let bit = b.constant_bit32(u, 1 << k);
        let bit = b.select(u, None, changed, bit, c[0])?;
        mask = b.bitwise_or(u, None, mask, bit)?;
        let unset = b.i_equal(boolean, None, first, max)?;
        let take = b.logical_and(boolean, None, unset, changed)?;
        first = b.select(u, None, take, logical, first)?;
    }
    let changed = b.i_not_equal(boolean, None, count, c[0])?;
    let (store, join, sample, sampled) = (b.id(), b.id(), b.id(), b.id());
    b.selection_merge(join, SelectionControl::NONE)?;
    b.branch_conditional(changed, store, join, [])?;
    b.begin_block(Some(store))?;
    let total = b.access_chain(pu, None, buffers[2], [c[0], c[0]])?;
    b.atomic_i_add(u, None, total, c[1], c[0], count)?;
    let minp = b.access_chain(pu, None, buffers[2], [c[0], c[1]])?;
    b.atomic_u_min(u, None, minp, c[1], c[0], first)?;
    let wp = b.access_chain(pu, None, buffers[2], [c[0], c[2]])?;
    let slot = b.atomic_i_add(u, None, wp, c[1], c[0], c[1])?;
    let keep = b.u_less_than(boolean, None, slot, slots)?;
    b.selection_merge(sampled, SelectionControl::NONE)?;
    b.branch_conditional(keep, sample, sampled, [])?;
    b.begin_block(Some(sample))?;
    let at = b.i_mul(u, None, slot, c[4])?;
    let at = b.i_add(u, None, at, c[4])?;
    for (k, value) in [i, a, bv, mask].into_iter().enumerate() {
        let offset = b.i_add(u, None, at, c[k])?;
        let ptr = b.access_chain(pu, None, buffers[2], [c[0], offset])?;
        b.store(ptr, value, None, [])?;
    }
    b.branch(sampled)?;
    b.begin_block(Some(sampled))?;
    b.branch(join)?;
    b.begin_block(Some(join))?;
    b.branch(cont)?;
    b.begin_block(Some(cont))?;
    let old = b.load(u, None, index, None, [])?;
    let next = b.i_add(u, None, old, stride)?;
    b.store(index, next, None, [])?;
    b.branch(hdr)?;
    b.begin_block(Some(exit))?;
    b.branch(done)?;
    b.begin_block(Some(done))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [gid]);
    b.execution_mode(f, ExecutionMode::LocalSize, [64, 1, 1]);
    Ok(b.module().assemble())
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_comparison_shader_passes_spirv_validation_before_the_card() {
        use std::io::Write;
        use std::process::{Command, Stdio};
        let code = super::shader();
        let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut child = Command::new("spirv-val")
            .args(["--target-env", "vulkan1.2", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spirv-val must be present before this diagnostic goes to the card");
        child.stdin.take().unwrap().write_all(&bytes).unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
