//! D32 prepass followed by a PS reading the same plane while DB tests it.
use super::*;
use crate::pm4::{gfx::{Gfx12Rings, attr_ring_descriptor}, gfx12_state::{
    BringupBindings, ColorLayout, ColorTarget, PreallocatedPieceContext, PreallocatedPieceDraw,
    encode_bringup_draw, prepare_bringup_draw,
}, reemit::{Program, parse_regset}};
use crate::program::aco::GraphicsStage;

#[test]
#[ignore = "GFX12 only, exclusive GPU lock and ACO bridge"]
fn gpu_depth_prepass_then_sample_read_only() {
    let dev = Arc::new(Device::open_owned(128).unwrap());
    let gfx = dev.info.gfx.unwrap();
    assert!(gfx.is_gfx12());
    let bridge = aco::bridge().unwrap();
    // One fullscreen triangle with a constant clip-space depth of 0.5.
    let es = bridge.lift_graphics(gfx, 64, GraphicsStage::Primitive { guest_user_sgprs: 2 }, "
s_bfe_u32 vcc_hi, s3, 0x80008
s_and_b32 s0, s3, 0xff
s_sub_i32 vcc_lo, 64, vcc_hi
s_lshr_b64 exec, -1, vcc_lo
exp prim v0, off, off, off done
s_sub_i32 vcc_lo, 64, s0
s_waitcnt expcnt(0)
s_lshr_b64 exec, -1, vcc_lo
v_mov_b32_e32 v5, v3
v_lshlrev_b32_e32 v1, 1, v5
v_and_b32_e32 v1, 2, v1
v_and_b32_e32 v2, 2, v5
v_cvt_f32_i32_e32 v1, v1
v_cvt_f32_i32_e32 v2, v2
v_fma_f32 v1, v1, 2.0, -1.0
v_fma_f32 v2, v2, 2.0, -1.0
v_mov_b32_e32 v3, 0.5
v_mov_b32_e32 v4, 1.0
exp pos0 v1, v2, v3, v4 done
s_endpgm
", 0).unwrap();
    let first = bridge.lift_graphics(gfx, 64, GraphicsStage::Pixel, "
v_mov_b32_e32 v0, 0x3c003c00
exp mrt0 v0, v0, v0, v0 done compr vm
s_endpgm
", 0).unwrap();
    let second = bridge.lift_graphics(gfx, 64, GraphicsStage::Pixel, "
native_ps_image_table 0, 1
v_mov_b32_e32 v0, 32
v_mov_b32_e32 v1, 32
image_load v2, [v0, v1], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm host_image_scratch:0x100 host_image_table:0
s_waitcnt vmcnt(0)
v_cvt_pkrtz_f16_f32 v0, v2, v2
exp mrt0 v0, v0, v0, v0 done compr vm
s_endpgm
", 0).unwrap();

    let code = GpuBuf::shader_data(&dev, BLOCK, true).unwrap();
    let write = |at, words: &[u32]| code.write(at, &words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
    write(0, &[0xbf9f0000; 6144]);
    write(0, &es.code);
    write(0x2000, &first.code);
    write(0x4000, &second.code);
    let rings = Gfx12Rings::new(dev.info.num_se).unwrap();
    let ring = GpuBuf::new(&dev, rings.size().next_multiple_of(1 << 20), false, false).unwrap();
    write(0x80a0, &attr_ring_descriptor(ring.va, rings.size() as u32));
    let label = GpuBuf::with(&dev, 4096, false, false, true).unwrap();
    label.write(0, &[0; 16]);
    let rt = GpuBuf::new(&dev, 1920 * 540 * 8, false, false).unwrap();
    rt.write(0, &vec![0; 1920 * 540 * 8]);
    let target = ColorTarget { va: rt.va, width: 1920, height: 540, layout: ColorLayout::Linear };
    let (width, height) = (2560, 1440);
    let stencil_offset = plane_bytes(width, height, 4);
    let bytes = stencil_offset + plane_bytes(width, height, 1);
    let buffer = GpuBuf::shader_data(&dev, bytes, false).unwrap();
    buffer.write(0, &vec![0; bytes as usize]);
    let z = buffer.va;
    let surface = Surface { buffer, stencil_offset, htile: None, z_only: false, clear_z: false, clear_s: false, rendered: false };
    let key = (0x384e80000, 0x385d80000, width, height, 3);
    let mut surfaces = HashMap::from([(key, surface)]);
    let words = [0x0384e800, 0xc1600000, 0x0167c27f, 0x91800924, 0, 0x00700000, 0, 0];
    assert!(sample(&surfaces, words).is_none());

    let mut guest = parse_regset(include_str!("../../../tests/data/des-2809-regset15.txt"), 15).unwrap();
    guest.extend([(0x286d8, 0), (0x28780, 0), (0x28814, 0x240), (0x30908, 4),
        (0x2844c, 1f32.to_bits()), (0x28450, 0), (0x286cc, 0x302), (0x286d0, 0x302)]);
    let template = prepare_bringup_draw(&guest, target, 3).unwrap();
    let es_p = Program { va: code.va, rsrc1: 2, rsrc2: 4, user: vec![0; 2] };
    let ptr = code.va + 0x9000;
    let mut queue = crate::queue::Queue::new(&dev, sync::QueueId(0), Engine::Gfx).unwrap();
    for reading in [false, true] {
        let (ps, ps_bytes) = if reading {
            surfaces.get_mut(&key).unwrap().rendered = true;
            write(0x9000, &sample(&surfaces, words).unwrap());
            (Program { va: code.va + 0x4000, rsrc1: 1, rsrc2: 4, user: vec![ptr as u32, (ptr >> 32) as u32] }, second.code.len())
        } else {
            (Program { va: code.va + 0x2000, rsrc1: 1, rsrc2: 0, user: vec![] }, first.code.len())
        };
        let ctx = PreallocatedPieceContext { code_va: code.va, table_va: code.va + 0x8000, ring_va: ring.va,
            label_va: label.va, first_label: 1 + u32::from(reading) };
        let draw = PreallocatedPieceDraw { template: &template, target, es: &es_p, ps: &ps,
            es_bytes: (es.code.len() * 4) as u32, ps_bytes: (ps_bytes * 4) as u32 };
        let mut colours = [None; 8];
        colours[0] = reading.then_some(target);
        let bindings = BringupBindings {
            colours, target_mask: 15, shader_mask: 15, exports: 4, instances: 1, index: None, indirect: None, param_exports: 0,
            depth: Some(DepthTarget { z: Some(z), stencil: Some(z + stencil_offset), z_format: 3, width, height,
                control: if reading { 0x22 } else { 0x76 }, // EQUAL read-only after ALWAYS write
                stencil_control: 0, stencil_masks: [0; 2], bounds: [0, 1f32.to_bits()] }),
        };
        let (mut ib, seq) = encode_bringup_draw(ctx, draw, rings, &bindings).unwrap();
        let ticket = queue.submit(&mut ib, &[], 0).unwrap();
        assert!(queue.wait(ticket.seq, Duration::from_secs(5)).unwrap());
        assert!(dev.new_fault().is_none());
        assert_eq!(label.read_u64(0) as u32, seq);
        assert_eq!(rt.read_u64(0), if reading { 0x3800_3800_3800_3800 } else { 0 });
    }
}
