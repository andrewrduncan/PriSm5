use super::super::*;
use crate::gpu::{exec, native_gfx, vk};
use backend_amd::pm4::{
    gfx::{GFX12_RING_BYTES, attr_ring_descriptor},
    gfx12_state::{
        ColorLayout, ColorTarget, PreallocatedPieceContext, PreallocatedPieceDraw,
        encode_preallocated_piece, prepare_preallocated_draw,
    },
    reemit::{self, Program},
};
use backend_amd::queue::{Engine, GpuBuf, ImportedBuf, ImportedSyncobj, Queue};
use backend_amd::sync::QueueId;
use std::{
    os::fd::{AsRawFd, FromRawFd, OwnedFd},
    time::{Duration, Instant},
};

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 540;
const BYTES: usize = WIDTH as usize * HEIGHT as usize * 8;
const PIXEL_PAIR: usize = 2176;
const PRODUCER_CLEAR: [u8; 8] = [0, 60, 0, 64, 0, 66, 0, 68];
const CONSUMER_CLEAR: [u8; 8] = [0, 68, 0, 66, 0, 64, 0, 60];
const CONSUMER_PIXEL: [u8; 8] = [0, 0, 0, 0, 0, 66, 0, 68];

fn retry_dry_lookup<T>(mut lookup: impl FnMut() -> Result<T, NativeImageAdmissionError>) -> T {
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        match lookup() {
            Ok(value) => return value,
            Err(NativeImageAdmissionError::Refused("image cache busy"))
                if Instant::now() < deadline =>
            {
                std::thread::sleep(Duration::from_micros(100));
            }
            Err(error) => panic!("fixture dry lookup: {error:?}"),
        }
    }
}

// GFX12 wave64. Read exactly two adjacent RGBA16F texels via the linear
// image's byte view. Export RG from texel 0 and BA from texel 1 unchanged.
const CONSUMER: [u32; 9] = [
    0xf4024200, 0xf8000000, // s_buffer_load_b128 s[8:11], s[0:3], 0
    0xbfc70000, // s_wait_kmcnt 0
    0x7e020208, // v_mov_b32 v1, s8
    0x7e00020b, // v_mov_b32 v0, s11
    0xbf870001, // s_delay_alu instid0(VALU_DEP_1)
    0xf8000803, 0x00000001, // export mrt0 v1, v0, off, off done
    0xbfb00000, // s_endpgm
];

#[test]
#[ignore = "GPU: exact gfx1201, DS_SECTIONS=1 DS_NATIVE_VM=1 DS_IMAGE_EXPORT=1; requires both rig locks"]
fn gfx1201_leased_dependent_piece() {
    let load = |name| std::fs::read(std::env::var(name).expect("pinned fixture input")).unwrap();
    let es = load("DES8917_ES");
    let ps = load("DES8917_PS");
    let stock = load("DES8917_REF");
    assert_eq!((es.len(), ps.len(), stock.len()), (280, 412, BYTES));
    assert_eq!(stock[PIXEL_PAIR..PIXEL_PAIR + 8], [0; 8]);
    assert_eq!(stock[PIXEL_PAIR + 8..PIXEL_PAIR + 16], PRODUCER_CLEAR);

    crate::mem::reserve_guest_range().unwrap();
    super::prepare();
    let producer = Surface {
        base: crate::mem::GUEST_BASE + 0x100_0000,
        format: hal::Format::R16G16B16A16_SFLOAT,
        width: WIDTH,
        height: HEIGHT,
        layers: 1,
        levels: 1,
        ty3d: false,
        mip: 0,
        slice: 0,
        stencil_base: 0,
        planes: [None; 2],
        meta: 0,
        meta_extent: None,
        cmask: false,
        clear: [0; 2],
    };
    let consumer = Surface {
        base: producer.base + 0x100_0000,
        ..producer
    };
    let mut texture = Tsharp::decode(&[0; 8]);
    texture.base = producer.base;
    texture.format = 71;
    texture.ty = 9;
    texture.width = WIDTH;
    texture.height = HEIGHT;
    texture.depth = 1;
    texture.dst_sel = 0xfac;

    // Match the physically qualified draw's vertex and constant descriptors.
    // Use their entire declared guest ranges, even though this primitive reads less.
    let vertex = [(0x4c7f642a0, 3072 * 12), (0x4c7f642f0, 3072 * 4)];
    let scalar = (0x30ec7ff90, 16);
    let inputs = [vertex[0], vertex[1], scalar];
    let view_span = guest_size(&texture).unwrap();
    let mapped_image_span = view_span.next_multiple_of(crate::mem::PAGE);
    let prot = crate::mem::PROT_CPU_READ
        | crate::mem::PROT_CPU_WRITE
        | crate::mem::PROT_GPU_READ
        | crate::mem::PROT_GPU_WRITE;
    for (base, span) in [
        (producer.base, mapped_image_span),
        (consumer.base, mapped_image_span),
        (vertex[0].0 & !0xffff, 0x10000),
        (scalar.0 & !0xffff, 0x10000),
    ] {
        crate::mem::MEM
            .lock()
            .map(
                base,
                span,
                crate::mem::VmaKind::Flexible,
                prot,
                0,
                0,
                "GFX12 piece fixture",
            )
            .unwrap();
    }
    for ((va, span), hex) in inputs.into_iter().zip(super::DES8917_INPUTS) {
        let bytes = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect::<Vec<_>>();
        assert!(bytes.len() as u64 <= span);
        // SAFETY: the fixture owns and has just mapped every input span.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), va as *mut u8, bytes.len());
        }
    }
    let (dev, vm) = crate::native_vm::fixture_device_and_vm();
    assert_eq!(dev.info.device_id, 0x7550);

    let target_a = prepare_native_colour_target(&producer, view_span).unwrap();
    let target_b = prepare_native_colour_target(&consumer, view_span).unwrap();
    for (target, colour) in [
        (target_a, [1.0, 2.0, 3.0, 4.0]),
        (target_b, [4.0, 3.0, 2.0, 1.0]),
    ] {
        native_colour_transaction(target, Instant::now() + Duration::from_secs(2), |access| {
            access.fill(colour)
        })
        .unwrap();
    }
    with(|im| {
        im.view_full(&texture, false, 0, Some(hal::ViewDim::D2), None)
            .unwrap();
        im.reap(0, 0);
    });
    flush_uploads();
    let sample = retry_dry_lookup(|| prepare_native_sample_dry(&texture, Some(hal::ViewDim::D2)));
    let expected_image_range = [(producer.base, view_span)];
    let sample_ranges: Vec<_> = sample.guest_ranges().collect();
    assert_eq!(sample_ranges, expected_image_range);
    let a = retry_dry_lookup(|| prepare_native_colour_target_dry(&producer, view_span));
    let b = retry_dry_lookup(|| prepare_native_colour_target_dry(&consumer, view_span));
    assert_eq!(a.image_use().guest_ranges, expected_image_range);
    assert_eq!(
        (a.key, a.id, a.generation, a.unsequenced),
        (sample.key, sample.id, sample.generation, sample.unsequenced)
    );
    let requests = [
        NativePieceDrawImages {
            colors: std::slice::from_ref(&a),
            samples: &[],
            storage: &[],
            depth: None,
            reads: &inputs,
            writes: &[],
        },
        NativePieceDrawImages {
            colors: std::slice::from_ref(&b),
            samples: std::slice::from_ref(&sample),
            storage: &[],
            depth: None,
            reads: &vertex,
            writes: &[],
        },
    ];
    // The isolated test owns the recorder. Keep mapping exclusion through BO
    // selection, Vulkan release, native submit and receipt registration.
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut mapping;
    let mut lease = loop {
        mapping = crate::mem::mapping_read_for(deadline.saturating_duration_since(Instant::now()))
            .expect("fixture mapping exclusion");
        let point = exec::next_seq().saturating_sub(1);
        match prepare_native_piece_lease(&requests, &mapping, point) {
            Ok(lease) => break lease,
            Err("image cache busy") if Instant::now() < deadline => {}
            Err(error) => panic!("fixture piece lease: {error}"),
        };
        drop(mapping);
        std::thread::sleep(Duration::from_micros(100));
    };
    let [first, second] = lease.draws() else {
        unreachable!()
    };
    let backing_a = &first.colors[0].backing;
    let backing_b = &second.colors[0].backing;
    let sampled = &second.sampled_backings[second.sampled_views[0].backing];
    assert_eq!(lease.data.as_ref().unwrap().ranges.len(), 2);
    assert_eq!(sampled.id, backing_a.id);
    assert_ne!(backing_a.id, backing_b.id);
    assert_eq!(sampled.modifier, Some(0));
    assert_eq!(sampled.size, BYTES as u64);
    let import = |backing: &vk::image_export::Backing| {
        assert_eq!(backing.modifier(), Some(0));
        assert_eq!(
            (backing.offset, backing.row_pitch, backing.size),
            (0, u64::from(WIDTH) * 8, BYTES as u64)
        );
        // A colour target accepts the device's high VA, but the producer also
        // appears in the consumer's V#, which has a 48-bit address field.
        let bo = ImportedBuf::import_32bit(dev, backing.fd.as_raw_fd()).unwrap();
        assert!(bo.size >= backing.size);
        assert!(bo.va.checked_add(bo.size).is_some_and(|end| end <= 1 << 32));
        bo
    };
    let bo_a = import(backing_a);
    let bo_b = import(backing_b);
    assert_ne!(bo_a.kms, bo_b.kms);
    let access = vm
        .prepare_access_bo_list(&inputs, &[bo_a.kms, bo_b.kms], false)
        .unwrap();

    let code = GpuBuf::new(dev, 64 << 10, true, false).unwrap();
    let ring = GpuBuf::new(dev, GFX12_RING_BYTES, false, false).unwrap();
    let label = GpuBuf::new(dev, 64 << 10, false, false).unwrap();
    let consumer_code = CONSUMER.map(u32::to_le_bytes).concat();
    for (offset, bytes) in [
        (0, &es),
        (0x2000, &ps),
        (0x4000, &es),
        (0x6000, &consumer_code),
    ] {
        code.write(offset, bytes);
        code.write(offset + bytes.len() as u64, &[0, 0, 0x9f, 0xbf].repeat(64));
    }
    let mut ring_desc = attr_ring_descriptor(ring.va, 0xa80000);
    code.write(0x80a0, &ring_desc.map(u32::to_le_bytes).concat());
    ring_desc[1] |= 16 << 16;
    let es_a = Program {
        va: code.va,
        rsrc1: 0x622c0083,
        rsrc2: 0x30018,
        user: [
            3354804896, 786436, 3072, 304044, 3354804976, 262148, 3072, 233388,
        ]
        .into_iter()
        .chain(ring_desc)
        .collect(),
    };
    let es_b = Program {
        va: code.va + 0x4000,
        ..es_a.clone()
    };
    let ps_a = Program {
        va: code.va + 0x2000,
        rsrc1: 0x022c0001,
        rsrc2: 8,
        user: vec![247988112, 1048579, 1, 319404],
    };
    let pair_va = bo_a.va + PIXEL_PAIR as u64;
    assert!(PIXEL_PAIR + 16 <= BYTES && pair_va >> 48 == 0);
    let ps_b = Program {
        va: code.va + 0x6000,
        rsrc1: ps_a.rsrc1,
        rsrc2: ps_a.rsrc2,
        user: vec![pair_va as u32, (pair_va >> 32) as u32, 16, 0x14000],
    };
    let guest = reemit::parse_regset(
        include_str!("../../../../../backend-amd/tests/data/des-2809-regset15.txt"),
        15,
    )
    .unwrap();
    let target_a = ColorTarget {
        va: bo_a.va,
        width: WIDTH,
        height: HEIGHT,
        layout: ColorLayout::Linear,
    };
    let target_b = ColorTarget {
        va: bo_b.va,
        ..target_a
    };
    let template = prepare_preallocated_draw(&guest, target_a, 6).unwrap();
    let context = PreallocatedPieceContext {
        code_va: code.va,
        table_va: code.va + 0x8000,
        ring_va: ring.va,
        label_va: label.va,
        first_label: 1,
    };
    let draws = [
        PreallocatedPieceDraw {
            template: &template,
            target: target_a,
            es: &es_a,
            ps: &ps_a,
            es_bytes: es.len() as u32,
            ps_bytes: ps.len() as u32,
        },
        PreallocatedPieceDraw {
            template: &template,
            target: target_b,
            es: &es_b,
            ps: &ps_b,
            es_bytes: es.len() as u32,
            ps_bytes: consumer_code.len() as u32,
        },
    ];
    let (mut ib, end_label) = encode_preallocated_piece(context, &draws).unwrap();
    let mut queue = Queue::new(dev, QueueId(0), Engine::Gfx).unwrap();
    // SAFETY: export_fd returns a new descriptor owned by this caller.
    let timeline_fd = unsafe { OwnedFd::from_raw_fd(queue.handle().export_fd().unwrap()) };
    let (ready, release_point) = lease.release().unwrap();
    let sync = ImportedSyncobj::import(dev, ready.as_raw_fd()).unwrap();
    let gpu_ticket = vm
        .with_prepared_access_bo_list(
            &access,
            || {},
            |list| queue.submit(&mut ib, &[(sync.handle, release_point)], list),
        )
        .unwrap();
    let receipt =
        native_gfx::queue_piece_receipt(lease, gpu_ticket.seq, timeline_fd, true).unwrap();
    let lookup_gen = LOOKUP_GEN.load(std::sync::atomic::Ordering::Acquire);
    for (base, span) in [
        (producer.base, view_span),
        (consumer.base, view_span),
        inputs[0],
        inputs[2],
    ] {
        assert_eq!(
            pending_image_mapping_tickets(base, span).tickets(),
            &[receipt]
        );
    }
    drop(mapping);
    assert_eq!(
        native_gfx::wait_piece_receipt(receipt.seq, Duration::from_secs(2)),
        gpu_backend::WaitResult::Complete
    );
    // The encoder signals 32-bit EOP labels, leaving each high dword alone.
    assert_eq!(label.read_u64(0) as u32, end_label);
    assert_eq!(label.read_u64(8) as u32, 1);
    assert!(dev.new_fault().is_none());
    for (base, span) in [
        (producer.base, view_span),
        (consumer.base, view_span),
        inputs[0],
        inputs[2],
    ] {
        assert!(
            pending_image_mapping_tickets(base, span)
                .tickets()
                .is_empty()
        );
    }

    let actual_a = retry_dry_lookup(|| prepare_native_colour_target_dry(&producer, view_span));
    let actual_b = retry_dry_lookup(|| prepare_native_colour_target_dry(&consumer, view_span));
    assert_eq!(
        LOOKUP_GEN.load(std::sync::atomic::Ordering::Acquire),
        lookup_gen + 2
    );
    assert_eq!((actual_a.id, actual_a.generation), (a.id, a.generation));
    assert_eq!((actual_b.id, actual_b.generation), (b.id, b.generation));
    with(|im| {
        for target in [actual_a, actual_b] {
            assert!(im.map[&target.key].used.last_drawn().is_some());
        }
    });
    // Independent stock coverage defines every pixel, with the expected raw
    // halfwords in the consumer from the two independently known source texels.
    let expected_b: Vec<u8> = stock
        .chunks_exact(8)
        .flat_map(|pixel| match pixel {
            [0, 0, 0, 0, 0, 0, 0, 0] => CONSUMER_PIXEL,
            pixel if pixel == PRODUCER_CLEAR => CONSUMER_CLEAR,
            _ => panic!("unexpected stock pixel {pixel:?}"),
        })
        .collect();
    for (name, target, expected) in [
        ("producer", actual_a, stock),
        ("consumer", actual_b, expected_b),
    ] {
        let actual =
            native_colour_transaction(target, Instant::now() + Duration::from_secs(2), |access| {
                access.snapshot()
            })
            .unwrap();
        assert_eq!(actual.len(), expected.len());
        let differences = actual
            .iter()
            .zip(expected)
            .filter(|(actual, expected)| **actual != *expected)
            .count();
        eprintln!("leased gfx1201 {name}: {differences}/{BYTES} typed bytes differ");
        assert_eq!(differences, 0);
    }
    eprintln!(
        "leased gfx1201: one IB, producer backing {}, consumer backing {}, two draw labels and graphics receipt {}",
        a.id, b.id, receipt.seq
    );
}
