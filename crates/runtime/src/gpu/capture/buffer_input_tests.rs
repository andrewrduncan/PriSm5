use crate::gpu::{hal, resident};

#[test]
#[ignore = "requires a Vulkan GPU with sparse buffers; run alone under the GPU lock"]
fn a_mirrored_input_is_read_from_the_card_beside_its_guest_bytes() {
    crate::hle::kernel::time::init();
    crate::mem::reserve_guest_range().unwrap();
    crate::gpu::vk::init().unwrap();
    resident::make_mirror_once(&|s| eprintln!("{s}")).unwrap();
    let base = resident::MIRROR_BASE + 0x0400_0000;
    let n = crate::mem::PAGE;
    assert!(resident::holds_range(base, n));
    let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE
        | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
    crate::mem::MEM.lock().map(base, n, crate::mem::VmaKind::Internal, prot, 0, 0, "capture buffer source card").unwrap();
    let guest: Vec<u8> = (0..n).map(|i| (i.wrapping_mul(3).wrapping_add(7) & 255) as u8).collect();
    let card: Vec<u8> = (0..n).map(|i| (i.wrapping_mul(5).wrapping_add(19) & 255) as u8).collect();
    unsafe { std::ptr::copy_nonoverlapping(guest.as_ptr(), ::platform::guestspace::host(base) as *mut u8, n as usize) };
    resident::upload_now(base, &card).unwrap();
    assert!(resident::backed_now(base, n));
    assert_eq!(resident::readback_now(base, n).unwrap(), card, "card setup control");
    assert_eq!(super::input_buffer_bytes(base, n, false).unwrap(), guest, "unmirrored input control");
    let read = super::input_buffer_bytes(base, n, true).unwrap();
    eprintln!("guest {:02x?}; card {:02x?}; selected {:02x?}", &guest[..8], &card[..8], &read[..8]);
    assert_eq!(read, card, "a mirrored input must not substitute guest memory");
    assert_eq!(super::input_buffer_bytes(base, n, false).unwrap(), guest, "readback must not overwrite guest memory");
    // The buffers and mirror are private to this one test process.
    let _ = hal::ctx();
}
