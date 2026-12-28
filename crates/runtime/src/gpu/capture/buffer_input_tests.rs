use crate::gpu::resident;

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
}

#[test]
#[ignore = "requires a Vulkan GPU with sparse buffers; run alone under the GPU lock"]
fn an_unmapped_tail_does_not_hide_the_verified_input_prefix() {
    crate::hle::kernel::time::init();
    crate::mem::reserve_guest_range().unwrap();
    crate::gpu::vk::init().unwrap();
    resident::make_mirror_once(&|s| eprintln!("{s}")).unwrap();
    let base = resident::MIRROR_BASE + 0x0500_0000;
    let page = crate::mem::PAGE;
    let declared = 2 * page;
    let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE
        | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
    crate::mem::MEM.lock().map(base, page, crate::mem::VmaKind::Internal, prot, 0, 0, "capture prefix card").unwrap();
    assert!(crate::gpu::cp::guest_readable(base, page));
    assert!(!crate::gpu::cp::guest_readable(base, declared), "the tail really is unmapped");
    let guest: Vec<u8> = (0..page).map(|i| (i.wrapping_mul(3).wrapping_add(7) & 255) as u8).collect();
    let card: Vec<u8> = (0..declared).map(|i| (i.wrapping_mul(5).wrapping_add(19) & 255) as u8).collect();
    unsafe { std::ptr::copy_nonoverlapping(guest.as_ptr(), ::platform::guestspace::host(base) as *mut u8, page as usize) };
    resident::upload_now(base, &card).unwrap();
    assert_eq!(resident::readback_now(base, declared).unwrap(), card, "card setup control");
    assert_eq!(super::input_buffer_bytes(base, page, false).unwrap(), guest, "guest setup control");
    let saved = super::input_buffer_len(base, declared);
    eprintln!("declared {declared}, mapped prefix {page}, selected {saved:?}");
    assert_eq!(saved, Some(page), "an unmapped tail must not suppress a readable prefix");
    assert_eq!(super::input_buffer_len(base, page), Some(page), "whole readable view control");
    assert_eq!(super::input_buffer_len(base + 3, declared), Some(page - 3), "byte-exact prefix from an unaligned start");
    assert_eq!(super::input_buffer_len(base + page, page), None, "unreadable first byte");
    assert_eq!(super::input_buffer_len(base, 0), None);
    assert_eq!(super::input_buffer_len(base, (128 << 20) + 1), None, "the size cap stays");
    let dir = std::env::temp_dir().join(format!("capture-prefix-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for mirrored in [false, true] {
        let name = if mirrored { "mirror.bin" } else { "guest.bin" };
        let note = super::write_input_buffer(&dir, name, base, declared, page, mirrored).unwrap();
        assert!(note.contains(&format!("declared {declared} saved {page} bytes")), "{note}");
        let bytes = std::fs::read(dir.join(name)).unwrap();
        assert_eq!(bytes, if mirrored { card[..page as usize].to_vec() } else { guest.clone() });
        if mirrored { assert_eq!(std::fs::read(dir.join("mirror_guest.bin")).unwrap(), guest); }
        eprintln!("source {}, {note}", if mirrored { "fe2 mirror" } else { "guest memory" });
    }
    // The second range has guest data but no card backing: a failed mirror
    // read must not turn that guest data into the selected mirror file.
    let unbacked = base + 0x0200_0000;
    crate::mem::MEM.lock().map(unbacked, page, crate::mem::VmaKind::Internal, prot, 0, 0, "capture unbacked card").unwrap();
    assert!(!resident::backed_now(unbacked, page));
    assert!(super::write_input_buffer(&dir, "refused.bin", unbacked, page, page, true).is_err());
    assert!(!dir.join("refused.bin").exists(), "no silent guest fallback");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "requires a Vulkan context and private guest mapping; run alone under the GPU lock"]
fn one_program_input_capture_can_disable_the_global_pixel_watch() {
    crate::hle::kernel::time::init();
    crate::mem::reserve_guest_range().unwrap();
    crate::gpu::vk::init().unwrap();
    let base = resident::MIRROR_BASE + 0x0800_0000;
    let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE
        | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
    crate::mem::MEM.lock().map(base, crate::mem::PAGE, crate::mem::VmaKind::Internal, prot, 0, 0, "capture selector card").unwrap();
    let first = [0xBF80_0000u32, 0xBF81_0000];
    let other = [0xBF80_0000u32, 0xBF80_0000, 0xBF81_0000];
    unsafe {
        std::ptr::copy_nonoverlapping(first.as_ptr(), ::platform::guestspace::host(base) as *mut u32, first.len());
        std::ptr::copy_nonoverlapping(other.as_ptr(), ::platform::guestspace::host(base + 0x100) as *mut u32, other.len());
    }
    super::test_begin(920, 750);
    assert!(super::watching());
    // The existing `capture inputs=#<code> pixel=off` control path uses these setters.
    super::set_input_dumps(&format!("#{:016x}", crate::gpu::shaders::hash_words(&first)));
    super::set_watch_pixel(None);
    let selected = super::wants_inputs(base);
    let excluded = !super::wants_inputs(base + 0x100);
    let global_watch_off = !super::watching();
    super::test_end();
    assert!(selected && excluded && global_watch_off, "one selected program, no global pixel watch");
}
