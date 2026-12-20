#[test]
fn short_elf_header_should_be_rejected() {
    assert!(recomp::image::Image::from_file(b"\x7fELF".to_vec()).is_err());
}

#[test]
fn load_segment_larger_than_memory_should_be_rejected() {
    let mut bytes = vec![0u8; 0x5000];
    bytes[..6].copy_from_slice(b"\x7fELF\x02\x01");
    bytes[0x10..0x12].copy_from_slice(&2u16.to_le_bytes());
    bytes[0x12..0x14].copy_from_slice(&62u16.to_le_bytes());
    bytes[0x20..0x28].copy_from_slice(&64u64.to_le_bytes());
    bytes[0x36..0x38].copy_from_slice(&56u16.to_le_bytes());
    bytes[0x38..0x3a].copy_from_slice(&1u16.to_le_bytes());
    let ph = &mut bytes[64..120];
    ph[..4].copy_from_slice(&1u32.to_le_bytes());
    ph[4..8].copy_from_slice(&5u32.to_le_bytes());
    ph[32..40].copy_from_slice(&0x5000u64.to_le_bytes());
    ph[40..48].copy_from_slice(&0x1000u64.to_le_bytes());
    ph[48..56].copy_from_slice(&0x4000u64.to_le_bytes());
    assert!(recomp::image::Image::from_file(bytes).is_err());
}
