//! PM4 packet header fields, shared by the command walker and its planners.
//!
//! This extracts fields only. The caller still decides which packet types
//! it accepts, checks the available words and handles live command buffers.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PacketType {
    Type0,
    Type1,
    Type2,
    Type3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header(u32);

impl Header {
    #[inline]
    pub const fn new(word: u32) -> Self {
        Self(word)
    }

    #[inline]
    pub const fn packet_type(self) -> PacketType {
        match self.0 >> 30 {
            0 => PacketType::Type0,
            1 => PacketType::Type1,
            2 => PacketType::Type2,
            _ => PacketType::Type3,
        }
    }

    /// Raw count field: Type-3's all-ones count is a header-only NOP,
    /// whereas Type-0 uses the ordinary count even at that value.
    #[inline]
    pub const fn count_field(self) -> u32 {
        (self.0 >> 16) & 0x3fff
    }

    /// Type-3 opcode. The caller determines whether this field is meaningful.
    #[inline]
    pub const fn opcode(self) -> u32 {
        (self.0 >> 8) & 0xff
    }

    #[inline]
    pub const fn predicated(self) -> bool {
        self.0 & 1 != 0
    }

    /// What the word at the read pointer is, and how far the stream goes on after it.
    #[inline]
    pub const fn framing(self) -> Framing {
        match self.packet_type() {
            PacketType::Type3 if self.count_field() == 0x3fff => Framing::Filler,
            PacketType::Type3 => Framing::Packet { payload: self.count_field() as u64 + 1 },
            PacketType::Type2 => Framing::Filler,
            PacketType::Type0 => Framing::Registers { payload: self.count_field() as u64 + 1 },
            PacketType::Type1 => Framing::Bad,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Framing {
    /// One word that does nothing: a type-2 packet, or a type-3 header of the all-ones count.
    Filler,
    /// A type-3 packet with this many words after its header.
    Packet { payload: u64 },
    /// A type-0 packet (register writes, which no title's streams should have).
    Registers { payload: u64 },
    /// A type-1 header: not a command stream.
    Bad,
}

/// DISPATCH_INDIRECT's argument location. The graphics ring uses a byte
/// offset from its SET_BASE register; the compute queue form carries a VA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DispatchIndirectAddress {
    Offset(u32),
    Absolute(u64),
}

impl DispatchIndirectAddress {
    /// Extract only the address words. A planner can inspect the memory range
    /// without reading the initiator or the indirect argument contents.
    #[inline]
    pub fn decode(payload_words: u64, read: impl Fn(u64) -> u32) -> Self {
        if payload_words >= 3 {
            Self::Absolute(u64::from(read(0)) | (u64::from(read(1)) << 32))
        } else {
            Self::Offset(read(0))
        }
    }

    #[inline]
    pub fn resolve(self, base: u64) -> u64 {
        match self {
            Self::Offset(offset) => base + u64::from(offset),
            Self::Absolute(address) => address,
        }
    }

    #[inline]
    pub const fn initiator_index(self) -> u64 {
        match self {
            Self::Offset(_) => 1,
            Self::Absolute(_) => 2,
        }
    }
}

/// Direct draw arguments in guest address units. A nonindexed draw has no
/// index range. Indexed forms resolve their base and element width from the
/// guest register state supplied by the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectDraw {
    pub count: u32,
    pub index: Option<(u64, u32)>,
}

impl DirectDraw {
    #[inline]
    pub fn auto(read: impl Fn(u64) -> u32) -> Self {
        Self { count: read(0), index: None }
    }

    #[inline]
    pub fn indexed(read: impl Fn(u64) -> u32, index_size: u32) -> Self {
        let count = read(3);
        let base = u64::from(read(1)) | (u64::from(read(2)) << 32);
        Self { count, index: Some((base, index_size)) }
    }

    #[inline]
    pub fn offset(read: impl Fn(u64) -> u32, index_base: u64, index_size: u32) -> Self {
        let count = read(2);
        let base = index_base + u64::from(read(1)) * u64::from(index_size);
        Self { count, index: Some((base, index_size)) }
    }
}

/// WAIT_REG_MEM and WAIT_REG_MEM64 share their address/control words;
/// the comparison words have different widths. Keeping extraction in two
/// steps lets a planner reject an address without touching later live words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaitAddress {
    pub control: u32,
    pub address: u64,
    pub wide: bool,
}

impl WaitAddress {
    #[inline]
    pub fn decode(wide: bool, read: impl Fn(u64) -> u32) -> Self {
        Self {
            control: read(0),
            address: u64::from(read(1)) | (u64::from(read(2)) << 32),
            wide,
        }
    }

    #[inline]
    pub const fn compares_memory(self) -> bool {
        (self.control >> 4) & 3 == 1
    }

    #[inline]
    pub fn comparison(self, read: impl Fn(u64) -> u32) -> WaitComparison {
        WaitComparison::decode(self.wide, self.control, read)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaitComparison {
    pub function: u32,
    pub reference: u64,
    pub mask: u64,
}

impl WaitComparison {
    #[inline]
    pub fn decode(wide: bool, control: u32, read: impl Fn(u64) -> u32) -> Self {
        let (reference, mask) = if wide {
            (
                u64::from(read(3)) | (u64::from(read(4)) << 32),
                u64::from(read(5)) | (u64::from(read(6)) << 32),
            )
        } else {
            (u64::from(read(3)), u64::from(read(4)))
        };
        Self { function: control & 7, reference, mask }
    }

    #[inline]
    pub fn satisfied(self, value: u64) -> bool {
        compare(self.function, value & self.mask, self.reference & self.mask)
    }
}

/// PM4's common comparison function encoding, including reserved function 7
/// which the existing command processor treats as never satisfied.
#[inline]
pub const fn compare(function: u32, value: u64, reference: u64) -> bool {
    match function & 7 {
        0 => true,
        1 => value < reference,
        2 => value <= reference,
        3 => value == reference,
        4 => value != reference,
        5 => value >= reference,
        6 => value > reference,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn framing_tells_packets_from_fillers() {
        let f = |w: u32| Header::new(w).framing();
        assert_eq!(f(3 << 30 | 4 << 16), Framing::Packet { payload: 5 });
        assert_eq!(f(3 << 30 | 0x3ffe << 16), Framing::Packet { payload: 0x3fff });
        assert_eq!(f(3 << 30 | 0x3fff << 16), Framing::Filler);
        assert_eq!(f(2 << 30 | 7 << 16), Framing::Filler);
        assert_eq!(f(0x3fff << 16), Framing::Registers { payload: 0x4000 }, "type 0 has no all-ones form");
        assert_eq!(f(1 << 30), Framing::Bad);
    }

    #[test]
    fn waits_decode_width_and_mask_in_two_steps() {
        let words = [0x13, 0x1020_3040, 0x50, 0x89ab_cdef, 0x1234_5678, 0xffff_0000, 0xffff_ffff];
        let address = WaitAddress::decode(true, &|i| {
            assert!(i < 3);
            words[i as usize]
        });
        assert_eq!(address.address, 0x50_1020_3040);
        assert!(address.compares_memory());
        let comparison = address.comparison(&|i| {
            assert!((3..=6).contains(&i));
            words[i as usize]
        });
        assert_eq!(comparison.reference, 0x1234_5678_89ab_cdef);
        assert_eq!(comparison.mask, 0xffff_ffff_ffff_0000);
        assert!(comparison.satisfied(0x1234_5678_89ab_0000));
        assert!(!comparison.satisfied(0x1234_5678_ffff_0000));

        let narrow = WaitComparison::decode(false, 3, &|i| {
            assert!(i == 3 || i == 4);
            words[i as usize]
        });
        assert_eq!(narrow.reference, 0x89ab_cdef);
        assert_eq!(narrow.mask, 0x1234_5678);
    }

    #[test]
    fn direct_draw_forms_keep_guest_address_and_element_units() {
        let words = [20, 0x1234_5678, 0x9abc_def0, 6];
        let auto = DirectDraw::auto(&|i| {
            assert_eq!(i, 0);
            words[0]
        });
        assert_eq!(auto, DirectDraw { count: 20, index: None });
        let read = |i| words[i as usize];
        assert_eq!(DirectDraw::indexed(&read, 2), DirectDraw {
            count: 6, index: Some((0x9abc_def0_1234_5678, 2))
        });
        assert_eq!(DirectDraw::offset(&|i| [0, 3, 5][i as usize], 0x1000, 4),
            DirectDraw { count: 5, index: Some((0x100c, 4)) });
    }

    #[test]
    fn dispatch_indirect_forms_read_only_address_words() {
        let words = [0x1234_5678, 0x9abc_def0, 0x8000];
        let absolute = DispatchIndirectAddress::decode(3, &|i| {
            assert!(i < 2);
            words[i as usize]
        });
        assert_eq!(absolute.resolve(0x1000), 0x9abc_def0_1234_5678);
        assert_eq!(absolute.initiator_index(), 2);

        let offset = DispatchIndirectAddress::decode(2, &|i| {
            assert_eq!(i, 0);
            words[0]
        });
        assert_eq!(offset.resolve(0x1_0000_0000), 0x1_1234_5678);
        assert_eq!(offset.initiator_index(), 1);
    }

    #[test]
    fn fields_are_independent() {
        for (bits, kind) in [
            (0, PacketType::Type0),
            (1, PacketType::Type1),
            (2, PacketType::Type2),
            (3, PacketType::Type3),
        ] {
            for count in [0, 1, 0x3ffe, 0x3fff] {
                for opcode in [0, 0x10, 0xff] {
                    for predicated in [false, true] {
                        let header = Header::new(
                            bits << 30 | count << 16 | opcode << 8 | u32::from(predicated),
                        );
                        assert_eq!(header.packet_type(), kind);
                        assert_eq!(header.count_field(), count);
                        assert_eq!(header.opcode(), opcode);
                        assert_eq!(header.predicated(), predicated);
                    }
                }
            }
        }
    }
}
