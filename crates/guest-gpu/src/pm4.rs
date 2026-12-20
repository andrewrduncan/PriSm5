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
    pub fn decode(payload_words: u64, read: &dyn Fn(u64) -> u32) -> Self {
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

#[cfg(test)]
mod tests {
    use super::*;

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
