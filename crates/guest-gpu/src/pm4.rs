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

#[cfg(test)]
mod tests {
    use super::*;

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
