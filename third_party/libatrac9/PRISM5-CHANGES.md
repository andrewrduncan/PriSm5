# Local changes to LibAtrac9

- `decinit.c`: configuration data with a channel configuration index above 5 is refused
  (`ERR_BAD_CONFIG_DATA`). The index is a 3-bit field but `ChannelConfigs` has 6 entries:
  index 6 or 7 read past the table as a block layout and decoding wrote past the handle
  (Ratchet & Clank: Rift Apart's config `fe 7e 03 f0`, index 7, corrupted the host heap).
- `unpack.c`: a gradient end unit above 31 is refused (`Gradient` has 31 entries; 47 was let through).
- `utility.c`: `BitReverse32` with a bit count of 0 returns 0 (was a shift by 32), and
  `SignExtend32` shifts unsigned (left shift of a negative value).
