"""Run with python3 table_octet.py /path/to/libprism_aco.so."""
import ctypes as C
import sys


class Request(C.Structure):
    _fields_ = [(name, C.c_uint32) for name in
                ("abi", "gfx", "wave", "flags", "rsrc2", "reserved")] + [
        ("listing", C.c_char_p), ("length", C.c_size_t)]


class Result(C.Structure):
    _fields_ = [("code", C.POINTER(C.c_uint32)), ("dwords", C.c_size_t),
                ("vgprs", C.c_uint32), ("reserved", C.c_uint32), ("log", C.c_char_p)]


bridge = C.CDLL(sys.argv[1])
bridge.prism_aco_lift.argtypes = [C.POINTER(Request), C.POINTER(Result)]
bridge.prism_aco_free.argtypes = [C.POINTER(Result)]
assert bridge.prism_aco_abi_version() == 1


def lift(free_pair, masks, gfx=1200, wave=64, full=False):
    # Eight guest user SGPRs, then the table pointer. Name every other
    # pair except free_pair so only the instruction-local masks can fit a T#.
    lines = ["native_cs_image_table 8, 0"]
    for s in range(10, 106, 2):
        if s != free_pair:
            lines.append(f"s_mov_b64 s[{s}:{s+1}], 0")
    for mask in masks:
        lines.append("image_load v0, [v0, v1], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D "
                     f"unorm host_image_scratch:{mask:#x} host_image_table:0")
    if full:
        lines.append("v_mov_b32_e32 v255, 0")
    lines.append("s_endpgm")
    listing = ("\n".join(lines) + "\n").encode()
    req = Request(1, gfx, wave, 1, 16, 0, listing, len(listing))
    out = Result()
    status = bridge.prism_aco_lift(C.byref(req), C.byref(out))
    try:
        if 0 in masks and (gfx != 1200 or full):
            assert status and b"no dead scalar descriptor octet" in out.log, out.log
            return None
        assert status == 0 and out.dwords, out.log
        return out.vgprs
    finally:
        bridge.prism_aco_free(C.byref(out))


low, high = 1 << (32 // 4), 1 << (96 // 4)
# An empty mask requires a live resource save. Share the spare VGPR
# with the table pointer when there is no free SGPR pair.
assert lift(102, [0], gfx=1150) is None
assert lift(102, [0], full=True) is None
for wave in [32, 64]:
    assert lift(102, [0], wave=wave) == 3
    assert lift(None, [0, high, 0], wave=wave) == 3
assert lift(60, [high]) == 2
assert lift(102, [low | high]) == 2
assert lift(None, [high]) == 3
# s[102:103] overlaps s[96:103]. Save the pointer in v2 from entry,
# including when only a later instruction needs the overlapping octet.
assert lift(102, [high]) == 3
assert lift(102, [low, high]) == 3
