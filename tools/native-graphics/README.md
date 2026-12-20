# native-graphics tools

- `gen_regmap.py`: guest gfx10.3 -> host register map (`crates/backend-amd/src/pm4/regmap/*.rs`), optionally
  marking the registers in DS_CAPTURE_REGS register sets.
- `tri.c`: headless RADV reference renders for the backend-amd graphics tests.
  - Build: `glslangValidator -V --vn <name>_<stage> <file> -o <name>_<stage>.h` for tri.vert, const.frag,
    interp.frag, coord.frag; then `gcc -O1 -o tri tri.c -ldl`.
  - `tri <const|interp> out.raw [W H f16]`: linear target, for the byte-exact references; run with
    `RADV_DEBUG=dumpibs,noibchaining` for the register state (and `RADV_PERFTEST=nggc` for culling NGG).
  - `tri coord out.raw W H`: RG32_UINT optimal-tiled image holding each pixel's (x, y), as raw memory: the host's
    swizzle layout (run with `RADV_DEBUG=nodcc`; the dump names the COLOR_SW_MODE). The runtime test
    `gpu::tiling::tests::host_mode27_probe` compares it with the guest layout.
