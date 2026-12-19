# Running titles' x86-64 code natively on Apple Silicon

Status: design draft and first measurements (2026-12-18), branch `recomp`. Only the analysis
tool (`crates/recomp`, `recomp inventory`) exists.

## Why

On macOS the whole of PriSm5 is an x86-64 process under Rosetta: the title's code runs where it
was compiled for, and the runtime (HLE, the command processor, the shader translator, the
renderer's CPU side) shares that process, so it is x86 code too. Two reasons to change that:

- **Rosetta is going.** Apple keeps it whole through macOS 27 (this Mac's release). From
  macOS 28 only "certain older, unmaintained games that rely on Intel-based frameworks" keep it.
  Without an x86 translator of our own, PriSm5 stops running on Macs.
- **Rosetta is the Mac's frame-rate wall.** Demon's Souls' GPU command recording costs ~1.55x
  under Rosetta what it costs native (2026-12-13), and it is the critical path (~22 ms of a
  ~29 ms frame at 720p). A native runtime takes that tax off all of our own code.

The plan: build the runtime as native arm64 and translate the title's x86-64 code to arm64
ourselves, ahead of time per title, with a run-time fallback for code that analysis misses. The
translator is generic: it works on any title's modules; Demon's Souls is the first test case,
not a special case. Translations are made on the player's machine from their own copy and kept
there; they are never distributed.

## What a title's code holds (`recomp inventory`)

Demon's Souls (PPSA01342), measured 2026-12-18:

| | eboot.bin | libc.prx | libSceNpCppWebApi.prx |
|---|---|---|---|
| Code segment | 30.5 MiB | 1.1 MiB | 4.3 MiB |
| Functions (from `.eh_frame`) | 130,886 (96.4% of the segment; the rest is padding and PLT) | 5,020 | 45,382 |
| Instructions | 7.33 M (0 undecodable) | 0.30 M | 1.19 M |
| Direct calls | 442 k; 66 k to 842 starts outside `.eh_frame` (the PLT) | 15 k | 114 k |
| Indirect calls | 70 k through memory (vtables), 11 k through registers | 3.3 k | 8.3 k |
| Indirect jumps | 6.5 k, ~1.5 k of them jump tables | 181, all tables | 197 |
| Atomics | 15.5 k `lock`, 1.8 k `xchg`, 2.1 k fences | 202 | 8 |
| 256-bit (ymm) | 1.2% of instructions | 0.95% | 0.11% |
| x87 | 6 | 5,206 (long double) | 0 |
| `fs` (TLS) | 4,544 | 164 | 0 |
| `syscall` | 0 | 0 | 0 |

Decoding and counting all of `eboot.bin` takes 0.84 s natively. Most instructions are VEX-encoded
128-bit; AVX2 and FMA are a few percent; x87 lives in libc's long-double functions.

## Constraints found

### Guest memory cannot sit where it does today

A native arm64 process on macOS 27 has its low address space taken before `main`: the shared
cache region from 6 GiB to 64 GiB and a no-access reservation from 64 GiB to 448 GiB, plus the
allocator's two ~12 GiB reservations around 460-500 GiB. PriSm5's guest range starts at 12 GiB
(`mem::GUEST_BASE`), the main module at 32 GiB (`mem::MODULE_BASE`). Fixed mappings there fail;
fixed mappings from 1 TiB up (`0x100_0000_0000`, `0x1000_0000_0000`, `0x4000_0000_0000`, 8 TiB
each) succeed.

**Decision:** in the native build the guest range moves up (for example to 1 TiB-9 TiB) and stays
identity-mapped: a guest pointer is a host pointer, so the HLE code that reads and writes guest
memory keeps working unchanged, and translated code accesses memory with no added base. Modules
are relocated by the loader already, and the title's other addresses come from our `mmap`. The
risk is a title that packs pointers into fewer than ~44 bits; that is checked when Demon's Souls
first runs natively, and a base-offset scheme is the fallback.

### No hardware x86 memory ordering for us

Apple Silicon has an x86 (TSO) memory-ordering mode, and Rosetta turns it on for its processes.
There is no public way for another app to turn it on; the only route found is a kernel extension
(TSOEnabler), which needs SIP off. Not shippable.

**Decision:** order memory in software. Measured on the M4 Max (a store-heavy loop):

| Every load / every store | Time |
|---|---|
| `ldr` / `str` (no ordering) | 1.00x |
| `ldapr` / `str` (loads ordered) | ~1.00x |
| `ldapr` / `stlr` (x86's order) | ~1.45-1.55x |
| `ldar` / `stlr` | ~1.50x |

Ordered loads are free; ordered stores cost. x86's order is kept by `ldapr` for loads and `stlr`
for stores, with plain accesses for the stack (`rsp`/`rbp`-relative: pushes, spills, locals,
which no other thread reads), as FEX-Emu does. That is correct by construction. Relaxing stores
further (only in functions that synchronise) is a later, measured optimisation.

## The translator

### Back end: our own arm64 emitter, not C or Cranelift

Considered:

- **C through clang** (as N64Recomp and XenonRecomp do): good code, but tens of minutes of clang
  per title for 30 MiB of x86, a toolchain the player may not have, and no way to translate a
  missed function at run time.
- **Cranelift**: a Rust library, fast, good arm64 code, usable ahead of time and at run time. Its
  weak point here is calls: 440 k call sites, and guest registers would go through memory or a
  wide argument list at each.
- **A direct emitter with guest registers fixed to host registers** (as Rosetta, FEX-Emu and
  box64 do): the 16 general registers live in 16 arm64 registers for the title's whole run, so a
  guest call is a `bl` and nothing else; 128-bit vector registers map to `v` registers. Fast to
  translate (the same emitter serves the run-time fallback), no outside toolchain.

**Decision:** the direct emitter. Flags are computed lazily: ZF/SF/CF/OF map onto arm64's NZCV
(with the carry inverted after subtraction, `cfinv` where needed); PF and AF are computed only
when read, from the last result kept aside.

### Calls, returns and the stack

- The guest stack is real: `call` pushes the guest return address, pushes and pops go to guest
  memory, so the title's unwinder (`.eh_frame`), backtraces and anything that reads its stack
  see what they would on x86.
- A guest `call` to a known function is also a host `bl`; a guest `ret` compares the popped
  address with the one its host frame expects and returns natively when they match (nearly
  always). When they don't (`longjmp`, exceptions, fiber switches, return-address tricks), it
  goes to a slow path that unwinds the host stack to the frame matching the guest stack pointer
  and continues at the translation of the popped address.
- Indirect calls and jumps look the guest address up in a table of translated entry points;
  jump tables found by analysis are translated to direct dispatch.
- Code analysis did not find (and anything not in `.eh_frame` that is reached) is translated at
  run time by the same emitter and added to the per-title cache.

### Imports and HLE

HLE functions are declared through one macro (`sysv!`, `hle/support.rs`) that knows every
argument's type. In the native build it also generates the bridge from guest registers (`rdi`,
`rsi`, ... and `xmm0`-`xmm7`) to an ordinary arm64 call, and back for the result. Calls from HLE
into title code (thread entries, callbacks) go through the opposite bridge.

### Testing against x86, and where Rosetta differs from it

`recomp difftest <game> --module all` runs every instruction form the game's modules use on
random states, on arm64 (our translation) and in an x86 process (`recomp-oracle`, under
Rosetta), and compares registers, flags, x87 state and memory. Rosetta is not real x86 in a few
places; the tests keep those states out (or leave the field uncompared), and we follow
Intel's manuals. Each needs checking on real x86 (the rig's Ryzen) before it is trusted:

- `cmpxchg` flags: Rosetta's are those of `dest - eax`; Intel's `eax - dest`.
- `ptest`/`vtestps`/`vtestpd`: Rosetta leaves AF, OF, PF, SF; Intel clears them.
- `vpsllvq`/`vpsrlvq`: Rosetta takes only the low 32 bits of each count; x86 all 64.
- x87 stack underflow: Rosetta reads an empty register as the indefinite and carries on with
  the NaN rule; the x87 writes the indefinite as the result.
- `fnstenv`: Rosetta tags every register in use "zero" and does not write the pointers.
- `fxtract` of zero on a full stack: Rosetta also reports ZE.
- MXCSR exception flags are not kept (no title found reading them).

### Instructions left to the interpreter

The x87 (libc's long double code: 172 functions in DeS's libc, 2 small ones in its eboot)
runs in `interp`, with an exact 80-bit soft float (`f80`): translated code stores the guest
state, calls the interpreter through `Cpu::interp` with the host's FPCR, and loads the state
back (`glue::call_host`, the path HLE bridges will use too).

## Plan

1. **Analysis** (done): `recomp inventory`.
2. **Instruction coverage** (done 2026-12-18): every instruction of DeS's modules but the
   branches translates (`recomp coverage`: 7.03M in eboot.bin, libc.prx, libSceNpCppWebApi.prx);
   `recomp difftest --module all` passes every form it can run alone (442 mnemonics, 5,606
   forms, 269k states). The x87, SSE4.2 string compares, SSE4a, cpuid and rdtsc go through
   the interpreter. `cpuid` describes a Zen 2 with what we translate; the guest TSC counts at
   1 GHz (the native runtime's `sceKernelGetTscFrequency` must say so).
3. **Whole-module translation**: functions, jump tables, the PLT, the per-title cache on disk.
4. **The native runtime**: the runtime building for aarch64-apple-darwin with the title running
   (the `mac-gpu-process` branch builds the GPU-only modes already), guest memory moved up, the
   HLE bridges, threads, TLS (`fs`), signals and guest exceptions, fibers.
5. **Demon's Souls to gameplay natively**, then performance.
