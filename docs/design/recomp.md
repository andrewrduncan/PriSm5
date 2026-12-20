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

**Alignment.** `ldapr`/`stlr` (and the atomics) fault on an access that crosses a 16-byte
boundary, which x86 does without complaint (packed structures, byte buffers). Every ordered
access is translated with a `nop` beside it. The first time one faults, the handler
(`rt::fix_unaligned`) does the access itself and rewrites that site in place: a plain `ldur`
followed by `dmb ishld`, or `dmb ishst` then a plain `stur`. That keeps x86's order at any
alignment, and the site never faults again. The barrier goes in first, so code another thread
runs mid-patch is right at every step. The blob is mapped `MAP_JIT` (at its fixed place, by
hint) and written with `pthread_jit_write_protect_np`, which affects only the writing thread.
Measured on a libc bignum loop whose data sat at an odd address: trapping on every access cost
6 s (2.3 M faults); patched, the loop takes 190 ms, against Rosetta's 160 ms. The two barriers
are that difference, and they are needed. Split atomics (`lock` on a value across 16 bytes)
are rarer: they are done in the handler under one lock, every time.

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

### A module's translation (`translate.rs`)

One blob of arm64 per module, placed right after the module's image (its length rounded up to
1 MiB). Guest addresses in the code are PC-relative (`adr`, or `adrp` and `add`), so the blob
needs no relocation wherever the image is loaded.

- **What is translated.** The units are the functions `.eh_frame` lists, each cut where it runs
  into code already started. Regions reached by direct branches from outside any function (the
  PLT) are found by recursive descent. The entry points are:
  - every function start and call return site;
  - every code address taken by `lea rip` or by a relocation;
  - every jump-table target;
  - the image entry.

  DeS: eboot.bin's 7.33 M instructions in 130,886 functions (plus 1,161 regions) give 63 MiB of
  arm64 (2.26 words each) in 1.2 s. No branch target is left unbound and no instruction is left
  untranslated, in any of the three modules.
- **Calls and returns.** The guest stack is real: `call` pushes the guest return address, so
  the title's unwinder, backtraces and anything that reads its stack see what they would on x86.
  - A `call` also pushes a pair on the host stack (the guest return address, the host one) and
    does a `bl`.
  - `ret` pops both, compares, and does a native `ret` when they match, without touching the
    flags.
  - When they don't match (`longjmp`, exceptions, fibers, return-address tricks), `ret_miss`
    looks a few pairs deeper for the address and drops the pairs above it. Failing that, it
    goes through `dispatch`.
  - A sentinel pair marks where the host entered guest code.
- **Indirect branches** go through `dispatch`: a per-thread cache of 65,536 entries (guest
  address to host address) in front of `rt::resolve`, which searches the loaded modules.
- **Jump tables** are found from the table's base (the last `lea rip` of the register) and
  bounded by the `cmp`/`ja` before the jump (through copies) or by an `and` mask. They become
  direct branches. DeS: 1,503 in eboot.bin, all of libc's 181. Jumps through pointer tables
  the analysis can't bound use `dispatch`.
- **Flags** are kept only where read: a backward liveness pass per unit. A call clobbers them
  (the ABI), as do `ret` and a jump to another function.
- `pcmap` maps each host word back to its guest instruction, for faults.
- Code analysis did not find is translated at run time by the same emitter and added to the
  per-title cache (step 4).

### Imports and HLE (`native.rs`)

The loader keeps writing each HLE function's own host address into its import slots. In the
native build each such address is bound to a *bridge* (`native::bind_host`): a guest address
`dispatch` resolves to a short stub (the function's address, then a jump to the shared part).
So guest code calls the runtime as it calls any guest function, by `call [slot]`, `jmp [slot]`
from the PLT or a function pointer it was given. The shared bridge:

- keeps what SysV has callee-saved and AAPCS64 doesn't (rbx, rbp, rsp, r12-r15: x3, x5,
  x4, x12-x15) and the guest's FPCR, and runs the host function under the host's FPCR (x28);
- passes rdi, rsi, rdx, rcx, r8, r9 in x0-x5, the first two stack words in x6 and x7, the
  next eight on the host stack; xmm0-xmm7 are v0-v7 already. The result is in place (rax is
  x0, xmm0 is v0; x1 goes to rdx);
- returns as a translated `ret` does (the guest return address popped, the host-stack pair
  checked).

HLE functions are already `extern "sysv64"` through one macro (`guest!`, `hostarch.rs`), which
is `extern "C"` on arm64: no per-function work. Variadic HLE functions, if any, read their
arguments through the bridge's layout instead (still to check).

Host code calls guest code with `native::call(cpu, entry, args)`: the arguments in the
thread's `Cpu`, the return address `GUEST_EXIT` (which resolves to the `exit` stub) pushed
below the caller's frame, and the harness's `enter`. While a host function runs, the bridge
stores the guest's stack pointer in the `Cpu`, so a call back into guest code from it goes
below the caller's frame. Calls nest to any depth.

The bridge reads the thread's `Cpu` back after the host function returns (a pthread key's
slot, `native::set_current`), not the one it was called with: the host function may have
switched host stacks, and the guest context on them, to another thread.

Fibers (`libSceFiber`) are host stacks. A fiber's first run calls its entry with
`native::call_on_stack` (the guest stack pointer at the top of the fiber's context); a switch
saves AAPCS64's callee-saved registers and FPCR on the outgoing host stack and swaps `sp`.
Everything of the guest's that a switch must keep is on the host stack already, in the
frames of the bridge (its callee-saved registers and stack pointer) and the harness. The
harness, when its body returns, keeps `sp` as it is instead of reloading the one it saved in
the `Cpu`, which another context on the same thread may have set since.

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
- MXCSR exception masks: Rosetta keeps them all set (0x1f80) whatever `ldmxcsr` loads.
- `ldmxcsr` of reserved bits: x86 faults (#GP), and so do we; Rosetta ignores them.
- `fldenv`/`fxrstor` of a status word with error summary or busy set: Rosetta clears both, as
  we do (we raise no unmasked x87 exceptions). Real x86 keeps them and faults at the next x87
  instruction.
- `fprem1` with a quotient of 2^63 or more (exponents 63 apart): Rosetta's remainder is wrong
  (for some), ours is exact (checked against exact rational arithmetic).
- `vsqrtss xmm2, xmm1, xmm1` in libc's `acosf` gave xmm2's old upper lanes under Rosetta, where
  the manual says xmm1's. The instruction alone tests right under Rosetta in every form; only
  in that code does it differ.

`recomp fntest <game> [--module M]` does the same for whole functions. It calls every function
of a module with random arguments, through our translation and in the oracle. It compares how
each call ended (a return, a call to an import, a fault, a signal, out of time) and the state
after it: registers, flags, x87, the arguments' memory and the module's data. The module's data
is write-protected before each call; the pages a call writes are noted from the fault handler,
then compared and put back.

Some calls are counted apart, as they can't be compared:

- they reach thread-local storage (`fs`), which neither side sets up;
- they read the clock or `cpuid`;
- they jump to an address with no translation, where x86 runs whatever bytes are there (the
  runtime will translate such code when reached);
- x86 faulted where this process happens to have memory of its own;
- they wrote over the oracle's own stubs (it recovers);
- Rosetta itself crashed (it is restarted).

Timeouts are a matter of speed, not of what is done: ours gets twice the oracle's time, and the
oracle is retried with eight times as long when only it ran out.

DeS, 4 random states a function (2026-12-19), every comparable call ending the same way and
leaving the same state:

| Module | Functions | Calls | Differ |
|---|---|---|---|
| eboot.bin | 85,334 (45,552 calls skipped: TLS) | 341,336 | 0 |
| libSceNpCppWebApi.prx | 45,382 | 181,528 | 0 |
| libc.prx | 2,709 | 10,836 | 0 |

Rosetta's own differences are counted apart where recognised (`ldmxcsr`, `fprem1`); the
`vsqrtss` case shows in libc on about one seed in eight. In eboot.bin Rosetta crashed on 6 calls
("unexpectedly need to EmulateForward on a synchronous exception").

**Host stack.** Each guest call also pushes 16 bytes on the host stack. Runaway recursion can
use up the host stack before the guest's, so the fault handler runs on its own stack
(`sigaltstack`). The runtime must do the same on every guest thread, with a host stack sized
to the guest's.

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
3. **Whole-module translation** (translation done 2026-12-19; the cache on disk is left for
   step 4): functions, jump tables, the PLT, calls and returns, dispatch, unaligned accesses.
   Every function of DeS's three modules matches x86 under `recomp fntest`.
4. **The native runtime**: the runtime building for aarch64-apple-darwin with the title running.
   - Done: the runtime builds natively (the GPU-only work of `mac-gpu-process`, brought over);
     the bridges between guest and host code (`native.rs`, tested with a module that calls
     the host with 8 arguments, a double, and nested calls back); the loader translating each
     module as it loads it, placed above 1 TiB; imports bound to bridges; `call_guest` and
     guest threads through `native::call`, a `Cpu` each with `fs_base` the thread pointer;
     unaligned accesses and register views in the signal handler; fibers; `rdtsc` and the
     runtime's cycle counter one clock (the generic timer in nanoseconds: the title had been
     told the counter's 24 MHz while reading nanoseconds, and its GPU queues deadlocked).
     **Demon's Souls reaches gameplay natively** (`run-to-gameplay.py`, 108 s), rendering
     right, at 9 fps then (15 after the stack-argument fix below).
     Code the analysis missed is translated when first reached (`rt::more`, `More`): from
     the address on until it meets translated code, into room kept after the blob (16 MiB),
     its entry points added to the module's. Demon's Souls reaches gameplay without any.
   - Performance. Title fixes are not ported natively: they patch one title's code, and the
     translator and the native runtime stay generic (no title-specific code). Native gains come
     from the runtime and the translation themselves.
     - 2026-12-19: HLE functions with more than 8 arguments read their stack arguments wrong.
       The guest passes each in an 8-byte slot, while Apple's arm64 convention packs a callee's
       stack arguments at their own sizes; `sceAgcCbReleaseMem`'s INT_SEL then came out set,
       every end-of-pipe write became an interrupt the CPU performs after the GPU's work, and
       the frame was a chain of ~100 GPU → CPU → GPU round trips (GPU busy 26%). `sysv!` now
       takes the 9th parameter on in a 64-bit slot on non-x86 builds: **native 8.2 → 15.0
       fps** (gameplay reached at 49 s instead of 82-110 s).
     - On equal terms the x86 build reaches 21 fps with only the job-worker title fix
       (`DS_TITLEFIX_OFF=<name parts>` leaves fixes out for such comparisons); under Rosetta
       the title's 13 spinning job workers starve the GPU front end. Natively the machine stays
       ~70% idle in gameplay, so that fix is not what native lacks; a generic `pause` back-off
       and higher QoS for the front end's threads were tried and gave nothing (reverted).
   - Translations are kept on disk per title (`recomp::cache`; the shader cache's `code/<title>`),
     keyed by the module's bytes and the translator executable's, and checked whole when
     read: Demon's Souls' modules translate in 1.8 s on the first start and load in 90 ms
     after. `pthread_exit` unwinds to the thread's host frame; no HLE function is variadic
     (the title's printf family is its own libc, translated).
   - Next: guest exceptions (the title's own handlers, for faults in translated code).
5. **Demon's Souls to gameplay natively**, then performance.

## Per-title patches (2026-12-19)

Some of what a title's code needs here the translator can't see for itself: where x86 and arm64
differ (x86 orders every memory access for free, arm64 pays for it) and loops that poll for work
on cores a console gives the title to itself. Those go in one file per title,
`crates/title-packs/packs/<first title ID>/cpu.patches` (built in: the translator's key covers them, and
`recomp::patches` documents the format), applied while its modules are translated. They change
only how the title's code runs, never what it does.

- Directives are generic, addresses per title: `relaxed` (code whose accesses need no x86
  order: plain loads and stores), `spin-idle` and `spin-work` (a wait loop's empty look and its
  finding work: the runtime's back-off, `jobidle`, sleeps a thread after an idle streak).
- Every patch is guarded by the bytes it expects (`expect`; another version of the title is
  left alone and reported). `recomp expect` prints a guard, `recomp patches <game> <ID>` checks
  a title's file against the game, `recomp translate --title ID` shows what was placed.
- (read by the runtime's `native::set_title` on the `mac-recomp-v0` build; on `mac/recomp` the runtime doesn't apply packs until mac-requests.md §2 lands): `PRISM5_PATCHES=0` leaves them out, `PRISM5_PATCHES_OFF=<name part>,...` some of them; the
  patches applied are part of a translation's cache key.

Demon's Souls (`PPSA01341.patches`): its 13 job workers' failed takes and empty waits back off,
work ends the streak. Gameplay 9.9 / 10.4 fps without, 21.8 / 22.4 with (workers asleep ~10 s per
second of run). Relaxing every access for a ceiling measurement crashed the job system's
lock-free queues within 20 s: `relaxed` is for code shown to use only its own thread's data.
