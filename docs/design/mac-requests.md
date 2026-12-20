# Mac side: requests for the shared crates

For Andrew to pass to the Linux side (MAC-HANDOFF §7: the Mac side doesn't edit `runtime`,
`platform`, `guest-gpu`, `gpu-backend` or `rdna`). Each says what it costs the PC path. The code
for 2-4 exists on the `recomp` branch (tag `mac-recomp-v0`), where it was written into the
runtime; it can be lifted from there.

## 1. Build: the runtime doesn't build on macOS (blocking, one line)

`runtime/src/linux_main.rs:637` calls `gpu::vk::clocks::follow()`, but `gpu::vk::clocks` is
`cfg(target_os = "linux")` (`gpu/vk/mod.rs:3`). Wrap the call in the same `cfg`. PC cost: none.

## 2. A CPU-execution interface (the translator out of the runtime)

The native arm64 build's glue is runtime code today: `native.rs` (translate, place, call into
translated code, guest stacks, faults) and its calls from `loader.rs`, `linux_main.rs`,
`thread.rs`, `fiber.rs`, `hle/support.rs`, `platform/unix/{sys,signals,thread}.rs`. Ask: a trait
or function table in the runtime for "how the title's code runs" (load a module's code, call an
address, enter a thread, run on a stack, map a host PC to a guest PC, fix a fault), with the
direct x86 path on PC and a Mac crate (`cpu-native`, owning `native.rs`) registering the
translated path. PC cost: one indirect call where these happen (module load, thread start, HLE
callbacks), none per instruction.

Until then, the smaller ask: accept `recomp`'s additions to `native.rs` and `loader.rs` as they
are (`set_title`, the hook table, `title_init`; all `cfg(all(target_os = "macos",
target_arch = "aarch64"))`), which wire the title packs (`crates/title-packs`) into the
translator.

## 3. Title-fix handlers callable by name

The x86 build applies Demon's Souls' title fixes by patching code (`titlefix.rs`); the native
build applies the same fixes as translator hooks that call the same handlers by name. Ask: one
table in the runtime, `name -> (handler, part to initialise)`, used by both, holding today's
handlers plus three small forms the hooks need (on the `recomp` branch):
`cullread::hold_hook` (the wait, then the hold), `titlefix::cmesh_unload_hook`, and
`gamestep::init` reachable from title start. PC cost: none (the x86 patcher keeps its own path
or uses the same table).

## 4. Two platform calls, no-ops on PC

- `platform::thread::idle_sleep_us() -> u64`: the job workers' sleep after finding no work.
  Linux keeps 500; macOS returns 100 (`platform-macos::thread::JOB_IDLE_SLEEP_US`: macOS's
  timer slack stretches 500 to ~650, late enough that Demon's Souls' sound mixing job underran).
  Replaces the `cfg(target_os = "macos")` constant in `jobidle.rs`.
- `platform::thread::feeds_realtime_device()`: called once by the thread that pushes audio
  (`sceAudioOut2ContextPush`); macOS raises it to user-interactive QoS
  (`platform-macos::thread::user_interactive`), elsewhere it does nothing.

## 5. The work IR (guest-gpu), for a Metal front end at 60 fps

From the Mac measurements (docs/design/metal-native-frontend.md): Demon's Souls on Metal is held
by recording, not by the GPU. Two properties of the IR decide whether `backend-metal` can fix
that:

- **Decoding that can be split**: a queue's command stream decoded in chunks on several threads
  (each chunk starting from a known register state), so recording isn't one thread's work.
- **Recording past label waits**: a wait on a label the GPU will write is an item in the work
  list the backend can encode as a GPU-side wait (an `MTLEvent`), not a stop for the CPU
  decoder; the decoder only stops for waits whose result the CPU itself must read.

## 6. Choosing the Metal backend (after M5)

`gpu_backend::select` knows `vulkan`, `native` and `auto` only, and `runtime/src/gpu/backend.rs`'s
`active()` returns the Vulkan backend statically. Ask: `select` accepts `metal` (and `auto` picks
it on macOS when its `Caps` say available), and `active()` returns a backend registered at start
(`&'static dyn Backend`, set once before guest code runs) so a crate outside the runtime can
supply it. The front end's work-list path (`gpu/front.rs`, `DS_WORK_LISTS=1`) is then the Metal
backend's only path: Metal has no immediate executor. PC cost: one load of a static where
`active()` is called.

## 7. Optional: audio diagnostics

`hle/libs/audio2.rs`: a count of pushes and time blocked on the output queue, in the periodic
status line (commit `cc120310` on `recomp`). Helps tell "the title's mixing is late" from "the
output is blocked" on any host. PC cost: two relaxed atomic adds per push.
