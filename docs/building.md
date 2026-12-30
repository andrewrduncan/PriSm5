# Building from source

[Back to the main page](../README.md)

For the experimental Linux native bootstrap, see [Linux build and limitations](linux.md). The steps below build the Windows release.

1. Install Rust with rustup (the x86_64-pc-windows-msvc toolchain) and the Visual Studio Build Tools with the C++ workload.
2. Run `scripts\upscalers.ps1` once. It downloads the upscalers' libraries (FSR, XeSS and NVIDIA Streamline) with their licenses into `local-data\upscalers` and checks their signatures. NVIDIA's own DLSS file is never packaged.
3. Run `scripts\package.ps1`. It builds both programs (the game's runner, `prism5.exe`, and the app, `prism5-os.exe`) with the release settings and writes `dist\PriSm5-<version>.zip`. `-NoUpscalers` leaves the upscalers out.

`scripts\cargo.ps1 build --release` builds the programs without packaging them. The game itself is never part of the build. The programs read it from the games folder you choose in [the PriSm5 app](prism5-os.md).

## Packages and CI

| System | Package | Contents |
| --- | --- | --- |
| Windows | `PriSm5-<version>.zip` (`scripts/package.ps1`; on a release `PriSm5-<version>-windows-x86_64.zip`) | `prism5-os.exe`, `prism5.exe`, `README.txt`, `upscalers\` |
| macOS | `PriSm5-<version>-macos.dmg` (`scripts/package-unix.sh macos`; on a release `-macos-arm64.dmg`) | `PriSm5.app`: `Contents/MacOS/prism5-os` (arm64), `Contents/MacOS/prism5` (arm64, Metal backend; games' code is recompiled, no Rosetta), `Contents/Resources/` README, LICENSE, notices |
| Linux | `PriSm5-<version>-linux-x86_64.tar.gz` (`scripts/package-unix.sh linux`) | `prism5-os`, `prism5`, `lib/libSDL3.so.0` (found by their `$ORIGIN/lib` rpath), README, LICENSE, notices |

- The scripts take only an allowlist of files and refuse a program that names the build machine's folders (Rust paths remapped, C paths mapped with `-ffile-prefix-map`, debug information moved out and kept in `dist/symbols/`, never packaged).
- Linux is built on Ubuntu 22.04 (glibc 2.35), so it runs on most current distributions; SDL3 is built from source and loads X11, Wayland, PipeWire, PulseAudio and ALSA at run time.
- macOS: a release is signed with the Developer ID identity (hardened runtime; the game's entitlements in `scripts/macos/prism5.entitlements`), notarized and stapled ([the Mac mini runner](setup-app-runner.md), "Signing"). Development packages are signed ad hoc.
- Third-party notices: `scripts/notices.py` (Windows: no options; macOS and Linux: `--target <triple> --programs os,prism5`). A tagged release fails while a crate's license text is not found; development packages list them (`--lenient`).

Workflows in `.github/workflows`:

- **`ci.yml`** on `main` and `v*` tags (called by `release.yml`), on pull requests and by hand (`workflow_dispatch`), never on branch pushes; on GitHub's runners only (Windows, Ubuntu 22.04, macOS): builds and tests the app (`crates/os`), `setup-core`, `dsconfig` and `ps5pkg`, and runs the app without a window (`--version`, `--list`, `--check` on an empty folder).
- **`runtime.yml`** on `main` and `v*` tags (called by `release.yml`) and by hand, never on branch pushes: the game compiles for Linux and Windows, and the tests of the crates that run without a GPU pass (see "Tests in CI").
- **`release.yml`** on a push to `main`, on a push of a `v*` tag, and by hand. It runs `ci.yml` and `runtime.yml` on the commit it builds (so `main`'s commits are tested there, once), builds the three packages (the macOS one on the self-hosted Mac mini) and publishes them only when every test passed:
  - **Developer channel** (push to `main`, or by hand on `main`): version `<Cargo.toml version>-dev.<run number>`, published to the prerelease [`dev`](https://github.com/andrewrduncan/PriSm5/releases/tag/dev) with `dev.json`, the manifest PriSm5 OS updates from (`scripts/ci-publish-dev.sh`, `scripts/ci-manifest.py`). All three systems build on every run (the Mac on the Mac mini's runner, alongside GitHub's). Linux and Windows publish after their builds and the shared tests, without waiting for the Mac mini; macOS joins when it finishes. Until then `dev.json` keeps the last Mac build, and a late older build never replaces a newer build for a system. The release holds only the packages `dev.json` names: each build replaces the one before.
  - **Stable channel** (a `v*` tag, or by hand with a tag): the player profile (`dist`) with complete notices, and a **draft** release with the three packages, `SHA256SUMS.txt` and `stable.json`; a person checks it and publishes it, and PriSm5 OS's stable channel then finds it as the latest release. By hand: Actions > Release packages > Run workflow, with **tag** `v<version>` (it must match the workspace version in `Cargo.toml`) and **ref** (default `main`).
  - Runs on `main` are interruptible: a newer push stops the running build and builds itself instead, so no time goes into a build the next commit replaces. While pushes keep coming faster than a build (about 15 minutes), the developer channel waits for the first quiet stretch. Stopping a run while it publishes is safe (the packages go up first, `dev.json` last). Tag builds and releases run by hand are never stopped. Branches get no CI runs: test a branch locally (the commands under "Tests in CI") before merging it into `main`, or run `ci.yml` / `runtime.yml` on it by hand.

### Tests in CI

A failing test is never left failing in CI. Each one is fixed the same day, one of:

1. **The code is wrong**: fix the code.
2. **The test is wrong** (it checks old behaviour, or depends on its machine): fix the test.
3. **It cannot run on CI's machines** (it needs a GPU, a game's files, a display): mark it
   `#[ignore = "<why, and where it does run>"]`, e.g. `#[ignore = "GPU: run on the EVO under the GPU lock"]`.
   `cargo test -- --ignored` runs them where they can.
4. **It tests nothing useful any more**: delete it.

A test holds on every system it is built for. Take addresses, page sizes and the like from the
host, not from one PC. Where systems reach the same end differently, share the check and split the
setup. Only what a system does not have is left out there, with the reason:
`#[cfg_attr(target_os = "macos", ignore = "<why>")]`. A test never skips itself silently.

**On the Mac**: `scripts/test-mac.sh` runs every crate's tests, the Metal backend's on the GPU,
the game's a second time with all guest memory relocated (`DS_RELOCATE_ALL=1`), and
also fails when the GPU was restarted meanwhile (a fault hits other tests than the one that caused
it). `release.yml` runs it on the self-hosted Mac before it packages.

What a test needs from the machine belongs in CI's setup, not in the test: the translator's
listing needs libLLVM 22 or 21 (`scripts/ci-llvm-linux.sh`), the game's crates SDL3
(`scripts/ci-sdl3-linux.sh`).

**The self-hosted Mac and a public repository.** Anyone can open a pull request on a public
repository, and a workflow that runs it on a self-hosted runner runs their code on that
machine. So:

- `release.yml` has no `pull_request` or `pull_request_target` trigger at all, and its macOS
  job checks again that the event is not a pull request and that the repository is
  `andrewrduncan/PriSm5` (a fork's copy of the workflow cannot reach the runner either:
  a runner belongs to this repository only).
- `ci.yml`, which does run pull requests, uses only GitHub's runners.
- The Mac builds on every run of `release.yml` (pushes to `main`, tags, by hand); one at a
  time, as runs on `main` queue. Developer builds are signed and notarized like releases when
  the Mac mini has its signing keychain. The job uses at most 6 parallel compiles and removes
  its build output afterwards.
- Checkouts do not keep the token (`persist-credentials: false`); jobs have read-only
  permissions except the draft release's `contents: write`. No secrets are used.
- In the repository's Settings > Actions > General, keep **Fork pull request workflows from
  outside collaborators** on "Require approval for all outside collaborators": a fork's pull
  request then runs `ci.yml` only after a maintainer approves it. Approve only after reading
  what it changes, workflows included.
- The runner's own setup: [Registering the Mac mini runner](setup-app-runner.md).

## What a long frame waits for

`DS_OVERDUE=<ms>` writes to the log, every 30 ms once a frame has been due for that long, what the
command processors and the game's threads are doing (`overdue:` lines). On Apple silicon it also
writes the stacks of the graphics threads (`overdue stacks:`), as addresses for
`atos -o target/release/prism5`. It pauses those threads for a moment, so only in frames that are
already late.
