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
| Windows | `PriSm5-<version>.zip` (`scripts/package.ps1`) | `prism5-os.exe`, `prism5.exe`, `README.txt`, `upscalers\` |
| macOS | `PriSm5-<version>-macos.dmg` (`scripts/package-unix.sh macos`) | `PriSm5.app`: `Contents/MacOS/prism5-os` (arm64), `Contents/MacOS/prism5` (x86_64, Metal backend, runs under Rosetta 2), `Contents/Resources/` README, LICENSE, notices |
| Linux | `PriSm5-<version>-linux-x86_64.tar.gz` (`scripts/package-unix.sh linux`) | `prism5-os`, `prism5`, `lib/libSDL3.so.0` (found by their `$ORIGIN/lib` rpath), README, LICENSE, notices |

- The scripts take only an allowlist of files and refuse a program that names the build machine's folders (Rust paths remapped, C paths mapped with `-ffile-prefix-map`, debug information moved out and kept in `dist/symbols/`, never packaged).
- Linux is built on Ubuntu 22.04 (glibc 2.35), so it runs on most current distributions; SDL3 is built from source and loads X11, Wayland, PipeWire, PulseAudio and ALSA at run time.
- macOS: a release is signed with the Developer ID identity (hardened runtime; the game's entitlements in `scripts/macos/prism5.entitlements`), notarized and stapled ([the Mac mini runner](setup-app-runner.md), "Signing"). Development packages are signed ad hoc.
- Third-party notices: `scripts/notices.py` (Windows: no options; macOS and Linux: `--target <triple> --programs os,prism5`). A tagged release fails while a crate's license text is not found; development packages list them (`--lenient`).

Workflows in `.github/workflows`:

- **`ci.yml`** on every push and pull request, on GitHub's runners only (Windows, Ubuntu 22.04, macOS): builds and tests the app (`crates/os`), `setup-core` and `dsconfig`, and runs the app without a window (`--version`, `--list`, `--check` on an empty folder).
- **`runtime.yml`** checks that the game compiles for Linux and Windows on every push.
- **`release.yml`** on a push of a `v*` tag (a lightweight tag), a push to `main`, and by hand: the three packages, the macOS one on the self-hosted Mac mini. Development runs leave the packages as the run's artifacts. A tag builds the player profile (`dist`) with complete notices and makes a **draft** release with the three packages and `SHA256SUMS.txt`; a person checks it and publishes it. A release can also be started by hand: Actions > Release packages > Run workflow, with **tag** `v<version>` (it must match the workspace version in `Cargo.toml`) and **ref** (default `main`).

**The self-hosted Mac and a public repository.** Anyone can open a pull request on a public
repository, and a workflow that runs it on a self-hosted runner runs their code on that
machine. So:

- `release.yml` has no `pull_request` or `pull_request_target` trigger at all, and its macOS
  job checks again that the event is not a pull request and that the repository is
  `andrewrduncan/PriSm5` (a fork's copy of the workflow cannot reach the runner either:
  a runner belongs to this repository only).
- `ci.yml`, which does run pull requests, uses only GitHub's runners.
- On `main` the Mac builds only when the repository variable `MAC_BUILD_ON_MAIN` is `true`
  (the Mac mini is also a development machine); tags and runs by hand always build it. The
  job uses at most 6 parallel compiles and removes its build output afterwards.
- Checkouts do not keep the token (`persist-credentials: false`); jobs have read-only
  permissions except the draft release's `contents: write`. No secrets are used.
- In the repository's Settings > Actions > General, keep **Fork pull request workflows from
  outside collaborators** on "Require approval for all outside collaborators": a fork's pull
  request then runs `ci.yml` only after a maintainer approves it. Approve only after reading
  what it changes, workflows included.
- The runner's own setup: [Registering the Mac mini runner](setup-app-runner.md).
