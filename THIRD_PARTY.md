# Third-party components

The port's own code is licensed under the GNU General Public License, version 3 or (at your
option) any later version ([LICENSE](LICENSE)). The components below keep their own licenses,
all of which allow their use in a program under the GPL version 3 (MIT, Apache-2.0, ISC, BSD,
Zlib, 0BSD, CC0, and the SIL Open Font License 1.1 for the bundled fonts; the GPL itself for the
projects `crates/ps5pkg` was ported from).

## Rust crates (fetched by Cargo, not included; versions pinned in `Cargo.lock`)

| Crate | Use | License |
| --- | --- | --- |
| windows-sys / windows | Win32 API bindings (memory, threads, WASAPI and COM, the windows, the app's clock and window focus) | MIT OR Apache-2.0 |
| iced-x86 | x86-64 decoding and encoding for load-time patching (thread-local storage, the SSE4A rewrite, the title fixes) | MIT |
| parking_lot | synchronization primitives | MIT OR Apache-2.0 |
| ash | Vulkan bindings (loads `vulkan-1.dll` at run time) | MIT OR Apache-2.0 |
| rspirv / spirv | SPIR-V module construction in the shader translator (`crates/rdna`) | Apache-2.0 |
| miniz_oxide / adler2 | zlib for screenshots and the app's pictures | MIT OR Zlib OR Apache-2.0 / 0BSD OR MIT OR Apache-2.0 |
| serde_json | reading the game's `param.json` | MIT OR Apache-2.0 |
| ab_glyph / ab_glyph_rasterizer / owned_ttf_parser | libSceFont: font outlines, glyph metrics and coverage rasterizing | Apache-2.0 |
| mimalloc / libmimalloc-sys | the memory allocator (libmimalloc-sys builds Microsoft's mimalloc C sources bundled in it) | MIT |
| aes / cbc / xts-mode / hmac / sha2 / sha3 (with cipher, digest and their RustCrypto dependencies) | PS5 packages: the debug key derivation and the decryption of the outer image and protected metadata (`crates/ps5pkg`) | MIT OR Apache-2.0 |
| zstd / zstd-safe / zstd-sys | the game read from a `.zar` archive and the app's Convert to .zar (zstd-sys builds Meta's zstd C sources bundled in it) | BSD-3-Clause (zstd-sys: BSD-3-Clause AND BSD-2-Clause; the zstd library: BSD-3-Clause) |
| cc (build dependency) | compiles the vendored C sources below and mimalloc | MIT OR Apache-2.0 |

Their dependencies are MIT and/or Apache-2.0, except libloading (ISC, used by ash to load
`vulkan-1.dll`).

## In this repository

| Component | Location | Use | License |
| --- | --- | --- | --- |
| LibAtrac9 (Alex Barney), C implementation | `third_party/libatrac9` | ATRAC9 audio decoding | MIT (`third_party/libatrac9/LICENSE`) |
| minimp3 (lieff) | `third_party/minimp3/minimp3.h` | MP3 audio decoding | CC0-1.0 (`third_party/minimp3/LICENSE`) |
| libopus 1.5.2 (Xiph.Org and others), the decoder's files | `third_party/libopus` | Opus audio decoding | BSD-3-Clause (`third_party/libopus/COPYING`) |
| vgmstream (Adam Gashlin and others): the numbers of the HEVAG predictor table, none of its code: <https://github.com/vgmstream/vgmstream> | `crates/runtime/src/hle/libs/ngs2_vag_table.rs` | the sounds of newer VAG files (the decoder is our own) | ISC (`third_party/licenses/vgmstream.txt`) |
| Noto Sans Regular and Bold, Noto Sans CJK Regular (a collection: Japanese, Korean, Simplified and Traditional Chinese), Noto Sans Arabic Regular, Noto Sans Thai Regular (Google and the Noto Project Authors; CJK: Adobe) | `third_party/noto-fonts` (unmodified, from notofonts/notofonts.github.io and notofonts/noto-cjk) | compiled into `prism5`: the substitutes for the PS5 system fonts (libSceFont; bold CJK, Arabic and Thai by emboldening) | OFL-1.1 (`third_party/noto-fonts/OFL-*.txt`) |
| Mesa addrlib's gfx10 swizzle patterns and layout logic (Advanced Micro Devices, Inc.) | `crates/runtime/src/gpu/swizzle_tables.rs` (tables generated from `gfx10SwizzlePattern.h`), `crates/runtime/src/gpu/tiling.rs` (a re-implementation) | the GPU's texture and surface layouts | MIT |
| The earlier native port by the same author | much of `crates/runtime`, `crates/sce-elf` and `crates/rdna` derives from it | the loader, system library layers and shader translator | MIT ("Copyright (c) 2026 SulphurS16 and the Bloodborne native port contributors") |
| Packwright (itsmemac), its package engine `src/Packwright.Pkg`: <https://github.com/itsmemac/Packwright> | `crates/ps5pkg` (a Rust port of its reading side; each module names the files it was ported from) | PS5 packages (`.pkg`) read in place | GPL-3.0 ("Copyright (c) 2026 itsmemac") |
| PS5 PKG Tool (pearlxcore), of which Packwright is a modified version: <https://github.com/pearlxcore/PS5PkgTool> | `crates/ps5pkg`, through Packwright | the package engine's origin | GPL-3.0 |
| LibProsperoPKG (SvenGDK): <https://github.com/SvenGDK/LibProsperoPKG> | `crates/ps5pkg`, through Packwright (the format work and source: the PFS reader, the key derivation and decryption, the Kraken decoder's C# translation) | PS5 package format and decoding | GPL-3.0-or-later ("Copyright (C) 2026 SvenGDK") |
| LibOrbisPkg (maxton): <https://github.com/maxton/LibOrbisPkg> | `crates/ps5pkg`, through LibProsperoPKG (code derived from it in the PFS structures and reader and the crypto helpers: `pfs.rs`, `crypto.rs`) | PS4/PS5 package structures and keys | GPL-3.0 |
| ooz (Powzix): <https://github.com/powzix/ooz> | `crates/ps5pkg/src/kraken.rs` (the Kraken decoder, as LibProsperoPKG translated it, checked against ooz's `kraken.cpp`) | the Kraken-compressed blocks of packages | GPL-3.0 |
| License texts of crates that ship none | `third_party/licenses` | read by `scripts/notices.py` | iced-x86: MIT (its repository's text), rspirv and spirv: Apache-2.0 (the license text) |

## In the programs built from this repository

`prism5.exe` and `prism5-os.exe` contain the Rust standard library (MIT OR
Apache-2.0), the crates and components above and the Microsoft C runtime (linked statically).
Their notices are in `THIRD_PARTY_NOTICES.txt` (made by `scripts/notices.py`), and the player
package's `README.txt` carries them after the player instructions, followed by the text of the
GPL.

## Shipped beside the programs (the player package's `upscalers` folder)

Loaded by `prism5.exe` at run time for the Anti-Aliasing setting, unmodified, from the vendors'
release archives (`scripts/upscalers.ps1`). They are not under the GPL: the port's license adds a
section 7 permission to link with and ship them under their own terms (README, License).

| Component | Files | License (shipped beside them) |
| --- | --- | --- |
| Intel XeSS 3.0.2 | libxess.dll | Intel Simplified Software License (libxess.license.txt, with its third-party notices in libxess.third-party-programs.txt) |
| NVIDIA Streamline 2.14.16 | sl.interposer.dll, sl.common.dll, sl.dlss.dll | MIT (streamline.license.txt, with its third-party notices in streamline.3rd-party-licenses.md) |
| AMD FSR SDK 2.4.0 | amd_fidelityfx_loader_vk.dll, amd_fidelityfx_upscaler_vk.dll | MIT (fidelityfx.license.md, which lists the files under each license) |

Not shipped: NVIDIA DLSS itself (`nvngx_dlss.dll`, under NVIDIA's RTX SDKs license). Players
who want DLSS put their own copy in the folder. `prism5.exe` uses it through Streamline after
checking that it carries NVIDIA's signature. The section 7 permission covers linking with it.

NVIDIA DLSS and NVIDIA Streamline are trademarks and/or registered trademarks of NVIDIA
Corporation. Intel XeSS is a trademark of Intel Corporation. AMD FSR and FidelityFX are
trademarks of Advanced Micro Devices, Inc.

## Used from Windows at run time (not redistributed)

Vulkan (`vulkan-1.dll`, installed with the graphics driver), WASAPI, XInput, Raw Input, the
common controls and the Universal C Runtime.

## The game

Demon's Souls is © Sony Interactive Entertainment Inc. The port contains none of its data or
code. Each player provides their own copy.


### Optional Linux FSR3 frame-generation backend

`scripts/linux-build-framegen.py` builds source from the MIT-licensed
[ychwch/FidelityFX-SDK-Linux](https://github.com/ychwch/FidelityFX-SDK-Linux) fork,
pinned to `2c90b7f4b877b97e5779aa4d09d338c1e29cb75c` (AMD FidelityFX SDK1.1.4).
Archive SHA-256: `b200292e02fd6598ecf915105e8d74dd9da6a25b2f433464058567b81d3bf27d`.
The only source adjustment bounds native shader compiler workers. The source archive's
`docs/license.md` is copied beside the built libraries as `fsr-framegen-LICENSE.md`; retain
it when distributing them. No SDK or prebuilt vendor binary is checked into this repository.
See [integration details](docs/linux-frame-generation.md).
