#!/usr/bin/env bash
# Builds the player package for macOS or Linux (the Windows package: scripts/package.ps1):
#
#   macOS: dist/PriSm5-<version>-macos.dmg holding PriSm5.app:
#            Contents/MacOS/prism5-setup   the setup app (Apple silicon, native)
#            Contents/MacOS/prism5         the game (x86_64 with the Metal backend, runs
#                                             under Rosetta 2)
#            Contents/Resources/              PriSm5.icns, README.txt, LICENSE, THIRD_PARTY_NOTICES.txt
#          and PriSm5 OS.app, the same with prism5-os (the home screen, docs/prism5-os.md)
#          in place of the setup app (a copy of the game beside it: it starts the one beside it)
#   Linux: dist/PriSm5-<version>-linux-x86_64.tar.gz holding PriSm5-<version>/:
#            prism5-setup, prism5-os, prism5, lib/libSDL3.so.0 (the game and PriSm5 OS find it
#            by their rpath), README.txt, LICENSE, THIRD_PARTY_NOTICES.txt
#   (Windows has no PriSm5 OS yet: it starts games with --app, which the Windows game does not
#   take.)
#
# Only these files go in (an allowlist): nothing of the game, no keys, saves, caches or logs.
# Nothing is compiled on the player's machine; the game's files are read at run time from the
# folder the player chooses in the setup app.
#
#   scripts/package-unix.sh macos|linux [--profile <cargo profile>] [--no-build] [--lenient-notices]
#
# --profile: release (default) or dist (the player builds: LTO). --lenient-notices: a
# development package whose notices list the crates whose license text is not found yet
# (scripts/notices.py --lenient); a release is built without it.
# Linux: SDL3 comes from pkg-config (`sdl3`); SDL_LICENSE names its source's LICENSE.txt.
# macOS signing: ad hoc (`codesign -s -`) unless MACOS_SIGN_IDENTITY names a Developer ID
# Application identity (MACOS_SIGN_KEYCHAIN: the keychain holding it, else the search list).
# With an identity the programs get the hardened runtime and a secure timestamp (the game its
# entitlements, scripts/macos/prism5.entitlements), and with MACOS_NOTARY_PROFILE (a
# `notarytool store-credentials` profile in that keychain) the app and then the disk image are
# notarized and their tickets stapled, so Gatekeeper opens them without asking.
set -euo pipefail

os="${1:-}"
shift || true
profile=release
build=1
lenient=()
while [ $# -gt 0 ]; do
  case "$1" in
    --profile) profile="$2"; shift 2 ;;
    --no-build) build=0; shift ;;
    --lenient-notices) lenient=(--lenient); shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
case "$os" in macos|linux) ;; *) echo "usage: scripts/package-unix.sh macos|linux [--profile P] [--no-build] [--lenient-notices]"; exit 2 ;; esac

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$root"
ver="$(sed -n '/^\[workspace.package\]/,/^\[/s/^version = "\(.*\)"/\1/p' Cargo.toml)"
cargo_home="${CARGO_HOME:-$HOME/.cargo}"
target_dir="$root/target-package"
python="$(command -v python3)"

if [ "$os" = macos ]; then
  setup_target=aarch64-apple-darwin
  game_target=x86_64-apple-darwin
  game_features=(--features metal)
else
  setup_target=x86_64-unknown-linux-gnu
  game_target=x86_64-unknown-linux-gnu
  game_features=()
fi

# The build machine's paths left out of the programs (their panics and line tables name files).
remap="--remap-path-prefix=$root=ds --remap-path-prefix=$cargo_home=cargo --remap-path-prefix=$HOME=home"
# (And the C code the crates build: SDL's __FILE__ names, the audio decoders'.)
cmap="-ffile-prefix-map=$root=ds -ffile-prefix-map=$cargo_home=cargo -ffile-prefix-map=$HOME=home"
export CFLAGS="${CFLAGS:-} $cmap" CXXFLAGS="${CXXFLAGS:-} $cmap"
if [ "$build" = 1 ]; then
  ui_flags="$remap"
  # (Linux: PriSm5 OS reads controllers through the package's libSDL3, as the game does.)
  [ "$os" = linux ] && ui_flags="$ui_flags -C link-arg=-Wl,-rpath,\$ORIGIN/lib"
  RUSTFLAGS="$ui_flags" cargo build --locked --profile "$profile" --target "$setup_target" --target-dir "$target_dir" -p setup -p os
  game_flags="$remap"
  # (Linux: the package's own libSDL3 in lib/ beside the game.)
  [ "$os" = linux ] && game_flags="$game_flags -C link-arg=-Wl,-rpath,\$ORIGIN/lib"
  RUSTFLAGS="$game_flags" cargo build --locked --profile "$profile" --target "$game_target" --target-dir "$target_dir" -p prism5 ${game_features[@]+"${game_features[@]}"}
fi
setup_bin="$target_dir/$setup_target/$profile/prism5-setup"
os_bin="$target_dir/$setup_target/$profile/prism5-os"
game_bin="$target_dir/$game_target/$profile/prism5"
for f in "$setup_bin" "$os_bin" "$game_bin"; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done

# The packaged programs must not name this machine's folders or user (after their debug
# information went into the symbols beside the package: macOS keeps the object files' paths in
# a program's debug map).
check_paths() {
  for f in "$@"; do
    for needle in "$root" "$HOME" "$cargo_home"; do
      if LC_ALL=C grep -qaF -- "$needle" "$f"; then
        echo "$f contains a path of this machine ($needle); not packaged:"
        LC_ALL=C strings -a "$f" | grep -F -- "$needle" | head -5
        exit 1
      fi
    done
  done
}

dist="$root/dist"
stage="$dist/.stage-$os"
# The programs' symbols stay here (never in the package): a player's crash log is read with them.
symbols="$dist/symbols/PriSm5-$ver-$os"
rm -rf "$symbols"
mkdir -p "$symbols"
rm -rf "$stage"
mkdir -p "$stage"

notices() {
  local out="$1"
  local args=(--programs setup,os,prism5 --target "$game_target" --out "$out" ${lenient[@]+"${lenient[@]}"})
  [ "$os" = linux ] && args+=(--sdl-license "${SDL_LICENSE:?SDL_LICENSE must name the LICENSE.txt of the bundled SDL3}")
  "$python" -I scripts/notices.py "${args[@]}"
}

readme() {
  # (Not a command substitution inside the text: bash 3.2, macOS's, misreads its quotes there.)
  local system="Linux x86-64"
  [ "$os" = macos ] && system="macOS on Apple silicon"
  cat <<EOF
PriSm5 $ver - runs PS5 games natively, for $system

Start prism5-setup (PriSm5.app on a Mac). On its Game page choose your own copy of a PS5 game, with its executable and
libraries decrypted: a folder, a .zar archive of it, or a debug (fake) .pkg package. The setup
app checks it and says what is missing; then press Play. Or start PriSm5 OS (prism5-os, PriSm5 OS.app
on a Mac), a home screen for a controller: it shows the games in a folder you choose as tiles. Tested so far: Demon's Souls (PPSA01341 or PPSA01342, version
01.007.000); other games run on the shared layer alone and are untested.

No game is included. Not affiliated with, endorsed or sponsored by Sony Interactive
Entertainment or any game's developer, publisher or other rights holder.

Third-party notices: THIRD_PARTY_NOTICES.txt. License: GNU General Public License, version 3 or
later (LICENSE).
EOF
}

if [ "$os" = macos ]; then
  # Signing identity: ad hoc, or the Developer ID (hardened runtime, the game's entitlements).
  identity="${MACOS_SIGN_IDENTITY:--}"
  kc=()
  [ -n "${MACOS_SIGN_KEYCHAIN:-}" ] && kc=(--keychain "$MACOS_SIGN_KEYCHAIN")
  if [ "$identity" = - ]; then
    sign=(codesign --force --sign - --timestamp=none)
    game_sign=("${sign[@]}")
  else
    sign=(codesign --force --sign "$identity" ${kc[@]+"${kc[@]}"} --timestamp --options runtime)
    game_sign=("${sign[@]}" --entitlements scripts/macos/prism5.entitlements)
  fi
  notarize() { # <file>: submitted, waited for, refused unless Apple accepts it
    xcrun notarytool submit "$1" --keychain-profile "$MACOS_NOTARY_PROFILE" ${kc[@]+"${kc[@]}"} --wait --timeout 1h --output-format json > "$symbols/notary.json"
    grep -q '"status" *: *"Accepted"' "$symbols/notary.json" || { cat "$symbols/notary.json"; echo "notarization of $1 failed"; exit 1; }
  }
  # bundle <app name> <its program> <built program> <bundle id>: an app with the program and the
  # game beside it, signed (the inner programs first, then the bundle; no --deep) and notarized.
  bundle() {
    local name="$1" exe="$2" bin="$3" id="$4"
    local app="$stage/$name.app"
    mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
    cp "$bin" "$app/Contents/MacOS/$exe"
    cp "$game_bin" "$app/Contents/MacOS/prism5"
    # The debug information into dSYM bundles beside the package (the game's once), then out.
    dsymutil "$app/Contents/MacOS/$exe" -o "$symbols/$exe.dSYM"
    [ -d "$symbols/prism5.dSYM" ] || dsymutil "$app/Contents/MacOS/prism5" -o "$symbols/prism5.dSYM"
    strip -S "$app/Contents/MacOS/$exe" "$app/Contents/MacOS/prism5"
    check_paths "$app/Contents/MacOS/$exe" "$app/Contents/MacOS/prism5"
    cp assets/prism5.icns "$app/Contents/Resources/PriSm5.icns"
    cp LICENSE "$app/Contents/Resources/LICENSE"
    readme > "$app/Contents/Resources/README.txt"
    notices "$app/Contents/Resources/THIRD_PARTY_NOTICES.txt"
    cat > "$app/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>$name</string>
  <key>CFBundleDisplayName</key><string>$name</string>
  <key>CFBundleIdentifier</key><string>$id</string>
  <key>CFBundleVersion</key><string>$ver</string>
  <key>CFBundleShortVersionString</key><string>$ver</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleExecutable</key><string>$exe</string>
  <key>CFBundleIconFile</key><string>PriSm5</string>
  <key>LSMinimumSystemVersion</key><string>13.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
EOF
    # Allowlist.
    local expected got
    expected="$(printf '%s\n' Contents/Info.plist Contents/MacOS/prism5 "Contents/MacOS/$exe" Contents/Resources/LICENSE Contents/Resources/PriSm5.icns Contents/Resources/README.txt Contents/Resources/THIRD_PARTY_NOTICES.txt | LC_ALL=C sort)"
    got="$(cd "$app" && find . -type f | sed 's|^\./||' | LC_ALL=C sort)"
    [ "$got" = "$expected" ] || { echo "unexpected files in $name.app: $got"; exit 1; }
    "${game_sign[@]}" "$app/Contents/MacOS/prism5"
    "${sign[@]}" "$app/Contents/MacOS/$exe"
    "${sign[@]}" "$app"
    codesign --verify --strict "$app"
    if [ "$identity" != - ] && [ -n "${MACOS_NOTARY_PROFILE:-}" ]; then
      # The app itself, so it opens without asking once it is copied out of the disk image.
      ditto -c -k --keepParent "$app" "$symbols/notarize.zip"
      notarize "$symbols/notarize.zip"
      rm -f "$symbols/notarize.zip"
      xcrun stapler staple "$app"
    fi
  }
  bundle PriSm5 prism5-setup "$setup_bin" io.github.andrewrduncan.prism5
  bundle "PriSm5 OS" prism5-os "$os_bin" io.github.andrewrduncan.prism5.os
  ln -s /Applications "$stage/Applications"
  out="$dist/PriSm5-$ver-macos.dmg"
  rm -f "$out"
  hdiutil create -volname "PriSm5 $ver" -srcfolder "$stage" -fs HFS+ -format UDZO -ov "$out" >/dev/null
  if [ "$identity" != - ]; then
    codesign --force --sign "$identity" ${kc[@]+"${kc[@]}"} --timestamp "$out"
    if [ -n "${MACOS_NOTARY_PROFILE:-}" ]; then
      notarize "$out"
      xcrun stapler staple "$out"
      spctl --assess --type open --context context:primary-signature -v "$out"
    fi
  fi
else
  dir="$stage/PriSm5-$ver"
  mkdir -p "$dir/lib"
  cp "$setup_bin" "$dir/prism5-setup"
  cp "$os_bin" "$dir/prism5-os"
  cp "$game_bin" "$dir/prism5"
  # The debug information into files beside the package (linked by a debuglink), then out.
  for f in prism5-setup prism5-os prism5; do
    objcopy --only-keep-debug "$dir/$f" "$symbols/$f.debug"
    objcopy --strip-debug --add-gnu-debuglink="$symbols/$f.debug" "$dir/$f"
  done
  check_paths "$dir/prism5-setup" "$dir/prism5-os" "$dir/prism5"
  libdir="$(pkg-config --variable=libdir sdl3)"
  cp -L "$libdir/libSDL3.so.0" "$dir/lib/libSDL3.so.0"
  cp LICENSE "$dir/LICENSE"
  readme > "$dir/README.txt"
  notices "$dir/THIRD_PARTY_NOTICES.txt"
  # The game must find the package's SDL3.
  for f in prism5 prism5-os; do
    if ! readelf -d "$dir/$f" | grep -q 'R.*PATH.*\$ORIGIN/lib'; then echo "$f has no \$ORIGIN/lib rpath"; exit 1; fi
  done
  expected="LICENSE
README.txt
THIRD_PARTY_NOTICES.txt
lib/libSDL3.so.0
prism5
prism5-os
prism5-setup"
  got="$(cd "$dir" && find . -type f | sed 's|^\./||' | LC_ALL=C sort)"
  [ "$got" = "$expected" ] || { echo "unexpected files in the package: $got"; exit 1; }
  out="$dist/PriSm5-$ver-linux-x86_64.tar.gz"
  rm -f "$out"
  tar -C "$stage" -czf "$out" "PriSm5-$ver"
fi
rm -rf "$stage"
if command -v shasum >/dev/null; then sum="$(shasum -a 256 "$out" | cut -d' ' -f1)"; else sum="$(sha256sum "$out" | cut -d' ' -f1)"; fi
echo "package $out: $(du -h "$out" | cut -f1), SHA-256 $sum"
