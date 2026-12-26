#!/usr/bin/env bash
# Every crate's tests on an Apple silicon Mac, the Metal backend's on its GPU: all pass, or this
# fails. It also fails when the GPU was restarted meanwhile. A page fault restarts it, and what is
# lost is whatever else was running: the test at fault passes, Metal's commit feedback reports no
# error, and another test fails now and then (2026-12-26). macOS counts the restarts.
#   scripts/test-mac.sh [cargo test arguments]
set -euo pipefail
cd "$(dirname "$0")/.."

[ "$(uname -sm)" = "Darwin arm64" ] || { echo "test-mac.sh: Apple silicon Macs only" >&2; exit 2; }

restarts() {
  ioreg -r -c IOAccelerator -d 1 -l | sed -n 's/.*"recoveryCount"=\([0-9]*\).*/\1/p' | awk '{ n += $1 } END { print n + 0 }'
}

before="$(restarts)"
status=0
# (backend-metal: another backend's crate, not in the game's build.)
cargo test --locked --workspace --exclude backend-metal --no-fail-fast "$@" || status=$?
# Again with all guest memory relocated (platform::guestspace), which finds code and tests that take
# a guest address for the host's.
DS_RELOCATE_ALL=1 cargo test --locked -p prism5 --no-fail-fast "$@" || status=$?
after="$(restarts)"
if [ "$after" -ne "$before" ]; then
  echo "test-mac.sh: the GPU was restarted $((after - before)) time(s) during the tests (reports: /Library/Logs/DiagnosticReports/gpuEvent-*)." >&2
  echo "Some test's GPU work faulted, or another program's did: run the Metal tests one by one to find it." >&2
  status=1
fi
exit "$status"
