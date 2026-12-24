#!/bin/zsh
# mac-watchdog.sh PID LOG [OUT]
#
# Watches a PriSm5 test run on a Mac and kills it (SIGKILL) before it can take the machine down.
# On a Mac the GPU and memory belong to the whole system: Madden 27's GPU hangs with video memory
# over budget froze one after a few runs and it had to be restarted (2026-12-24). The game's own
# hang guard (DS_HANG_GUARD, on with Metal) exits at a batch still running after 2 s; this is the
# outside check for what the game can't see or can no longer act on.
#
# Kills when, checked every second:
#   - swap in use grows SWAP_GROW_MIB (default 1024) over what it was at the start;
#   - macOS reports critical memory pressure (kern.memorystatus_vm_pressure_level 4) for
#     PRESSURE_S seconds (default 3) in a row;
#   - the log shows no new heartbeat line for STALE_S seconds (default 30) once one was seen;
#   - the log reports a hang ("still running after 2 s", "hang guard") or a device loss.
# Then it writes OUT (default: watchdog.txt beside LOG): why, memory, swap, pressure, the last
# log lines. It exits when the process does. Run one per game run, started right after it.
set -u
pid=${1:?usage: mac-watchdog.sh PID LOG [OUT]}
log=${2:?usage: mac-watchdog.sh PID LOG [OUT]}
out=${3:-$(dirname "$log")/watchdog.txt}
SWAP_GROW_MIB=${SWAP_GROW_MIB:-1024}
PRESSURE_S=${PRESSURE_S:-3}
STALE_S=${STALE_S:-30}

swap_mib() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/' | cut -d. -f1; }
pressure() { sysctl -n kern.memorystatus_vm_pressure_level 2>/dev/null || echo 0; }
free_mib() {
  vm_stat | awk -v ps="$(sysctl -n vm.pagesize)" '
    /Pages free/ || /Pages inactive/ || /Pages speculative/ || /Pages purgeable/ { gsub(/\./, "", $NF); n += $NF }
    END { printf "%d", n * ps / 1048576 }'
}

swap0=$(swap_mib)
hot=0
last_beat=0
beats=0
lines=0

snapshot() {
  {
    echo "watchdog: killed pid $pid at $(date '+%Y-%m-%d %H:%M:%S'): $1"
    echo "free (free+inactive+speculative+purgeable): $(free_mib) MiB"
    echo "swap: $(sysctl -n vm.swapusage) (at start ${swap0}M used)"
    echo "memory pressure level: $(pressure) (1 normal, 2 warning, 4 critical)"
    echo "--- last log lines ---"
    tail -n 40 "$log" 2>/dev/null | cut -c1-400
  } > "$out"
}

while kill -0 "$pid" 2>/dev/null; do
  why=""
  s=$(swap_mib)
  if (( s - swap0 >= SWAP_GROW_MIB )); then why="swap grew ${swap0}M -> ${s}M"; fi
  if [[ $(pressure) == 4 ]]; then hot=$((hot + 1)); else hot=0; fi
  if (( hot >= PRESSURE_S )); then why="critical memory pressure for ${hot} s"; fi
  if [[ -f "$log" ]]; then
    n=$(wc -l < "$log")
    if (( n > lines )); then
      new=$(sed -n "$((lines + 1)),${n}p" "$log")
      lines=$n
      if print -r -- "$new" | grep -q 'heartbeat: '; then last_beat=$SECONDS; beats=1; fi
      hit=$(print -r -- "$new" | grep -m1 -oE 'still running after 2 s|hang guard|device was lost')
      if [[ -n "$hit" ]]; then why="log: $hit"; fi
    fi
    if (( beats && SECONDS - last_beat >= STALE_S )); then why="no heartbeat for $((SECONDS - last_beat)) s"; fi
  fi
  if [[ -n "$why" ]]; then
    kill -9 "$pid" 2>/dev/null
    snapshot "$why"
    echo "watchdog: killed $pid: $why (report: $out)"
    exit 1
  fi
  sleep 1
done
exit 0
