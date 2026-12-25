#!/bin/zsh
# mac-watchdog.sh PID LOG [OUT]
#
# Watches a PriSm5 test run on a Mac and kills it (SIGKILL) before it can take the machine down.
# On a Mac the GPU and memory belong to the whole system: Madden 27's GPU hangs with video memory
# over budget froze one after a few runs and it had to be restarted (2026-12-24). The game's own
# hang guard (DS_HANG_GUARD, on with Metal) reports a batch still running after 2 s; this is the
# outside check for what the game can't see or can no longer act on.
#
# Never during a GPU hang: a process killed while its GPU work hung stayed in the kernel's exit,
# its ~10 GB wired, for an hour and more (2026-12-24). A hang is left to the GPU's own timeout
# and the device loss after it, at which the game ends itself.
#
# Kills when, checked every second:
#   - swap in use grows SWAP_GROW_MIB (default 1024) over what it was at the start;
#   - macOS reports critical memory pressure (kern.memorystatus_vm_pressure_level 4) for
#     PRESSURE_S seconds (default 3) in a row;
#   - the log shows no new heartbeat line for STALE_S seconds (default 60) once one was seen;
#   - (KILL_AFTER_LOSS=1 only) the process is still there LOST_S seconds (default 30) after a device loss.
# Nothing is killed after a device loss is logged (unless KILL_AFTER_LOSS=1), nor while a batch
# is reported still running ("still running after 2 s", "hang guard"). That hold ends when the
# game logs the batch finished ("batch #N finished after"), or HANG_MAX_S seconds (default 60)
# after the report with no device loss (the GPU gives a hung batch up in ~10 s): then every
# check applies again, so one slow batch doesn't leave the rest of the run unguarded.
# Then it writes OUT (default: watchdog.txt beside LOG): why, memory, swap, pressure, the last
# log lines. It exits when the process does. Run one per game run, started right after it.
set -u
pid=${1:?usage: mac-watchdog.sh PID LOG [OUT]}
log=${2:?usage: mac-watchdog.sh PID LOG [OUT]}
out=${3:-$(dirname "$log")/watchdog.txt}
SWAP_GROW_MIB=${SWAP_GROW_MIB:-1024}
PRESSURE_S=${PRESSURE_S:-3}
STALE_S=${STALE_S:-60}
LOST_S=${LOST_S:-30}
KILL_AFTER_LOSS=${KILL_AFTER_LOSS:-0}
told=0
HANG_MAX_S=${HANG_MAX_S:-60}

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
hung=0
lost=0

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
      if (( !hung )) && print -r -- "$new" | grep -qE 'still running after 2 s|hang guard'; then hung=$SECONDS; fi
      if (( hung )) && print -r -- "$new" | grep -qE 'batch #[0-9]+ finished after'; then hung=0; told=0; echo "watchdog: the slow batch finished; guarding again"; fi
      if (( !lost )) && print -r -- "$new" | grep -q 'device was lost'; then lost=$SECONDS; fi
    fi
    if (( beats && SECONDS - last_beat >= STALE_S )); then why="no heartbeat for $((SECONDS - last_beat)) s"; fi
  fi
  # (Once the GPU hangs or the device is lost, never a kill: two runs killed after a hang or a
  # loss stayed in the kernel's exit with ~10 GB wired, one of them for over an hour (12-24).
  # The process ends itself at the device loss; it is only reported here. KILL_AFTER_LOSS=1 kills
  # LOST_S s after the loss as before.)
  if (( hung && !lost && SECONDS - hung >= HANG_MAX_S )); then hung=0; told=0; echo "watchdog: no device loss ${HANG_MAX_S} s after the hang report; guarding again"; fi
  if (( lost && KILL_AFTER_LOSS && SECONDS - lost >= LOST_S )); then why="still running ${LOST_S} s after the device loss"; fi
  if [[ -n "$why" ]] && (( hung || lost )) && ! (( lost && KILL_AFTER_LOSS )); then
    (( told )) || echo "watchdog: not killing $pid after a GPU hang or device loss ($why)"
    told=1; why=""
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
