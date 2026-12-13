#!/usr/bin/env python3
"""run-to-gameplay.py: launch a title, press through its intro and menus as fast as it takes them,
detect gameplay, measure the frame rate, take a shot, quit.

    tools/run-to-gameplay.py --app <app0 dir> [--bin <prism5>] [--home <XDG_DATA_HOME>]
                             [--pristine <dir rsynced into --home first>] [--env K=V ...]

Gameplay is detected from the runtime's heartbeat (every 5 s): draws a second above
`--gameplay-draws` (menus draw a few thousand a second, gameplay hundreds of thousands). As the
`--on-movie`th movie begins (after an unskippable logo, the intro; or `--start` s after the first
frame shown, whichever is first) and `--movie-delay` s more, `--presses` run in order, `--gap` s apart: by default a 3 s hold (skipping
the intro movie) and three taps (menus, then continue the save). Without gameplay
`--retry` s later the taps repeat.
After `--warm` s of
gameplay, frames are counted over `--measure` s of heartbeats. Prints the run directory, the
time to gameplay, frames a second and ms a frame; the shot is <run dir>/<--shot>.png.
"""
import argparse, os, re, subprocess, sys, time
from pathlib import Path

HB = re.compile(r'heartbeat: (\d+)s flips=(\d+) .*?draws=(\d+)')


def heartbeats(log):
    try:
        text = log.read_text(errors='replace')
    except OSError:
        return []
    return [tuple(map(int, m.groups())) for m in HB.finditer(text)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--app', required=True)
    p.add_argument('--bin', default=str(Path.home() / 'Projects/PriSm5/target-mac-metal/x86_64-apple-darwin/release/prism5'))
    p.add_argument('--home', help='XDG_DATA_HOME for the run (the save lives there)')
    p.add_argument('--pristine', help='a directory rsynced over --home before the launch')
    p.add_argument('--runs', default=str(Path.home() / '.cache/PriSm5/linux-runs'))
    p.add_argument('--env', action='append', default=[], help='K=V for the run (repeatable)')
    p.add_argument('--presses', default='cross:3000,cross:150,cross:150,cross:150',
                   help='button:ms held, in order from the first frame shown (an intro skip held, then menu taps)')
    p.add_argument('--on-movie', type=int, default=2,
                   help='presses start as the Nth movie begins (the runtime logs Bink movies: an unskippable logo, then the skippable intro)')
    p.add_argument('--movie-delay', type=float, default=0.5, help='s into that movie before the first press')
    p.add_argument('--start', type=float, default=35.0,
                   help='s after the first frame shown to start anyway, when no movie ended by then')
    p.add_argument('--gap', type=float, default=1.0, help='s between the end of one press and the next')
    p.add_argument('--retry', type=float, default=20.0, help='s without gameplay after the last press before the taps repeat')
    p.add_argument('--gameplay-draws', type=int, default=50000, help='draws a second that mean gameplay')
    p.add_argument('--warm', type=float, default=10.0)
    p.add_argument('--measure', type=float, default=20.0)
    p.add_argument('--timeout', type=float, default=240.0, help='give up without gameplay after this')
    p.add_argument('--shot', default='fm')
    p.add_argument('--cmd', action='append', default=[], help='a control command sent after the measurement (repeatable; e.g. "timeline 120")')
    p.add_argument('--cmd-wait', type=float, default=12.0, help='s after each --cmd')
    a = p.parse_args()

    if a.pristine and a.home:
        subprocess.run(['rsync', '-a', '--delete', a.pristine.rstrip('/') + '/', a.home.rstrip('/') + '/'], check=True)
    env = dict(os.environ, SDL_AUDIODRIVER='dummy', DS_FULLSCREEN='0', ROSETTA_ADVERTISE_AVX='1', DS_READONLY_ROOTS=a.app)
    if a.home:
        env['XDG_DATA_HOME'] = a.home
    env.update(kv.split('=', 1) for kv in a.env)

    runs = Path(a.runs)
    before = set(runs.iterdir()) if runs.exists() else set()
    ctl = Path(os.environ.get('TMPDIR', '/tmp')) / f'run-to-gameplay-{os.getpid()}.ctl'
    ctl.write_text('')
    out = open(ctl.with_suffix('.out'), 'w')
    game = subprocess.Popen([a.bin, '--app', a.app, '--control', str(ctl)], env=env, cwd='/tmp', stdout=out, stderr=subprocess.STDOUT)
    t0 = time.monotonic()

    def say(line):
        with ctl.open('a') as f:
            f.write(line + '\n')

    def quit_game(code):
        say('quit')
        try:
            game.wait(10)
        except subprocess.TimeoutExpired:
            game.kill()
        ctl.unlink(missing_ok=True)
        sys.exit(code)

    run = None
    while run is None:
        if game.poll() is not None or time.monotonic() - t0 > 60:
            print('no run directory appeared', file=sys.stderr)
            quit_game(1)
        new = [d for d in runs.iterdir() if d not in before and d.is_dir()] if runs.exists() else []
        run = max(new, key=lambda d: d.stat().st_mtime) if new else None
        time.sleep(0.5)
    log = run / 'prism5.log'

    # Press through to gameplay.
    presses = [(b, int(ms)) for b, ms in (x.split(':') for x in a.presses.split(','))]
    gameplay, first_frame, shown, step, next_at = None, None, None, 0, 0.0
    while gameplay is None:
        now = time.monotonic() - t0
        if game.poll() is not None:
            print(f'the game exited ({game.returncode}) before gameplay; run={run}', file=sys.stderr)
            sys.exit(1)
        if now > a.timeout:
            print(f'no gameplay after {a.timeout:.0f} s; run={run}', file=sys.stderr)
            quit_game(1)
        if first_frame is None:
            text = log.read_text(errors='replace')
            if '] I: flip #1 ' in text:
                shown = shown or now
                if text.count('] I: movie playing (') >= a.on_movie:
                    first_frame, next_at = now, now + a.movie_delay
                elif now >= shown + a.start:
                    first_frame = next_at = now
        hb = heartbeats(log)
        if len(hb) >= 2:
            (s0, _, d0), (s1, _, d1) = hb[-2], hb[-1]
            if s1 > s0 and (d1 - d0) / (s1 - s0) >= a.gameplay_draws:
                gameplay = now
                break
        if first_frame is not None and now >= next_at:
            if step < len(presses):
                button, ms = presses[step]
                say(f'press {button} {ms}ms')
                step += 1
                next_at = now + ms / 1000 + (a.gap if step < len(presses) else a.retry)
            else:
                step = 1  # no gameplay yet: the taps again (the hold only skips an intro)
                next_at = now
        time.sleep(0.1)
    print(f'gameplay at {gameplay:.0f} s', flush=True)

    # Warm up, then count frames between heartbeats.
    time.sleep(a.warm)
    start = heartbeats(log)[-1]
    time.sleep(a.measure + 5)
    hb = [h for h in heartbeats(log) if h[0] >= start[0]]
    end = hb[-1]
    secs, flips = end[0] - start[0], end[1] - start[1]
    fps = flips / secs if secs else 0.0
    for c in a.cmd:
        say(c)
        time.sleep(a.cmd_wait)
    shot = run / f'{a.shot}.png'
    shot.unlink(missing_ok=True)
    say(f'shot {a.shot}')
    for _ in range(80):
        if shot.exists() and shot.stat().st_size:
            break
        time.sleep(0.25)
    print(f'run={run}\nfps {fps:.1f} ({1000 / fps if fps else 0:.1f} ms a frame) over {secs} s of gameplay; total {time.monotonic() - t0:.0f} s', flush=True)
    quit_game(0)


if __name__ == '__main__':
    main()
