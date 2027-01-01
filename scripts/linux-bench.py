#!/usr/bin/env python3
"""linux-bench.py: a replayable stutter benchmark (`bench.rs`; freecam-research/REPORT.md).

  record <name>             play to the start, F8 (saves the state, starts recording), play the
                            route, F8 again (stops), quit the game
  synth <name> --from-sav S --frames N
                            a scripted recording (no player): the camera moves along a line
                            from where state S (devlog/bench/S.sav) puts it
  run <name> --runs N --label L [--env K=V ...] [--timeout S]
                            replays the recording N times (one game at a time) and writes
                            bench-results/<name>/<label>-<i>.json
  compare <name> <labelA> <labelB> [...]
                            a table of the labels' results (mean and spread)

Each run boots straight to the recording's start (movies cut, the title and Continue pressed by
the title's automation, `cp11_gameLoad` of the recorded state), makes the player invulnerable
and enemies harmless, replays the camera one recorded frame per frame, and quits. The player's
saves are restored after each run. The game directory is never written."""
import argparse, json, threading, os, re, shutil, statistics, subprocess, sys, tarfile, time
from pathlib import Path

HOME = Path.home()
REPO = Path(__file__).resolve().parent.parent
GAME = "/mnt/tomb-3/Emulation/PS5/PS5-Games/Demon Souls - PPSA01341-1.07/PPSA01341-app0"
DEVLOG = HOME / ".cache/PriSm5/runtime/devlog"
BENCH = DEVLOG / "bench"
RUNS = HOME / ".cache/PriSm5/linux-runs"
SAVES = HOME / ".local/share/PriSm5/saves"
# Results beside the other linux-port data (a worktree under local-data/linux-port, or the repo).
_LP = REPO.parent if REPO.parent.name == "linux-port" else REPO / "local-data/linux-port"
RESULTS = Path(os.environ.get("DS_BENCH_RESULTS", _LP / "bench-results"))
SKIP = "attract_movie,logo_intro"

BOOT = [
    'wait 3.0',
    'print "dsport-control: press cross 6"',
    'wait 3.0',
    'print "dsport-control: press cross 6"',
    'wait 2.0',
    'print "dsport-control: press cross 6"',
    'waitForLevelLoading',
    'waitForResourceLoading',
]
SAFE = [
    '+cp11_characters_playerNoDead 1',
    '+cp11_characters_playerNoDamage 1',
    '+cp11_characters_playerNoHit 1',
    '+cp11_characters_allNoAttack 1',
]


def binary(args):
    b = Path(args.binary) if args.binary else next((p for p in (REPO / "target/fastrel/prism5", REPO / "target/release/prism5") if p.exists()), REPO / "target/fastrel/prism5")
    if not b.exists():
        sys.exit(f"no binary at {b}")
    return b


def check_name(name):
    # (The title's command line turns '-' into ',': plan and state names use letters, digits, '_'.)
    if not re.fullmatch(r"[A-Za-z0-9_]+", name):
        sys.exit(f"name '{name}': letters, digits and '_' only")


def running():
    r = subprocess.run(["pgrep", "-x", "prism5"], capture_output=True, text=True)
    return r.stdout.split()


def launch(args, plan, env_extra, label, hidden=None):
    if running():
        print(f"another prism5 runs ({' '.join(running())}): waiting for it (one game at a time)")
        while running():
            time.sleep(5)
    BENCH.mkdir(parents=True, exist_ok=True)
    ctl = BENCH / f".ctl-{os.getpid()}"
    ctl.write_text("")
    env = dict(os.environ)
    env.update({"DS_READONLY_ROOTS": "/mnt/tomb-3", "DS_SKIP_MOVIES": SKIP, "DS_BENCH_PLAN": plan})
    if hidden is None:
        hidden = not getattr(args, "visible", False)
    if hidden:
        # (The window's class: a Hyprland rule may open it on an unseen workspace without focus.
        # Not for recordings, which the player plays.)
        # dsbench4k / dsbench2k: session-only Hyprland rules put these on headless 3840x2160 /
        # 2560x1440 outputs (visible to the compositor, so presentation isn't throttled, but
        # off the user's screens, without focus).
        env["SDL_APP_ID"] = {"4k": "dsbench4k", "2k": "dsbench2k"}[getattr(args, "res", "4k")]
    env.update(env_extra)
    before = set(RUNS.iterdir()) if RUNS.exists() else set()
    log = open(BENCH / f".stdout-{label}", "w")
    p = subprocess.Popen([str(binary(args)), "--session-purpose", "benchmark", "--control", str(ctl), "--app", GAME], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    if hidden:
        threading.Thread(target=fullscreen_on_headless, args=(p.pid,), daemon=True).start()
    run_dir = None
    for _ in range(60):
        time.sleep(1)
        new = [d for d in RUNS.iterdir() if d not in before and d.name.endswith(f"-{p.pid}")]
        if new:
            run_dir = new[0]
            break
    return p, run_dir, ctl


def snapshot_saves():
    tmp = BENCH / ".saves-backup.tar"
    with tarfile.open(tmp, "w") as t:
        t.add(SAVES, arcname="saves")
    return tmp


def restore_saves(tmp):
    if not tmp.exists():
        return
    shutil.rmtree(SAVES)
    with tarfile.open(tmp) as t:
        t.extractall(SAVES.parent, filter="data")
    tmp.unlink()


def cmd_record(args):
    plan = f"{args.name}_record.txt"
    # The player can neither die nor be hit while recording (only the camera's path is replayed).
    lines = BOOT + SAFE + [
        'print "dsport-control: note bench-ready (press F8 at the start point)"',
        'wait 3600.0',
        f'+cp11_gameSave #/bench/{args.name}.sav',
        'print "dsport-control: bench record go"',
    ]
    (BENCH / plan).write_text("\n".join(lines) + "\n")
    p, run_dir, ctl = launch(args, plan, {"DS_BENCH_RECORD": args.name}, "record", hidden=False)
    print(f"game {p.pid}, run {run_dir}: play to the start, F8, play the route, F8, quit")
    p.wait()
    ctl.unlink(missing_ok=True)
    cam = BENCH / f"{args.name}.cam"
    print(f"recorded: {cam} ({sum(1 for _ in open(cam)) if cam.exists() else 0} frames)")


def line_path(args):
    import math
    path = []
    x0, y0, z0 = args.start
    for i in range(args.frames):
        f = i / max(1, args.frames - 1)
        # A slow 90-degree turn over the first third, then `distance` m forward along the heading.
        yaw = args.yaw + 90.0 * min(1.0, f * 3)
        d = max(0.0, f * 3 - 1) / 2 * args.distance
        r = math.radians(args.yaw + 90.0)
        path.append("wait 0.01")
        path.append(f"+SetCameraPos posX={x0 + d * math.sin(r):.3f} posY={y0:.3f} posZ={z0 + d * math.cos(r):.3f} eulerX=0.0 eulerY={yaw:.3f} eulerZ=0.0")
    return path


def route_path(args):
    """A flight through waypoints (a JSON list of [x, y, z]) at `step` m per game frame, facing
    along each leg (yaw = atan2(dx, dz), the line path's convention), turning over ~`turn` frames
    at each waypoint, pitched `pitch` degrees."""
    import math
    pts = json.loads(Path(args.route).read_text())
    path, yaw = [], None
    for (ax, ay, az), (bx, by, bz) in zip(pts, pts[1:]):
        dx, dy, dz = bx - ax, by - ay, bz - az
        n = max(1, int(math.sqrt(dx * dx + dy * dy + dz * dz) / args.step))
        want = math.degrees(math.atan2(dx, dz))
        if yaw is None:
            yaw = want
        for i in range(n):
            # Turn toward the leg's heading by the shortest way, at most 1/turn of a half turn a frame.
            d = (want - yaw + 540.0) % 360.0 - 180.0
            yaw += max(-180.0 / args.turn, min(180.0 / args.turn, d))
            f = i / n
            path.append("wait 0.01")
            path.append(f"+SetCameraPos posX={ax + dx * f:.3f} posY={ay + dy * f:.3f} posZ={az + dz * f:.3f} eulerX={args.pitch:.2f} eulerY={yaw:.3f} eulerZ=0.0")
    return path


def cmd_synth(args):
    """A scripted recording: from state S, the debug camera moves along a line (a turn, then
    forward), recorded by the same hook a player's recording uses."""
    plan = f"{args.name}_synth.txt"
    src = BENCH / f"{args.from_sav}.sav"
    if not src.exists():
        sys.exit(f"no {src}")
    shutil.copy(src, BENCH / f"{args.name}.sav")
    path = route_path(args) if args.route else line_path(args)
    lines = BOOT + [f'+cp11_gameLoad #/bench/{args.name}.sav', 'waitForLevelLoading', 'waitForResourceLoading'] + SAFE + [
        'wait 3.0', 'print "dsport-control: bench record go"'] + path + [
        'print "dsport-control: bench record stop"', '+ToggleDebugCamera', 'print "dsport-control: quit"']
    (BENCH / plan).write_text("\n".join(lines) + "\n")
    tmp = snapshot_saves()
    try:
        p, run_dir, ctl = launch(args, plan, {"DS_BENCH_RECORD": args.name}, "synth")
        try:
            p.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            os.kill(p.pid, 15)
            p.wait()
            print("timed out")
        ctl.unlink(missing_ok=True)
    finally:
        restore_saves(tmp)
    cam = BENCH / f"{args.name}.cam"
    (BENCH / ".stdout-synth").unlink(missing_ok=True)
    print(f"run {run_dir}; recorded: {cam} ({sum(1 for _ in open(cam)) if cam.exists() else 0} frames)")
    if run_dir:
        clean(run_dir)


def clean(run_dir):
    for f in run_dir.glob("*.png"):
        f.unlink()


def parse(run_dir, name):
    log = run_dir / "prism5.log"
    t = {}
    flips = {}
    hitch, causes, zones = [], {}, []
    before = None
    under = []
    for line in open(log, errors="ignore"):
        m = re.match(r"\[\s*([0-9.]+)\]", line)
        if not m:
            continue
        ms = float(m.group(1))
        n = re.search(r"control: 'note (bench-start|bench-end)' at flip (\d+)", line)
        if n:
            t[n.group(1)] = ms
            flips[n.group(1)] = int(n.group(2))
            continue
        if "bench: zone" in line and "bench-start" not in t:
            z = re.search(r"zone (0x[0-9a-f]+) pending (0x[0-9a-f]+)", line)
            before = (z.group(1), z.group(2))
            continue
        if "bench-start" not in t or "bench-end" in t:
            continue
        if "hitch: flip" in line:
            h = re.search(r"took (\d+) ms \(median (\d+)\)", line)
            hitch.append((int(h.group(1)), int(h.group(2))))
            c = re.search(r"longest: ([a-zA-Z ]+?) (\d+) ms on ([\w-]+) \(([^;]*)", line)
            if c:
                key = f"{c.group(1)} | {re.sub(r'[0-9]+', 'N', c.group(3))} | {re.sub(r'0x[0-9a-f]+|[0-9]+', 'N', c.group(4))[:70]}"
                causes[key] = causes.get(key, 0) + max(0, int(h.group(1)) - int(h.group(2)))
        elif "bench: zone" in line:
            z = re.search(r"zone (0x[0-9a-f]+) pending (0x[0-9a-f]+)", line)
            zones.append((z.group(1), z.group(2)))
        elif "audio:" in line and "underrun" in line:
            a = re.search(r"([0-9.]+) s played, ([0-9.]+) s underrun", line)
            if a:
                under.append((float(a.group(1)), float(a.group(2))))
    if "bench-start" not in t or "bench-end" not in t:
        return {"ok": False, "why": "no bench-start/bench-end notes", "run": str(run_dir)}
    if before and (not zones or zones[0] != before):
        zones.insert(0, before)
    secs = (t["bench-end"] - t["bench-start"]) / 1000
    frames = flips["bench-end"] - flips["bench-start"]
    hs = sorted((h[0] for h in hitch), reverse=True)
    k = max(1, frames // 100)
    p99 = hs[k - 1] if len(hs) >= k else None
    rec = []
    path = BENCH / f"{name}.path"
    if path.exists():
        last = None
        for l in list(open(path))[1:]:
            j = json.loads(l)
            z = (hex(j["zone"] & 0xffffffff), hex(j["pending"] & 0xffffffff))
            if z != last:
                rec.append(z)
                last = z
    top = sorted(causes.items(), key=lambda kv: -kv[1])[:6]
    return {
        "ok": True, "run": str(run_dir), "seconds": round(secs, 2), "frames": frames,
        "fps": round(frames / secs, 2) if secs else 0,
        "ge50_per_s": round(sum(1 for h in hs if h >= 50) / secs, 3),
        "ge100_per_s": round(sum(1 for h in hs if h >= 100) / secs, 3),
        "ge50": sum(1 for h in hs if h >= 50), "ge100": sum(1 for h in hs if h >= 100), "ge500": sum(1 for h in hs if h >= 500),
        "excess_ms": sum(max(0, h[0] - h[1]) for h in hitch),
        "p99_ms": p99, "worst1pct_fps": round(1000 / p99, 1) if p99 else None,
        "audio_underrun_pct": round(100 * (under[-1][1] - under[0][1]) / max(1, under[-1][0] - under[0][0]), 2) if len(under) >= 2 else None,
        "zones_match": zones == rec if rec else None, "zones": len(zones), "zones_recorded": len(rec),
        "causes": top,
    }


def paced(cam):
    """One recorded pose a game frame: an automation `wait` shorter than a frame ends on the
    next frame (lines without one all run in the same frame)."""
    out = []
    for l in cam.read_text().splitlines():
        out += ["wait 0.01", l]
    return out


def replay_plan(name, settle, frames):
    cam = BENCH / f"{name}.cam"
    sav = BENCH / f"{name}.sav"
    if not cam.exists() or not sav.exists():
        sys.exit(f"no recording {cam} / {sav}")
    plan = f"{name}_replay{'_f' if frames else ''}.txt"
    lines = BOOT + [f'+cp11_gameLoad #/bench/{name}.sav', 'waitForLevelLoading', 'waitForResourceLoading'] + SAFE + [
        f'wait {settle}', 'print "dsport-control: note bench-start"'] + (['print "dsport-control: bench frames start"'] if frames else []) + paced(cam) + [
        'print "dsport-control: note bench-end"'] + (['print "dsport-control: bench frames stop"'] if frames else []) + ['+ToggleDebugCamera', 'print "dsport-control: quit"']
    (BENCH / plan).write_text("\n".join(lines) + "\n")
    return plan


def run_once(args, name, plan, label, env, frames, timeout):
    """One replay: returns its result (also written to bench-results/<name>/<label>-<n>.json)."""
    env = dict(env)
    env.setdefault("DS_BENCH_TRACE", "1")
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tmp = snapshot_saves()
    timed_out = False
    try:
        p, run_dir, ctl = launch(args, plan, env, label)
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.kill(p.pid, 15)
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.kill(p.pid, 9)
                p.wait()
        ctl.unlink(missing_ok=True)
    finally:
        restore_saves(tmp)
    (BENCH / f".stdout-{label}").unlink(missing_ok=True)
    if not run_dir:
        return {"ok": False, "why": "no run directory", "label": label}
    n = len(list(out.glob(f"{label}-*.json")))
    if frames:
        fd = out / "frames" / f"{label}-{n}"
        fd.mkdir(parents=True, exist_ok=True)
        for f in run_dir.glob("bf_*.png"):
            shutil.move(str(f), fd / f.name)
    clean(run_dir)
    r = parse(run_dir, name)
    r.update({"label": label, "env": env, "index": n, "id": f"{label}-{n}", "wall_s": round(time.time() - t0, 1), "timed_out": timed_out, "frames_saved": frames})
    (out / f"{label}-{n}.json").write_text(json.dumps(r, indent=1))
    print(f"{label}-{n}: " + (f"{r['frames']} frames in {r['seconds']} s, >=50 ms {r['ge50']}, >=100 ms {r['ge100']}, p99 {r['p99_ms']} ms, zones match {r['zones_match']}, wall {r['wall_s']} s" if r["ok"] else r["why"]), flush=True)
    return r


def cmd_run(args):
    plan = replay_plan(args.name, args.settle, args.frames)
    env = dict(kv.split("=", 1) for kv in args.env)
    for _ in range(args.runs):
        run_once(args, args.name, plan, args.label, env, args.frames, args.timeout)


KEYS = ["fps", "ge50_per_s", "ge100_per_s", "ge500", "excess_ms", "p99_ms", "worst1pct_fps", "audio_underrun_pct"]


def summarize(rs):
    out = {}
    for k in KEYS:
        v = [r[k] for r in rs if r.get("ok") and r.get(k) is not None]
        if v:
            out[k] = {"mean": round(statistics.mean(v), 3), "sd": round(statistics.stdev(v), 3) if len(v) > 1 else None, "n": len(v)}
    return out


def build(args):
    """fastrel build (incremental: seconds when nothing changed); upscalers beside it."""
    env = dict(os.environ)
    env.setdefault("RUSTUP_HOME", str(Path("/mnt/tomb-2/Decomp/PS5/PriSm5/local-data/linux-port/toolchains/rustup")))
    env.setdefault("CARGO_TARGET_DIR", str(REPO / "target"))
    t0 = time.time()
    r = subprocess.run(["cargo", "build", "--profile", "fastrel"], cwd=REPO, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("build failed:\n" + r.stderr[-3000:])
    tdir = Path(env["CARGO_TARGET_DIR"]) / "fastrel"
    up = tdir / "upscalers"
    if not up.exists():
        for src in (REPO / "target/release/upscalers", Path("/mnt/tomb-2/Decomp/PS5/PriSm5/target/release/upscalers")):
            if src.exists():
                shutil.copytree(src, up)
                break
    print(f"build: {time.time() - t0:.0f} s", flush=True)
    return tdir / "prism5"


def cmd_ab(args):
    """Baseline and variant interleaved (A B A B ...), compared; with --frames a vdiff of B
    against A (noise floor A vs A, so at least 2 runs) and optionally a Codex review."""
    t0 = time.time()
    if not args.binary:
        args.binary = str(build(args))
    name = args.name
    plan = replay_plan(name, args.settle, args.frames)
    base_env = dict(kv.split("=", 1) for kv in args.base_env)
    var_env = dict(base_env)
    var_env.update(dict(kv.split("=", 1) for kv in args.env))
    stamp = time.strftime("%Y%m%d-%H%M%S")
    la, lb = f"ab{stamp}A", f"ab{stamp}B"
    ra, rb = [], []
    for i in range(args.runs):
        ra.append(run_once(args, name, plan, la, base_env, args.frames, args.timeout))
        rb.append(run_once(args, name, plan, lb, var_env, args.frames, args.timeout))
    sa, sb = summarize(ra), summarize(rb)
    delta = {k: round(sb[k]["mean"] - sa[k]["mean"], 3) for k in KEYS if k in sa and k in sb}
    res = {"name": name, "a": {"label": la, "env": base_env, "summary": sa, "runs": [r.get("id") for r in ra]},
           "b": {"label": lb, "env": var_env, "summary": sb, "runs": [r.get("id") for r in rb]},
           "delta_b_minus_a": delta, "zones_match": all(r.get("zones_match") for r in ra + rb),
           "causes_a": ra[0].get("causes") if ra else None, "causes_b": rb[0].get("causes") if rb else None}
    if args.frames and len(ra) >= 2 and ra[0].get("ok") and ra[1].get("ok") and rb[0].get("ok"):
        vargs = argparse.Namespace(name=name, a=ra[0]["id"], b=rb[0]["id"], noise=ra[1]["id"], grid=[16, 9], sheet=12, keep=True)
        res["vdiff"] = cmd_vdiff(vargs)
        if args.codex and res["vdiff"].get("sheets"):
            res["codex"] = codex_review(res["vdiff"], la, lb, var_env)
        if not args.keep_frames:
            for r in ra + rb:
                shutil.rmtree(RESULTS / name / "frames" / r["id"], ignore_errors=True)
    res["wall_s"] = round(time.time() - t0, 1)
    p = RESULTS / name / f"ab-{stamp}.json"
    p.write_text(json.dumps(res, indent=1))
    print(f"A/B {name}: A={base_env or 'defaults'} B={var_env} (n={args.runs} each, {res['wall_s']} s wall)")
    for k in KEYS:
        if k in sa and k in sb:
            fa, fb = sa[k], sb[k]
            sd = lambda x: f" ±{x['sd']}" if x["sd"] is not None else ""
            print(f"  {k:<20} A {fa['mean']}{sd(fa):<10} B {fb['mean']}{sd(fb):<10} delta {delta[k]}")
    if "vdiff" in res:
        v = res["vdiff"]
        print(f"  vdiff: {v['frames_over']} of {v['frames']} frames differ beyond the noise floor; runs {v['runs'][:8]}; sheets {v.get('sheets')}")
    if "codex" in res:
        print(f"  codex review: {res['codex'].get('log')}")
    print(f"  result: {p}")


def codex_review(v, la, lb, env):
    prompt = (f"These contact sheets come from a game benchmark: the same camera path replayed twice, frame-indexed. "
              f"Each row is one game frame: left = run A (baseline, label {la}), middle = run B (variant {lb}, env {env}), "
              f"right = |A-B| x4. The red box is the grid cell whose difference most exceeded the A-vs-A noise floor; "
              f"the row header gives the frame number and the difference. For each row, classify the difference as a REAL "
              f"rendering glitch (flicker, missing or stale texture, wrong mip, black/garbage block) or BENIGN variance "
              f"(particles, animation timing, TAA jitter, fog), with a one-line reason. Answer as lines 'frame N: REAL|BENIGN - reason'.")
    log = RESULTS / v["name"] / f"codex-{v['a']}-{v['b']}.txt"
    cmd = ["codex", "exec", "-m", "gpt-6.2-astra", "-c", "model_reasoning_effort=medium", "-s", "read-only"]
    for sh in v["sheets"]:
        cmd += ["-i", sh]
    cmd += ["--", prompt]
    with open(log, "w") as f:
        subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, timeout=900)
    return {"log": str(log)}


def cmd_compare(args):
    keys = ["fps", "ge50_per_s", "ge100_per_s", "ge50", "ge100", "ge500", "excess_ms", "p99_ms", "worst1pct_fps", "audio_underrun_pct"]
    rows = {}
    for lab in args.labels:
        rs = [json.loads(f.read_text()) for f in sorted((RESULTS / args.name).glob(f"{lab}-*.json"))]
        rows[lab] = [r for r in rs if r.get("ok")]
    print(f"{'metric':<20}" + "".join(f"{lab + ' (n=' + str(len(rows[lab])) + ')':>26}" for lab in args.labels))
    for k in keys:
        cells = []
        for lab in args.labels:
            v = [r[k] for r in rows[lab] if r.get(k) is not None]
            if not v:
                cells.append(f"{'-':>26}")
            elif len(v) == 1:
                cells.append(f"{v[0]:>26.3f}")
            else:
                cells.append(f"{statistics.mean(v):>14.3f} ±{statistics.stdev(v):<10.3f}")
        print(f"{k:<20}" + "".join(cells))


def cmd_vdiff(args):
    """Frames of run B against run A by game frame (each B frame against the closest of A's
    frames N-1..N+1), per grid cell mean abs difference; a cell counts when it exceeds the
    A-vs-noise-run floor of that cell (its 99th percentile over all frames, x2, at least 6).
    Writes vdiff-<a>-<b>.json and contact sheets of the worst frames (A | B | difference, the
    cell boxed)."""
    from PIL import Image, ImageChops, ImageDraw, ImageStat
    base = RESULTS / args.name / "frames"
    dirs = {k: base / getattr(args, k) for k in ("a", "b", "noise")}
    for k, d in dirs.items():
        if not d.is_dir():
            sys.exit(f"no frames {d}")
    frames = {k: {int(f.stem[3:]): f for f in d.glob("bf_*.png")} for k, d in dirs.items()}
    gx, gy = args.grid
    cache = {}

    def gray(k, i):
        key = (k, i)
        if key not in cache:
            f = frames[k].get(i)
            cache[key] = Image.open(f).convert("L") if f else None
            if len(cache) > 64:
                cache.pop(next(iter(cache)))
        return cache[key]

    def cells(x, y):
        d = ImageChops.difference(x, y)
        w, h = d.size
        return [ImageStat.Stat(d.crop((cx * w // gx, cy * h // gy, (cx + 1) * w // gx, (cy + 1) * h // gy))).mean[0] for cy in range(gy) for cx in range(gx)]

    def best(k, i, other):
        """The cells of frame i of `other` against the closest of k's frames i-1..i+1."""
        y = gray(other, i)
        if y is None:
            return None
        cands = [cells(gray(k, j), y) for j in (i - 1, i, i + 1) if gray(k, j) is not None and gray(k, j).size == y.size]
        return min(cands, key=sum) if cands else None

    common = sorted(set(frames["a"]) & set(frames["b"]) & set(frames["noise"]))
    if not common:
        sys.exit("no common frames")
    noise = [best("a", i, "noise") for i in common]
    ncell = len(noise[0])
    floor = []
    for c in range(ncell):
        v = sorted(n[c] for n in noise if n)
        floor.append(max(6.0, 2 * v[min(len(v) - 1, int(0.99 * len(v)))]))
    hits = []
    for i in common:
        d = best("a", i, "b")
        if not d:
            continue
        over = [(d[c] / floor[c], c) for c in range(ncell) if d[c] > floor[c]]
        if over:
            r, c = max(over)
            hits.append({"frame": i, "cells": len(over), "worst_ratio": round(r, 2), "worst_cell": [c % gx, c // gx], "worst_diff": round(d[c], 1), "floor": round(floor[c], 1)})
    out = RESULTS / args.name
    res = {"a": args.a, "b": args.b, "noise": args.noise, "frames": len(common), "frames_over": len(hits), "hits": hits}
    (out / f"vdiff-{args.a}-{args.b}.json").write_text(json.dumps(res, indent=1))
    print(f"{len(hits)} of {len(common)} frames of {args.b} differ from {args.a} beyond the {args.a}-vs-{args.noise} floor")
    worst = sorted(hits, key=lambda h: -h["worst_ratio"])[: args.sheet]
    # Runs of consecutive frames (a flicker shows as short runs; a lasting change as long ones).
    runs, cur = [], []
    for h in hits:
        if cur and h["frame"] != cur[-1] + 1:
            runs.append(cur); cur = []
        cur.append(h["frame"])
    if cur:
        runs.append(cur)
    print("runs of differing frames (first..last, length): " + ", ".join(f"{r[0]}..{r[-1]} ({len(r)})" for r in runs[:20]))
    sheets = []
    for n0 in range(0, len(worst), 4):
        group = worst[n0:n0 + 4]
        tiles = []
        for h in group:
            i = h["frame"]
            a = Image.open(frames["a"][i]).convert("RGB")
            b = Image.open(frames["b"][i]).convert("RGB")
            w, hgt = a.size
            diff = ImageChops.difference(a, b).point(lambda v: min(255, v * 4))
            cx, cy = h["worst_cell"]
            box = (cx * w // gx, cy * hgt // gy, (cx + 1) * w // gx, (cy + 1) * hgt // gy)
            row = Image.new("RGB", (3 * w, hgt + 18), "black")
            for k, im in enumerate((a, b, diff)):
                im = im.copy(); ImageDraw.Draw(im).rectangle(box, outline=(255, 0, 0), width=2)
                row.paste(im, (k * w, 18))
            ImageDraw.Draw(row).text((4, 2), f"frame {i}: A={args.a} | B={args.b} | |A-B|x4; cell {cx},{cy} diff {h['worst_diff']} (floor {h['floor']})", fill=(255, 255, 0))
            tiles.append(row)
        sheet = Image.new("RGB", (tiles[0].width, sum(t.height for t in tiles)), "black")
        y = 0
        for t in tiles:
            sheet.paste(t, (0, y)); y += t.height
        p = out / f"vdiff-{args.a}-{args.b}-{n0 // 4}.png"
        sheet.save(p)
        sheets.append(p)
    print("contact sheets: " + " ".join(str(p) for p in sheets))
    res.update({"name": args.name, "sheets": [str(p) for p in sheets], "runs": [[r[0], r[-1]] for r in runs]})
    (out / f"vdiff-{args.a}-{args.b}.json").write_text(json.dumps(res, indent=1))
    if not args.keep:
        for k in ("b",):
            shutil.rmtree(dirs[k])
        print(f"deleted the frames of {args.b} (A and the noise run kept for further comparisons; delete them with --keep off on their last use)")
    return res


def fullscreen_on_headless(pid, timeout=90.0):
    """Fullscreen the game's window on its headless output by address (no focus change): the
    window opens floating at 1100x760 there, and the game renders at the window's size."""
    end = time.time() + timeout
    while time.time() < end:
        try:
            clients = json.loads(subprocess.run(["hyprctl", "clients", "-j"], capture_output=True, text=True, timeout=5).stdout or "[]")
        except Exception:
            clients = []
        for c in clients:
            if c.get("pid") == pid:
                time.sleep(1.0)  # let SDL finish mapping
                lua = "hl.dispatch(hl.dsp.window.fullscreen({ window = 'address:%s', mode = 'fullscreen', action = 'set' }))" % c["address"]
                subprocess.run(["hyprctl", "eval", lua], capture_output=True, timeout=5)
                return
        time.sleep(0.5)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--binary")
    a.add_argument("--visible", action="store_true", help="open on the user's screen (no SDL_APP_ID)")
    a.add_argument("--res", choices=["4k", "2k"], default="4k", help="the headless output to run on (dsbench4k / dsbench2k)")
    s = a.add_subparsers(dest="cmd", required=True)
    r = s.add_parser("record"); r.add_argument("name")
    y = s.add_parser("synth"); y.add_argument("name"); y.add_argument("--from-sav", required=True); y.add_argument("--frames", type=int, default=1800)
    y.add_argument("--start", type=float, nargs=3, default=[-15.49, 31.75, 29.03]); y.add_argument("--yaw", type=float, default=28.61)
    y.add_argument("--distance", type=float, default=60.0); y.add_argument("--timeout", type=int, default=300)
    y.add_argument("--route", help="JSON list of [x, y, z] waypoints (flies them instead of the line path)")
    y.add_argument("--step", type=float, default=0.25, help="route: metres per game frame")
    y.add_argument("--turn", type=float, default=30.0, help="route: frames for a half turn")
    y.add_argument("--pitch", type=float, default=-5.0)
    u = s.add_parser("run"); u.add_argument("name"); u.add_argument("--runs", type=int, default=3); u.add_argument("--label", required=True)
    u.add_argument("--env", action="append", default=[]); u.add_argument("--timeout", type=int, default=600); u.add_argument("--settle", default="10.0")
    u.add_argument("--frames", action="store_true", help="save every frame of the replay, reduced (DS_BENCH_FRAMES_SCALE, default 8): for vdiff; timings of such runs are not comparable")
    v = s.add_parser("vdiff"); v.add_argument("name"); v.add_argument("a"); v.add_argument("b"); v.add_argument("--noise", required=True, help="a second run like A: the A-vs-A noise floor")
    v.add_argument("--grid", type=int, nargs=2, default=[16, 9]); v.add_argument("--sheet", type=int, default=12); v.add_argument("--keep", action="store_true")
    b = s.add_parser("ab", help="baseline vs variant, interleaved, one command")
    b.add_argument("--name", default=os.environ.get("DS_BENCH_NAME", "synth60")); b.add_argument("--env", action="append", default=[], help="the variant's K=V")
    b.add_argument("--base-env", action="append", default=[], help="K=V for both arms"); b.add_argument("--runs", type=int, default=2)
    b.add_argument("--frames", action="store_true"); b.add_argument("--codex", action="store_true"); b.add_argument("--keep-frames", action="store_true")
    b.add_argument("--settle", default="10.0"); b.add_argument("--timeout", type=int, default=240)
    c = s.add_parser("compare"); c.add_argument("name"); c.add_argument("labels", nargs="+")
    args = a.parse_args()
    if getattr(args, "name", None):
        check_name(args.name)
    {"record": cmd_record, "synth": cmd_synth, "run": cmd_run, "compare": cmd_compare, "vdiff": cmd_vdiff, "ab": cmd_ab}[args.cmd](args)


if __name__ == "__main__":
    main()
