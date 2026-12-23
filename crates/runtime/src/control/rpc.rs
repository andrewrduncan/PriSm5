//! JSON-RPC 2.0 over a Unix socket (`--rpc <path>` or `DS_LINUX_RPC=<path>`; off by default):
//! the control channel's commands as methods that answer, and a few queries for a driving agent
//! (`docs/linux-control.md`). One request a line, one response a line (newline-delimited JSON).
//!
//! The socket's threads only read and parse: every request runs in `poll`, on the supervising
//! thread's loop where the control file is read too, so a command runs where it does from the
//! control file. Requests that wait (`shot`, `wait_flips`) stay pending there, the loop going on.

use crate::{gpu, hle, log};
use parking_lot::Mutex;
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{Duration, Instant};

const PARSE_ERROR: i64 = -32700;
const INVALID_REQUEST: i64 = -32600;
const METHOD_NOT_FOUND: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;
/// A control command's error (`data.log`: what it logged).
const COMMAND_FAILED: i64 = -32000;
/// A waiting request's time ran out.
const TIMED_OUT: i64 = -32001;

type Conn = Arc<Mutex<UnixStream>>;

struct Job {
    id: Option<Value>,
    method: String,
    params: Value,
    conn: Conn,
}

enum Wait {
    Shot { name: String, path: PathBuf, flip: u64 },
    Flips { target: u64 },
}

struct Pending {
    id: Option<Value>,
    conn: Conn,
    wait: Wait,
    deadline: Instant,
}

static ON: AtomicBool = AtomicBool::new(false);
static JOBS: Mutex<Vec<Job>> = Mutex::new(Vec::new());
static SOCKET: Mutex<Option<PathBuf>> = Mutex::new(None);

struct State {
    pending: Vec<Pending>,
    /// (when, flips) about every 50 ms over the last 2 s (`fps`).
    samples: VecDeque<(Instant, u64)>,
    started: Option<Instant>,
    shots: u32,
}
static STATE: Mutex<State> = Mutex::new(State { pending: Vec::new(), samples: VecDeque::new(), started: None, shots: 0 });

/// Methods other than the control commands (`control::COMMANDS`; their `status` is `command`
/// with the line `status`).
pub const QUERIES: &[&str] = &["methods", "command", "status", "pipeline_misses", "shot", "wait_flips", "log", "quit"];

/// Binds the socket (a stale socket file at the path is replaced) and starts accepting.
pub fn start(path: &Path) -> Result<(), String> {
    use std::os::unix::fs::{FileTypeExt, PermissionsExt};
    if let Ok(m) = std::fs::symlink_metadata(path) {
        if !m.file_type().is_socket() { return Err(format!("{}: exists and is not a socket", path.display())); }
        std::fs::remove_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    let listener = UnixListener::bind(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    *SOCKET.lock() = Some(path.to_path_buf());
    STATE.lock().started = Some(Instant::now());
    log::tap_on();
    ON.store(true, Relaxed);
    std::thread::Builder::new().name("rpc-accept".into()).spawn(move || {
        log::set_thread_name("rpc-accept");
        for stream in listener.incoming() {
            match stream {
                Ok(s) => { let _ = std::thread::Builder::new().name("rpc-conn".into()).spawn(move || serve(s)); }
                Err(e) => { warn!("rpc: accept: {e}"); std::thread::sleep(Duration::from_millis(100)); }
            }
        }
    }).map_err(|e| e.to_string())?;
    info!("rpc: JSON-RPC 2.0 on {} ({} methods)", path.display(), QUERIES.len() + crate::control::COMMANDS.len());
    Ok(())
}

/// Removes the socket file (shutdown).
pub fn stop() {
    if let Some(p) = SOCKET.lock().take() { let _ = std::fs::remove_file(p); }
}

fn serve(stream: UnixStream) {
    log::set_thread_name("rpc-conn");
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    let Ok(read) = stream.try_clone() else { return };
    let conn: Conn = Arc::new(Mutex::new(stream));
    for line in BufReader::new(read).lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() { continue; }
        match parse(&line) {
            Ok((id, method, params)) => JOBS.lock().push(Job { id, method, params, conn: conn.clone() }),
            Err((id, code, msg)) => send(&conn, &Some(id), Err((code, msg, Value::Null))),
        }
    }
}

/// A request line: (id: None for a notification, method, params).
fn parse(line: &str) -> Result<(Option<Value>, String, Value), (Value, i64, String)> {
    let v: Value = serde_json::from_str(line).map_err(|e| (Value::Null, PARSE_ERROR, format!("parse error: {e}")))?;
    if v.is_array() { return Err((Value::Null, INVALID_REQUEST, "batches are not supported".into())); }
    let id = v.get("id").cloned();
    let bad = |m: &str| (id.clone().unwrap_or(Value::Null), INVALID_REQUEST, m.to_string());
    if v.get("jsonrpc").and_then(Value::as_str) != Some("2.0") { return Err(bad("jsonrpc must be \"2.0\"")); }
    let method = v.get("method").and_then(Value::as_str).ok_or_else(|| bad("method must be a string"))?.to_string();
    Ok((id, method, v.get("params").cloned().unwrap_or(Value::Null)))
}

fn send(conn: &Conn, id: &Option<Value>, r: Result<Value, (i64, String, Value)>) {
    let Some(id) = id else { return }; // a notification
    let msg = match r {
        Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
        Err((code, message, data)) => {
            let mut e = json!({"code": code, "message": message});
            if !data.is_null() { e["data"] = data; }
            json!({"jsonrpc": "2.0", "id": id, "error": e})
        }
    };
    let mut s = conn.lock();
    let _ = s.write_all(format!("{msg}\n").as_bytes()).and_then(|_| s.flush());
}

/// A control command's line from a method and its params: a string (`"cross 10"`), an array of
/// strings and numbers (`["cross", 10]`), or `{"args": <either>}`; none for no arguments.
pub fn command_line(method: &str, params: &Value) -> Result<String, String> {
    let params = match params { Value::Object(m) => m.get("args").cloned().unwrap_or(Value::Null), p => p.clone() };
    let word = |v: &Value| match v {
        Value::String(s) => Ok(s.clone()),
        Value::Number(n) => Ok(n.to_string()),
        Value::Bool(b) => Ok(b.to_string()),
        _ => Err("arguments must be strings or numbers".to_string()),
    };
    let args = match &params {
        Value::Null => String::new(),
        Value::Array(a) => a.iter().map(word).collect::<Result<Vec<_>, _>>()?.join(" "),
        v => word(v)?,
    };
    if args.contains('\n') { return Err("arguments must be one line".into()); }
    Ok(if args.trim().is_empty() { method.to_string() } else { format!("{method} {}", args.trim()) })
}

fn flips() -> u64 { gpu::FRAMES.load(Relaxed) }

/// Flips a second over the last second (the samples' span nearest one second).
fn fps(samples: &VecDeque<(Instant, u64)>) -> Option<f64> {
    let &(t1, f1) = samples.back()?;
    let &(t0, f0) = samples.iter().find(|(t, _)| t1.duration_since(*t) <= Duration::from_millis(1000))?;
    let dt = t1.duration_since(t0).as_secs_f64();
    (dt >= 0.25).then(|| (f1 - f0) as f64 / dt)
}

fn pairs(v: Vec<(&'static str, u64)>) -> Value {
    Value::Object(v.into_iter().map(|(k, n)| (k.to_string(), json!(n))).collect())
}

/// Runs the queued requests and finishes the waiting ones; the supervising thread's loop.
pub fn poll() {
    if !ON.load(Relaxed) { return; }
    {
        let mut st = STATE.lock();
        let now = Instant::now();
        if st.samples.back().is_none_or(|(t, _)| now.duration_since(*t) >= Duration::from_millis(50)) {
            st.samples.push_back((now, flips()));
            while st.samples.front().is_some_and(|(t, _)| now.duration_since(*t) > Duration::from_secs(2)) { st.samples.pop_front(); }
        }
    }
    let jobs = std::mem::take(&mut *JOBS.lock());
    for job in jobs { run(job); }
    let mut st = STATE.lock();
    let now = Instant::now();
    let mut i = 0;
    while i < st.pending.len() {
        let p = &st.pending[i];
        let done = match &p.wait {
            Wait::Flips { target } => (flips() >= *target).then(|| Ok(json!({"flip": flips()}))),
            Wait::Shot { name, path, flip } => {
                let taken = hle::libs::videoout::SHOT_REQUEST.lock().as_deref() != Some(name.as_str());
                if taken && hle::libs::videoout::shots_idle() {
                    Some(if path.is_file() {
                        Ok(json!({"path": path.display().to_string(), "requested_at_flip": flip}))
                    } else {
                        Err((COMMAND_FAILED, "the screenshot was not written (the log tells why)".to_string(), Value::Null))
                    })
                } else { None }
            }
        };
        let done = done.or_else(|| (now >= p.deadline).then(|| Err((TIMED_OUT, "timed out".to_string(), json!({"flip": flips()})))));
        match done {
            Some(r) => { let p = st.pending.swap_remove(i); send(&p.conn, &p.id, r); }
            None => i += 1,
        }
    }
}

fn run(job: Job) {
    let Job { id, method, params, conn } = job;
    let ms = |k: &str, d: u64| params.get(k).and_then(Value::as_u64).unwrap_or(d);
    let r: Result<Value, (i64, String, Value)> = match method.as_str() {
        "methods" => Ok(json!({"queries": QUERIES, "commands": crate::control::COMMANDS})),
        "status" => {
            let st = STATE.lock();
            Ok(json!({
                "flip": flips(),
                "fps": fps(&st.samples),
                "uptime_s": st.started.map(|t| t.elapsed().as_secs_f64()),
                "heartbeat": pairs(crate::heartbeat_counters()),
                "play": pairs(crate::play_counters()),
                "run_dir": crate::run_dir().map(|p| p.display().to_string()),
            }))
        }
        "pipeline_misses" => {
            let r = gpu::pcache::reuse_report();
            let keys = ["missing", "binary_refused", "invalid", "other_driver", "other_code", "source_create_calls", "source_create_ms", "source_create_active", "events"];
            Ok(Value::Object(keys.iter().map(|k| (k.to_string(), r.get(*k).cloned().unwrap_or(Value::Null))).collect()))
        }
        "log" => {
            // `{"cursor": n}`: the log lines since line n of the tap (from the RPC server's start).
            let (lines, cursor) = log::tap_read(ms("cursor", 0));
            let max = ms("max", 500) as usize;
            let skip = lines.len().saturating_sub(max);
            Ok(json!({"lines": &lines[skip..], "cursor": cursor}))
        }
        "shot" => {
            if !crate::gpu::hal::ready() || !(gpu::exec::enabled() || gpu::backend::native()) {
                Err((COMMAND_FAILED, "no GPU execution in this run (headless): no screenshots".into(), Value::Null))
            } else if let Some(dir) = crate::run_dir() {
                let n = { let mut st = STATE.lock(); st.shots += 1; st.shots };
                let given = params.get("name").and_then(Value::as_str).or(params.as_str()).unwrap_or("");
                let mut name: String = given.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-').collect();
                if name.is_empty() { name = format!("rpc-{n:03}"); }
                let path = dir.join(format!("{name}.png"));
                let _ = std::fs::remove_file(&path);
                *hle::libs::videoout::SHOT_REQUEST.lock() = Some(name.clone());
                info!("control: rpc shot {name} at flip {}", flips());
                let deadline = Instant::now() + Duration::from_millis(ms("timeout_ms", 15_000));
                STATE.lock().pending.push(Pending { id, conn, wait: Wait::Shot { name, path, flip: flips() }, deadline });
                return;
            } else {
                Err((COMMAND_FAILED, "no run directory".into(), Value::Null))
            }
        }
        "wait_flips" => {
            let n = params.get("n").and_then(Value::as_u64).or(params.as_u64()).or_else(|| params.get(0).and_then(Value::as_u64));
            match n {
                Some(n) if n <= 100_000 => {
                    let deadline = Instant::now() + Duration::from_millis(ms("timeout_ms", 60_000));
                    STATE.lock().pending.push(Pending { id, conn, wait: Wait::Flips { target: flips() + n }, deadline });
                    return;
                }
                _ => Err((INVALID_PARAMS, "wait_flips needs {\"n\": 0..100000} (optional timeout_ms, default 60000)".into(), Value::Null)),
            }
        }
        "quit" => {
            info!("control: rpc quit at flip {}", flips());
            send(&conn, &id, Ok(json!({"quitting": true, "flip": flips()})));
            crate::shutdown(0);
        }
        "command" => match params.get("line").and_then(Value::as_str).or(params.as_str()) {
            Some(line) if !line.contains('\n') => {
                let cmd = line.split_whitespace().next().unwrap_or("");
                if cmd == "quit" { return run(Job { id, method: "quit".into(), params: Value::Null, conn }); }
                outcome(crate::control::run_line(line.trim()))
            }
            _ => Err((INVALID_PARAMS, "command needs {\"line\": \"<control line>\"}".into(), Value::Null)),
        },
        m if crate::control::COMMANDS.contains(&m) => match command_line(m, &params) {
            Ok(line) => outcome(crate::control::run_line(&line)),
            Err(e) => Err((INVALID_PARAMS, e, Value::Null)),
        },
        m => Err((METHOD_NOT_FOUND, format!("no method '{m}' (see `methods`)"), Value::Null)),
    };
    send(&conn, &id, r);
}

fn outcome(r: Result<Vec<String>, (String, Vec<String>)>) -> Result<Value, (i64, String, Value)> {
    match r {
        Ok(log) => Ok(json!({"ok": true, "log": log})),
        Err((e, log)) => Err((COMMAND_FAILED, e, json!({"log": log}))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_lines_from_params() {
        assert_eq!(command_line("press", &json!("cross 10")).unwrap(), "press cross 10");
        assert_eq!(command_line("press", &json!(["cross", 10])).unwrap(), "press cross 10");
        assert_eq!(command_line("stick", &json!({"args": ["l", 0, -127, 500]})).unwrap(), "stick l 0 -127 500");
        assert_eq!(command_line("dump", &Value::Null).unwrap(), "dump");
        assert_eq!(command_line("dump", &json!({})).unwrap(), "dump");
        assert!(command_line("note", &json!("a\nquit")).is_err());
        assert!(command_line("note", &json!([{"x": 1}])).is_err());
    }

    #[test]
    fn requests_parse_or_name_their_error() {
        let (id, m, p) = parse(r#"{"jsonrpc":"2.0","id":7,"method":"press","params":"up"}"#).unwrap();
        assert_eq!((id, m.as_str(), p), (Some(json!(7)), "press", json!("up")));
        let (id, _, p) = parse(r#"{"jsonrpc":"2.0","method":"note"}"#).unwrap();
        assert_eq!((id, p), (None, Value::Null));
        assert_eq!(parse("{").unwrap_err().1, PARSE_ERROR);
        assert_eq!(parse("[]").unwrap_err().1, INVALID_REQUEST);
        assert_eq!(parse(r#"{"id":1,"method":"x"}"#).unwrap_err().1, INVALID_REQUEST);
    }

    #[test]
    fn fps_over_the_last_second() {
        let t = Instant::now();
        let s: VecDeque<_> = (0..=30).map(|i| (t + Duration::from_millis(50 * i), 3 * i)).collect();
        // The last second: 20 samples of 3 flips in 1.0 s.
        assert!((fps(&s).unwrap() - 60.0).abs() < 1e-6);
        assert_eq!(fps(&VecDeque::from([(t, 5)])), None);
    }

    #[test]
    fn every_command_is_a_method_and_none_shadows_a_query_but_status_shot_quit() {
        for q in QUERIES {
            if crate::control::COMMANDS.contains(q) { assert!(["status", "shot", "quit"].contains(q), "{q}"); }
        }
    }
}
