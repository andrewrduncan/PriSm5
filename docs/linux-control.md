# Linux control: control file, JSON-RPC socket, MCP server

Development tools for driving and inspecting a running game without a person at the pad:
press buttons, walk, take screenshots, read counters. All of it is off unless asked for.

| Layer | Turn on | What it is |
| --- | --- | --- |
| Control file | `--control <file>` | Text lines appended to a file, as on Windows |
| JSON-RPC 2.0 | `--rpc <socket>` or `DS_LINUX_RPC=<socket>` | The same commands as methods with results, plus queries |
| MCP server | `tools/prism5-mcp/prism5_mcp.py` | The socket's methods as MCP tools (stdio) |

The commands live in `crates/runtime/src/control.rs`, shared by Windows (`windows_main.rs`)
and Linux (`linux_main.rs`). Both run them on the supervising thread's loop, the place the
control file is polled: every 250 ms on Windows, every loop turn (about 5 ms) on Linux. The
socket's threads only parse requests and queue them for that loop, so a command from the
socket runs where it does from the file.

## 1. The control file

```sh
DS_READONLY_ROOTS=/path/to/game-root target/release/prism5 --app /path/to/PPSA01341-app0 --control /tmp/ds.ctl &
echo "press cross" >> /tmp/ds.ctl
echo "shot title" >> /tmp/ds.ctl     # -> <run dir>/title.png
echo "quit" >> /tmp/ds.ctl
```

Complete lines appended since the last poll run in order; `#` lines are comments; a truncated
file starts over. Each line logs `control: '<line>' at flip <n>` or a warning with its error.
The full list and their arguments are in the doc comment above `poll_file` in `control.rs`.
The ones a driving agent uses most:

| Command | Does |
| --- | --- |
| `press <buttons> [hold]` | Pad buttons, `+`-joined (`cross`, `ls_up+r1`); hold in flips (default 6) or `4s`, `300ms` |
| `stick l\|r <x> <y> [ms]` | A stick held at a tilt (-128..127 from the centre, y down; default 1000 ms) |
| `key <input> [ms]` | A keyboard key by its `controls.txt` name (default 200 ms) |
| `walktest <x> <y> <ms> [name]` | The left stick held, the player's speed logged |
| `shot <name>`, `burst <name> <n> ...` | Screenshots of the next flip(s) into the run directory |
| `cam`, `uistack`, `gamestep` | Camera controllers, the UI stack, frame steps |
| `find`, `find32`, `scan32`, `findstr`, `peek`, `poke`, `mem` | Guest memory search, read, write, dump |
| `convar`, `convars`, `pcset`, `pcstate` | PC settings and their console variables |
| `panel open\|close\|toggle\|up\|down\|left\|right\|apply\|back\|state` | The Advanced Settings panel, as a controller moves in it (`state` logs its rows) |
| `probe`, `emucheck`, `itemcensus`, `dump`, `capture` | GPU diagnosis |
| `fds` | Open files: the process's host file descriptors, the guest's open files, and the game's package files held open (at most 256) and reopened |
| `note <text>` | A marker in the log |
| `quit` | Orderly shutdown |

On the Mac `watch <hex>[,<hex>...] [=<hex value>]` (up to 4) finds the guest code that stores to an address by hardware watchpoints; `watch off` logs each writer with its registers. `scan32 <hex | f1.5 | ?>...` searches the memory that is present, without bringing any in.

Windows-only on Linux (they answer with an error): `watch` (DR0-3 hardware watchpoints) and
`breaklog` (logging breakpoints). `wsinfo` reports the resident set from `/proc`.

## 2. JSON-RPC 2.0 on a Unix socket

```sh
DS_READONLY_ROOTS=/path/to/game-root target/release/prism5 --app /path/to/PPSA01341-app0 --rpc "$XDG_RUNTIME_DIR/prism5.sock"
```

The socket (mode 0600) replaces a stale socket at the same path and is removed at shutdown.
It is refused inside the game tree or a `DS_READONLY_ROOTS` root. Requests and responses are
one JSON object a line. Batches are not supported. Notifications (no `id`) run without a reply.

Every control command is a method of the same name. Its `params` are the line's arguments,
given as a string (`"cross 10"`), an array (`["cross", 10]`) or `{"args": ...}`. The result is
`{"ok": true, "log": [...]}`: the lines the command logged while it ran, such as the `find`
hits or the `cam` report. A failing command answers with error `-32000`, its message, and
`data.log`.

Queries and methods with their own results:

| Method | Params | Result |
| --- | --- | --- |
| `status` | | `flip`, `fps` (over the last second), `uptime_s`, `heartbeat` (flips, submits, draws, dispatches, faults), `play` (the "Linux play:" counters), `run_dir` |
| `pipeline_misses` | | `missing`, `binary_refused`, `invalid`, `other_driver`, `other_code`, `source_create_*`, `events` (pcache's reuse events this run, at most 256) |
| `shot` | `{"name"?, "timeout_ms"?}` | `{"path", "requested_at_flip"}` once the PNG is written (default name `rpc-NNN`; timeout 15 s; an error in `--headless`) |
| `wait_flips` | `{"n", "timeout_ms"?}` or `n` | `{"flip"}` once `n` more flips have happened (timeout 60 s) |
| `log` | `{"cursor"?, "max"?}` | `{"lines", "cursor"}`: log lines since the cursor (counted from the server's start; the last 500 by default) |
| `command` | `{"line"}` | Runs a raw control line, for example `status` (the text status report) |
| `methods` | | `{"queries", "commands"}` |
| `quit` | | `{"quitting": true}`, sent before the process exits |

`shot` and `wait_flips` wait without holding the loop; other requests are answered meanwhile.
Error codes: `-32700` parse, `-32600` invalid request, `-32601` unknown method, `-32602` bad
params, `-32000` command failed, `-32001` timed out.

A quick check without MCP:

```sh
printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"status"}' | socat - UNIX-CONNECT:"$XDG_RUNTIME_DIR/prism5.sock"
```

## 3. MCP server

`tools/prism5-mcp/prism5_mcp.py` is a stdio MCP server that uses only the Python 3.9+
standard library. It connects to the socket at `PRISM5_RPC`, which defaults to
`$XDG_RUNTIME_DIR/prism5.sock`. It connects on the first tool call and reconnects after a
failure, so it can start before the game.

Its tools are `status`, `pipeline_misses`, `shot`, `wait_flips`, `press`, `stick`, `key`,
`note`, `log`, `command` (any control line), `methods` and `quit`. To also get every
control command as its own tool, which is about 100 more, set `PRISM5_MCP_ALL_COMMANDS=1`
while the game runs.

Register it with Claude Code:

```sh
claude mcp add prism5 --env PRISM5_RPC="$XDG_RUNTIME_DIR/prism5.sock" -- python3 "$PWD/tools/prism5-mcp/prism5_mcp.py"
```

Or with any client's `mcpServers` configuration:

```json
{"mcpServers": {"prism5": {"command": "python3", "args": ["/path/to/PriSm5/tools/prism5-mcp/prism5_mcp.py"],
  "env": {"PRISM5_RPC": "/run/user/1000/prism5.sock"}}}}
```

A typical loop: `status` until `fps` is steady, then `press`/`stick`, `wait_flips` for the
input to take effect, and `shot` to look. Screenshots are 4K PNGs of about 18 MB in the run
directory (`~/.cache/PriSm5/linux-runs/<stamp>-<pid>/`); delete the run directories after
use.

Tests: `cargo test -p prism5 control::rpc` covers the request parsing and parameters;
`python3 -m unittest tools/prism5-mcp/test_prism5_mcp.py` tests the MCP server
against a fake socket.
