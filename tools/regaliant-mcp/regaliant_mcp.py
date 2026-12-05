#!/usr/bin/env python3
"""Regaliant MCP server (stdio): the Linux build's JSON-RPC control socket as MCP tools.

Start the game with `--rpc <socket>` (or DS_LINUX_RPC=<socket>), then run this server with
REGALIANT_RPC=<socket> (default: $XDG_RUNTIME_DIR/regaliant.sock). Python 3.9+, standard library
only. See docs/linux-control.md.
"""

import json
import os
import socket
import sys

PROTOCOL = "2025-06-18"
SOCKET = os.environ.get("REGALIANT_RPC") or os.path.join(os.environ.get("XDG_RUNTIME_DIR", "/tmp"), "regaliant.sock")


class Rpc:
    """One connection to the game's socket, opened on first use and again after a failure."""

    def __init__(self, path):
        self.path, self.sock, self.buf, self.next_id = path, None, b"", 1

    def call(self, method, params=None, timeout=30.0):
        if self.sock is None:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.connect(self.path)
            self.sock, self.buf = s, b""
        rid, self.next_id = self.next_id, self.next_id + 1
        req = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            req["params"] = params
        try:
            self.sock.settimeout(timeout)
            self.sock.sendall((json.dumps(req) + "\n").encode())
            while True:
                while b"\n" in self.buf:
                    line, self.buf = self.buf.split(b"\n", 1)
                    msg = json.loads(line)
                    if msg.get("id") == rid:
                        return msg
                chunk = self.sock.recv(1 << 16)
                if not chunk:
                    raise ConnectionError("the game closed the socket")
                self.buf += chunk
        except BaseException:
            self.sock.close()
            self.sock = None
            raise


def obj(props=None, required=()):
    return {"type": "object", "properties": props or {}, "required": list(required)}


ARGS = {"args": {"type": "string", "description": "The command's arguments as on a control line"}}

# (tool name, RPC method, description, input schema, params builder)
TOOLS = [
    ("status", "status", "Flip number, fps over the last second, play/heartbeat counters, run directory.", obj(), lambda a: None),
    ("pipeline_misses", "pipeline_misses", "Pipeline-store misses this run: counters and pcache events (key, fingerprint, reason).", obj(), lambda a: None),
    ("shot", "shot", "Screenshot of the next presented flip; returns the PNG path once written (needs a GPU run, not --headless).",
     obj({"name": {"type": "string", "description": "File name without .png (letters, digits, _ -)"}, "timeout_ms": {"type": "integer"}}),
     lambda a: {k: a[k] for k in ("name", "timeout_ms") if k in a}),
    ("wait_flips", "wait_flips", "Wait until n more frames have flipped; returns the flip number.",
     obj({"n": {"type": "integer", "minimum": 0}, "timeout_ms": {"type": "integer"}}, ["n"]), lambda a: {k: a[k] for k in ("n", "timeout_ms") if k in a}),
    ("press", "press", "Press pad buttons: e.g. 'cross', 'down 10' (hold in flips, default 6), 'ls_up+r1 4s', 'options 300ms'.",
     obj({"buttons": {"type": "string"}, "hold": {"type": "string", "description": "Flips, or a duration like 4s / 300ms"}}, ["buttons"]),
     lambda a: " ".join(str(x) for x in (a["buttons"], a.get("hold")) if x not in (None, ""))),
    ("stick", "stick", "Hold a stick at a tilt (-128..127 from centre, y down) for ms (default 1000).",
     obj({"side": {"type": "string", "enum": ["l", "r"]}, "x": {"type": "integer"}, "y": {"type": "integer"}, "ms": {"type": "integer"}}, ["side", "x", "y"]),
     lambda a: [a["side"], a["x"], a["y"]] + ([a["ms"]] if "ms" in a else [])),
    ("key", "key", "Hold a keyboard key or mouse button by its controls.txt name (e.g. W, Mouse1) for ms (default 200).",
     obj({"input": {"type": "string"}, "ms": {"type": "integer"}}, ["input"]), lambda a: [a["input"]] + ([a["ms"]] if "ms" in a else [])),
    ("mouse", "mouse", "Mouse motion in counts.", obj({"dx": {"type": "integer"}, "dy": {"type": "integer"}}, ["dx", "dy"]), lambda a: [a["dx"], a["dy"]]),
    ("note", "note", "Write a marker line into the game log.", obj({"text": {"type": "string"}}, ["text"]), lambda a: a["text"]),
    ("log", "log", "Game log lines since a cursor (from the RPC server's start); returns lines and the next cursor.",
     obj({"cursor": {"type": "integer"}, "max": {"type": "integer"}}), lambda a: {k: a[k] for k in ("cursor", "max") if k in a}),
    ("command", "command", "Run any control line (press, key, stick, mouse, burst, dump, find, find32, findstr, peek, poke, mem, cam, convar, "
     "convars, pcset, probe, emucheck, walktest, itemcensus, stacks, status (text report), ...); returns what it logged. List: the methods tool.",
     obj({"line": {"type": "string"}}, ["line"]), lambda a: {"line": a["line"]}),
    ("methods", "methods", "The RPC server's queries and control commands.", obj(), lambda a: None),
    ("quit", "quit", "Orderly shutdown of the game.", obj(), lambda a: None),
]


def all_command_tools(rpc):
    """REGALIANT_MCP_ALL_COMMANDS=1: every control command as its own tool too."""
    have = {t[0] for t in TOOLS}
    cmds = rpc.call("methods").get("result", {}).get("commands", [])
    return [(c, c, f"Control command '{c}' (docs/linux-control.md).", obj(ARGS), lambda a: a.get("args"))
            for c in cmds if c not in have]


def text(s, error=False):
    return {"content": [{"type": "text", "text": s}], "isError": error}


def call_tool(rpc, tools, name, args):
    t = tools.get(name)
    if t is None:
        return text(f"unknown tool {name}", True)
    _, method, _, _, build = t
    params = build(args or {})
    timeout = 30.0 + (args or {}).get("timeout_ms", 60_000 if method == "wait_flips" else 15_000) / 1000.0
    try:
        msg = rpc.call(method, params, timeout)
    except (OSError, ConnectionError, ValueError) as e:
        if method == "quit" and isinstance(e, ConnectionError):
            return text(json.dumps({"quitting": True}))
        return text(f"cannot reach the game at {rpc.path}: {e}", True)
    if "error" in msg:
        return text(json.dumps(msg["error"], indent=1), True)
    return text(json.dumps(msg.get("result"), indent=1))


def main():
    rpc = Rpc(SOCKET)
    tools = {t[0]: t for t in TOOLS}
    out = sys.stdout

    def reply(rid, result=None, error=None):
        msg = {"jsonrpc": "2.0", "id": rid}
        msg["error" if error else "result"] = error or result
        out.write(json.dumps(msg) + "\n")
        out.flush()

    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
        except ValueError:
            reply(None, error={"code": -32700, "message": "parse error"})
            continue
        rid, method, params = req.get("id"), req.get("method"), req.get("params") or {}
        if rid is None:
            continue  # notifications (initialized, cancelled)
        if method == "initialize":
            if os.environ.get("REGALIANT_MCP_ALL_COMMANDS") == "1":
                try:
                    tools.update({t[0]: t for t in all_command_tools(rpc)})
                except (OSError, ConnectionError, ValueError):
                    pass
            reply(rid, {"protocolVersion": params.get("protocolVersion", PROTOCOL), "capabilities": {"tools": {}},
                        "serverInfo": {"name": "regaliant", "version": "0.1.0"}})
        elif method == "ping":
            reply(rid, {})
        elif method == "tools/list":
            reply(rid, {"tools": [{"name": n, "description": d, "inputSchema": s} for n, _, d, s, _ in tools.values()]})
        elif method == "tools/call":
            reply(rid, call_tool(rpc, tools, params.get("name"), params.get("arguments")))
        else:
            reply(rid, error={"code": -32601, "message": f"no method {method}"})


if __name__ == "__main__":
    main()
