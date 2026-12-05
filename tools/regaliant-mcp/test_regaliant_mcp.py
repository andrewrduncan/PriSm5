"""The MCP server against a fake game socket: python3 -m unittest tools/regaliant-mcp/test_regaliant_mcp.py"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))


def fake_game(path, seen):
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(path)
    srv.listen(1)

    def run():
        conn, _ = srv.accept()
        f = conn.makefile("rwb")
        for line in f:
            req = json.loads(line)
            seen.append(req)
            if req["method"] == "press" and req["params"] == "bogus":
                resp = {"error": {"code": -32000, "message": "unknown button"}}
            else:
                resp = {"result": {"method": req["method"], "params": req.get("params")}}
            f.write((json.dumps({"jsonrpc": "2.0", "id": req["id"], **resp}) + "\n").encode())
            f.flush()

    threading.Thread(target=run, daemon=True).start()
    return srv


class McpTest(unittest.TestCase):
    def test_tools_reach_the_socket(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "rpc.sock")
            seen = []
            srv = fake_game(path, seen)
            reqs = [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "press", "arguments": {"buttons": "cross", "hold": "10"}}},
                {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "stick", "arguments": {"side": "l", "x": 0, "y": -127, "ms": 500}}},
                {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "press", "arguments": {"buttons": "bogus"}}},
                {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "wait_flips", "arguments": {"n": 3}}},
            ]
            out = subprocess.run([sys.executable, os.path.join(HERE, "regaliant_mcp.py")], input="".join(json.dumps(r) + "\n" for r in reqs),
                                 capture_output=True, text=True, env={**os.environ, "REGALIANT_RPC": path}, timeout=20).stdout
            srv.close()
        resp = {m["id"]: m for m in map(json.loads, out.splitlines())}
        self.assertEqual(resp[1]["result"]["serverInfo"]["name"], "regaliant")
        names = {t["name"] for t in resp[2]["result"]["tools"]}
        self.assertTrue({"status", "press", "shot", "quit", "wait_flips", "pipeline_misses", "command"} <= names)
        self.assertFalse(resp[3]["result"]["isError"])
        self.assertTrue(resp[5]["result"]["isError"])
        self.assertEqual([(r["method"], r.get("params")) for r in seen], [
            ("press", "cross 10"), ("stick", ["l", 0, -127, 500]), ("press", "bogus"), ("wait_flips", {"n": 3})])


if __name__ == "__main__":
    unittest.main()
