"""Run with python3 tools/test_shader_evidence.py."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class EvidenceTest(unittest.TestCase):
    def test_checked_run(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shot = root / "race.jpg"
            shot.write_bytes(b"test image")
            ledger = root / "pipeline-reuse.json"
            ledger.write_text(json.dumps({"identity": ["device", "driver"]}))
            log = root / "prism5.log"
            header = "I: PriSm5 Linux native bootstrap; game PPSA28416 01.003.001; read-only test\n"
            keys = [f"{i:016x}-123456789abcdef0-f64.tr" for i in range(4)]

            def line(i, value):
                return f"I: shader evidence v1 a20016fab9191dff {keys[i]} {value * 64}\n"

            def invoke(*args):
                return subprocess.run([sys.executable, Path(__file__).with_name("shader-evidence.py"),
                                       root, "--build", "abcdef12", *args], text=True, capture_output=True)

            log.write_text(header + line(0, "a") + line(1, "b") + line(2, "c"))
            ref = root / "reference.json"
            saved = invoke("--checked", shot, "10", "12")
            self.assertEqual(saved.returncode, 0, saved.stderr)
            ref.write_text(saved.stdout)
            ledger.write_text(json.dumps({"identity": ["device", "other"]}))
            log.write_text(header + line(0, "a") + line(1, "d") + line(3, "c"))
            report = json.loads(invoke("--against", ref).stdout)
            self.assertFalse(report["same_driver"])
            self.assertNotIn("checked", report["candidate"])
            self.assertEqual(report["equal"], 1)
            self.assertEqual(report["changed"], [keys[1]])
            self.assertEqual(report["missing"], [keys[2]])
            self.assertEqual(report["added"], [keys[3]])
            for bad in (header, header + line(0, "a") + line(0, "b"),
                        header + line(1, "b")[:-4], header.replace("28416", "00000") + line(0, "a")):
                log.write_text(bad)
                self.assertNotEqual(invoke("--against", ref).returncode, 0)


if __name__ == "__main__":
    unittest.main()
