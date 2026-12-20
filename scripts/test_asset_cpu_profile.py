import runpy
from pathlib import Path
import unittest

p = runpy.run_path(str(Path(__file__).with_name("asset-cpu-profile.py")))


class AssetProfileTests(unittest.TestCase):
    def test_guest_offsets_and_thread_weights(self):
        modules = p["modules_from_log"]("[  1.000][boot] I: loaded game (eboot.bin) at 0x800000000 size 0x10000 entry 0x800000010 exports 0 tls None\n"
                                        "[  2.000][boot] I: loaded lib (lib.prx) at 0x900000000 size 0x1000 entry 0x900000000 exports 2 tls None")
        samples = list(p["samples_from_perf"]([
            "  asset thread  10/ 11  30.123456789:  5000000 cpu-clock:u:  800000128 [unknown] ([unknown])",
            "  asset thread  10/ 11  30.123456790:  5000000 cpu-clock:u:  900000028 [unknown] ([unknown])",
            "  asset thread  10/ 11  30.123456791:  5000000 cpu-clock:u:  1234 memcpy (libc.so.6)",
            "  apr0          10/ 12  30.123456792:  5000000 cpu-clock:u:  5678 ZSTD_decompress (prism5)",
        ]))
        self.assertEqual(len(samples), 4)
        self.assertEqual(samples[0].comm, "asset thread")
        self.assertEqual(samples[0].tid, 11)
        text = p["report"](samples, modules, None)
        self.assertIn("guest module IPs: 0.010 s (50.0%)", text)
        self.assertIn("eboot.bin+0x100..0x200", text)
        self.assertIn("lib.prx+0x0..0x100", text)
        self.assertIn("libc.so.6 memcpy", text)
        self.assertIn("apr0", text)

    def test_loop_hints_are_conservative(self):
        asm = """  100: movzx eax,BYTE PTR [rsi+rcx]
  104: shr eax,1
  108: and eax,7
  10c: xor edx,eax
  110: mov BYTE PTR [rdi+rcx],al
  114: jne 100 <loop>
"""
        hints = p["loop_hints"](asm)
        self.assertTrue(any("bit-reader" in hint for hint in hints))
        self.assertTrue(any("copy loop" in hint for hint in hints))
        self.assertEqual(p["loop_hints"]("  100: and eax,7\n  104: ret"), [])

    def test_missing_samples_and_module_bounds(self):
        index = p["ModuleIndex"]([p["Module"]("m", 0x100, 0x10)])
        self.assertIsNone(index.find(0x110))
        self.assertIsNotNone(index.find(0x100))
        with self.assertRaises(ValueError):
            p["report"]([], [], None)


if __name__ == "__main__":
    unittest.main()
