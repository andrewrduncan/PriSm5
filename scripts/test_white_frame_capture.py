import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("white", Path(__file__).with_name("white-frame-capture.py"))
white = importlib.util.module_from_spec(spec)
spec.loader.exec_module(white)


class WhiteCaptureTests(unittest.TestCase):
    def test_white_letterboxed_frame(self):
        pixels = [(0, 0, 0)] * 16 + [(255, 255, 255)] * 112 + [(0, 0, 0)] * 16
        self.assertEqual(white.white_fraction(pixels), 1)

    def test_bright_colour_and_partial_sky_are_not_white(self):
        self.assertEqual(white.white_fraction([(255, 255, 100)] * 144), 0)
        pixels = [(255, 255, 255)] * 72 + [(40, 80, 120)] * 72
        self.assertLess(white.white_fraction(pixels), .98)

    def test_grid_shape_checked(self):
        with self.assertRaises(ValueError):
            white.white_fraction([])

    def test_binding_rejects_wrong_pid_control_and_home(self):
        owner = Path("/owned/run")
        ctl = owner / "one.ctl"
        home = Path("/owned/home")
        white.check_binding(["p", "--control", str(ctl)], str(home), home, ctl, owner)
        for argv, actual in [(["p", "--control", "/other.ctl"], str(home)),
                             (["p", "--control", str(ctl)], "/other-home"),
                             (["p", "--control", str(ctl), "--control", str(ctl)], str(home))]:
            with self.assertRaises(ValueError):
                white.check_binding(argv, actual, home, ctl, owner)


if __name__ == "__main__":
    unittest.main()
