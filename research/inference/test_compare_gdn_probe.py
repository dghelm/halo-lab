"""Exercise the comparison gate with synthetic captures; no model or GPU required."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).with_name("compare_gdn_probe.py")
HEADER = b"GDNPRB01" + struct.pack("=5I", 2, 1, 1, 1, 2) + struct.pack("=I", 1)
RECORD = struct.pack("=I2f", 1, 0.0, 1.0)
CAPTURE = HEADER + RECORD * 4


class CompareGateTests(unittest.TestCase):
    def compare(self, baseline, candidate):
        with tempfile.TemporaryDirectory() as directory:
            base, cand = Path(directory) / "base", Path(directory) / "candidate"
            base.write_bytes(baseline)
            cand.write_bytes(candidate)
            result = subprocess.run([sys.executable, str(SCRIPT), str(base), str(cand)],
                                    capture_output=True, text=True, check=False)
        return result.returncode, json.loads(result.stdout)

    def test_identical_capture_passes(self):
        code, report = self.compare(CAPTURE, CAPTURE)
        self.assertEqual(code, 0)
        self.assertEqual(report["status"], "PASS")

    def test_logit_change_fails_with_same_top1(self):
        code, report = self.compare(CAPTURE, HEADER + struct.pack("=I2f", 1, 0.1, 1.0) * 4)
        self.assertEqual(code, 1)
        self.assertTrue(report["top1_equal"])
        self.assertFalse(report["full_capture_byte_equal"])

    def test_identical_files_with_reset_drift_fail(self):
        drift = CAPTURE[:-1] + bytes([CAPTURE[-1] ^ 1])
        code, report = self.compare(drift, drift)
        self.assertEqual(code, 1)
        self.assertTrue(report["full_capture_byte_equal"])
        self.assertFalse(report["candidate"]["reset_exact"])

    def test_corrupt_format_rejected(self):
        for data in (CAPTURE[:-1], CAPTURE + b"x", b"X" + CAPTURE[1:]):
            with self.subTest(data=data):
                code, report = self.compare(CAPTURE, data)
                self.assertEqual(code, 2)
                self.assertEqual(report["status"], "ERROR")

    def test_prompt_change_fails(self):
        changed = CAPTURE[:28] + struct.pack("=I", 0) + CAPTURE[32:]
        code, report = self.compare(CAPTURE, changed)
        self.assertEqual(code, 1)
        self.assertFalse(report["prompt_tokens_equal"])

    def test_invalid_top1_rejected(self):
        changed = HEADER + struct.pack("=I2f", 2, 0.0, 1.0) * 4
        code, report = self.compare(CAPTURE, changed)
        self.assertEqual(code, 2)
        self.assertEqual(report["status"], "ERROR")


if __name__ == "__main__":
    unittest.main()
