"""Local inference, exact raw invariance, and the installed CLI contract."""
from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from spm_prism import Scorer, score_text
from spm_prism._chart import demo_text, parse


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = demo_text()
        cls.chart = parse(cls.text)
        cls.scorer = Scorer()
        cls.normal = cls.scorer.evaluate(cls.chart)

    def test_members_are_scored_before_ensemble_average(self):
        result = self.normal
        self.assertEqual(result["unit"], "dan")
        self.assertEqual([m["fold"] for m in result["members"]], [1, 2, 3, 4])
        for key in ("rating", "r127", "neural"):
            self.assertAlmostEqual(result[key], sum(m[key] for m in result["members"]) / 4., places=13)
        for m in result["members"]:
            self.assertLessEqual(min(m["r127"], m["neural"]), m["rating"])
            self.assertGreaterEqual(max(m["r127"], m["neural"]), m["rating"])

    def test_mirror_and_embedded_physical_raw(self):
        other = self.scorer.evaluate(replace(self.chart, lane=6-self.chart.lane))
        self.assertEqual(other, self.normal)
        embed = self.scorer.evaluate(replace(self.chart, keys=7))
        self.assertEqual(embed["unit"], "dan_sr")
        for a, b in zip(self.normal["members"], embed["members"], strict=True):
            self.assertEqual(a["r127_raw"], b["r127_raw"])
            self.assertEqual(a["neural_raw"], b["neural_raw"])

    def test_embedded_7k_file_clock(self):
        header, objects = self.text.split("[HitObjects]", 1)
        centers = [int((lane + 0.5) * 512 / 7) for lane in (1, 2, 4, 5)]
        lines = []
        for line in objects.strip().splitlines():
            x, rest = line.split(",", 1)
            lines.append(f"{centers[int(x) // 128]},{rest}")
        native = header.replace("CircleSize:4", "CircleSize:7") + "[HitObjects]\n" + "\n".join(lines)
        result = self.scorer.score_text(native)
        self.assertEqual(result["unit"], "dan_sr")
        for a, b in zip(self.normal["members"], result["members"], strict=True):
            self.assertEqual(a["r127_raw"], b["r127_raw"])
            self.assertEqual(a["neural_raw"], b["neural_raw"])

    def test_change_rate_and_score_text(self):
        chart = parse(self.text, 1.05)
        self.assertAlmostEqual(chart.time[0], self.chart.time[0] / 1.05)
        self.assertAlmostEqual(chart.end[-1], self.chart.end[-1] / 1.05)
        faster = score_text(self.text, rate=1.05)
        self.assertEqual(faster["rate"], 1.05)
        self.assertTrue(math.isfinite(faster["rating"]))
        self.assertNotEqual(faster["rating"], self.normal["rating"])

    def test_parse_rejects_formats_outside_contract(self):
        with self.assertRaisesRegex(ValueError, "4K and 7K"):
            parse(self.text.replace("CircleSize:4", "CircleSize:5"))
        with self.assertRaisesRegex(ValueError, "Mode: 3"):
            parse(self.text.replace("Mode:3", "Mode:0"))
        with self.assertRaisesRegex(ValueError, "Rate"):
            parse(self.text, -0.75)


class CLITests(unittest.TestCase):
    def command(self, *args):
        return subprocess.run([sys.executable, "-B", "-m", "spm_prism", *args], encoding="utf-8",
                              capture_output=True, timeout=240)

    def test_demo_json(self):
        completed = self.command("--demo", "--json")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        result = json.loads(completed.stdout)
        self.assertEqual(result["chart"], "synthetic demo")
        self.assertEqual(result["unit"], "dan")
        self.assertEqual(len(result["members"]), 4)
        self.assertNotIn("confidence_interval", result)

    def test_file_json_and_missing_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "synthetic 樂譜.osu"
            path.write_text(demo_text(), encoding="utf-8")
            done = self.command(str(path), "--rate", "1.05", "--json")
            self.assertEqual(done.returncode, 0, done.stderr)
            result = json.loads(done.stdout)
            self.assertEqual(result["rate"], 1.05)
            self.assertEqual(result["chart"], str(path))
            failed = self.command(str(path.with_name("missing.osu")), "--json")
            self.assertEqual(failed.returncode, 1)
            self.assertIn("error", json.loads(failed.stdout))

    def test_invalid_rate(self):
        completed = self.command("--demo", "--rate", "nan")
        self.assertEqual(completed.returncode, 2)
        self.assertIn("greater than zero", completed.stderr)


if __name__ == "__main__":
    unittest.main()
