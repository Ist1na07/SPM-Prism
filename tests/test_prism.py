"""Local inference, exact raw invariance, and the installed CLI contract."""
from dataclasses import replace
import json
import math
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from spm_prism import Scorer, score_text
from spm_prism._chart import demo_text, parse
from spm_prism._scorer import WEIGHTS
from spm_prism._support import project_to_window, support_readout


class SupportTests(unittest.TestCase):
    def test_projection_matches_huber_positive_part(self):
        window = dict(lo=1., hi=4., h=.3, c=1.5)
        a = np.array([-3., .85, 1., 2., 3.9, 4.1, 9.])
        b = np.array([-1., .7, 3., 3.7, 4.3, 4.2, 12.])

        def p(t):
            return np.where(t <= -.3, 0., np.where(t >= .3, t, (t+.3)**2/1.2))

        def ref(x):
            return 1. + p(x-1.) - p(x-4.)

        np.testing.assert_allclose(project_to_window(a, 1., 4., .3), ref(a), atol=2e-15, rtol=0.)
        np.testing.assert_allclose(support_readout(a, b, window),
                                   a + .75 * np.tanh((ref(b)-ref(a))/1.5), atol=2e-15, rtol=0.)
        np.testing.assert_array_equal(support_readout(a[[0, -1]], b[[0, -1]], window), a[[0, -1]])

    def test_format_two_does_not_silently_fall_back(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "curves.json"
            spec = json.loads((WEIGHTS / "curves.json").read_text(encoding="utf-8"))
            del spec["folds"]["1"]["4k"]["support"]
            p.write_text(json.dumps(spec), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "valid support window"):
                Scorer(d)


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
        self.assertEqual(result["models"]["neural"], "GestSev.W5.signed")
        self.assertEqual(result["models"]["readout"], "tanh_c1_support")
        self.assertEqual([m["fold"] for m in result["members"]], [1, 2, 3, 4])
        for key in ("rating", "r127", "neural"):
            self.assertAlmostEqual(result[key], sum(m[key] for m in result["members"]) / 4., places=13)
        for m in result["members"]:
            self.assertLessEqual(min(m["r127"], m["neural"]), m["rating"])
            self.assertGreaterEqual(max(m["r127"], m["neural"]), m["rating"])
            window = self.scorer.spec["folds"][str(m["fold"])]["4k"]["support"]
            self.assertEqual(m["rating"], support_readout(m["r127"], m["neural"], window))

    def test_format_one_bundle_retains_unprojected_tanh(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            spec = json.loads((WEIGHTS / "curves.json").read_text(encoding="utf-8"))
            spec["format_version"] = 1
            del spec["readout"]
            for domains in spec["folds"].values():
                for grade in domains.values():
                    del grade["support"]
            (path / "curves.json").write_text(json.dumps(spec), encoding="utf-8")
            for name in ("anchor.npz", "normalization.npz", "gesture.pt"):
                copyfile(WEIGHTS / name, path / name)
            old = Scorer(model_dir=path).evaluate(self.chart)
        self.assertEqual(old["models"]["readout"], "tanh")
        for m, projected in zip(old["members"], self.normal["members"], strict=True):
            a, b = m["r127"], m["neural"]
            self.assertEqual((a, b, m["extrapolated"]),
                             (projected["r127"], projected["neural"], projected["extrapolated"]))
            c = .5 * spec["folds"][str(m["fold"])]["4k"]["training_grade_iqr"]
            self.assertEqual(m["rating"], a + .5 * c * np.tanh((b-a)/c))

    def test_static_four_lane_hold_is_playable_but_static_taps_are_not(self):
        header = self.text.split("[HitObjects]", 1)[0] + "[HitObjects]\n"
        holds = "\n".join(f"{x},192,1000,128,0,5000:0:0:0:0:" for x in (64, 192, 320, 448))
        result = self.scorer.score_text(header + holds)
        self.assertEqual((result["keys"], result["notes"], result["holds"]), (4, 4, 4))
        self.assertTrue(math.isfinite(result["rating"]))
        self.assertTrue(result["extrapolated"])
        taps = "\n".join(f"{x},192,1000,1,0" for x in (64, 192, 320, 448))
        with self.assertRaisesRegex(ValueError, "positive-duration hold"):
            self.scorer.score_text(header + taps)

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
        self.assertEqual(result["prism_version"], "0.2.0")
        self.assertEqual(result["models"]["readout"], "tanh_c1_support")
        self.assertIsInstance(result["extrapolated"], bool)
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
