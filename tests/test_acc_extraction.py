"""25 Hz ACC on the PSG grid (scripts/extract_acc.py) on the synthetic DREAMT recording of the PPG tests."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import extract_acc as ea
import ppg_extraction as px
from test_ppg_extraction import MOTION_EPOCH, OFFSET, STAGE_SEQUENCE, synthetic_frame

GAP_EPOCH = 30                    # grid epoch with 12 s of missing ACC (index 29 after the Missing epoch)


def quiet(function, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args)


class AccExtractionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        folder = Path(cls.tmp.name)
        cls.raw, cls.out = folder / "raw", folder / "acc"
        cls.raw.mkdir()
        frame, _ = synthetic_frame(np.random.default_rng(0), artifacts=False)
        gap = OFFSET + 3000 * GAP_EPOCH + 1000
        frame.loc[gap:gap + 1199, "ACC_Y"] = np.nan
        cls.frame = frame
        frame.to_csv(cls.raw / "S001_whole_df.csv", index=False)
        frame.iloc[::2].to_csv(cls.raw / "S002_whole_df.csv", index=False)       # 50 Hz: refused
        cls.summary = quiet(ea.run, ea.parse_args(["--raw-dir", str(cls.raw), "--output-dir", str(cls.out)]))
        with np.load(cls.out / "S001.npz") as z:
            cls.acc = {k: z[k] for k in z.files}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_same_grid_as_the_ppg_extraction(self):
        grid = px.epoch_grid(self.frame["Sleep_Stage"].to_numpy(dtype=object))
        keep = np.flatnonzero(grid["valid"])
        np.testing.assert_array_equal(self.acc["epoch_index"], keep)
        np.testing.assert_array_equal(self.acc["stages"], grid["codes"][keep])
        np.testing.assert_allclose(self.acc["epoch_start_s"], grid["starts"][keep] / 100.0)
        self.assertEqual(len(keep), len(STAGE_SEQUENCE) - 1)                 # the Missing epoch is skipped
        n = keep.size
        self.assertEqual(self.acc["acc_xyz"].shape, (n, 750, 3))
        self.assertEqual(self.acc["motion"].shape, (n, 750))
        self.assertEqual(self.acc["angle"].shape, (n, 750))

    def test_units_gravity_motion_and_angle(self):
        self.assertAlmostEqual(float(self.acc["gravity_g"]), 1.0, delta=0.01)    # 64 E4 units = 1 g
        z = self.acc["acc_xyz"][..., 2]
        self.assertAlmostEqual(float(np.nanmedian(z)), 1.0, delta=0.01)
        position = list(self.acc["epoch_index"]).index(MOTION_EPOCH)
        epoch_motion = self.acc["motion"].mean(axis=1)
        self.assertGreater(epoch_motion[position], 10 * np.median(epoch_motion))
        quiet_angle = np.median(self.acc["angle"][np.arange(len(epoch_motion)) != position])
        self.assertGreater(quiet_angle, 85.0)                                     # z up: arm angle about 90 deg
        # 25 Hz sample k is the mean of 100 Hz rows 4k..4k+3 of the epoch
        start = OFFSET + 3000 * 2
        expected = self.frame["ACC_Z"].to_numpy()[start + 8:start + 12].mean() / 64.0
        self.assertAlmostEqual(float(self.acc["acc_xyz"][2, 2, 2]), expected, places=5)

    def test_missing_acc_is_flagged_and_zero(self):
        position = list(self.acc["epoch_index"]).index(GAP_EPOCH)
        self.assertAlmostEqual(float(self.acc["acc_missing"][position]), 300 / 750, places=3)
        gap = slice(250, 550)
        self.assertTrue(np.isnan(self.acc["acc_xyz"][position, gap]).all())
        self.assertTrue((self.acc["motion"][position, gap] == 0).all())
        self.assertTrue((self.acc["angle"][position, gap] == 0).all())
        others = np.delete(self.acc["acc_missing"], position)
        self.assertTrue((others == 0).all())

    def test_report_and_refused_sampling_rate(self):
        reports = self.summary["subjects"]
        self.assertEqual(reports["S001"]["status"], "written")
        self.assertEqual(reports["S002"]["status"], "failed")
        self.assertIn("not 100 Hz", reports["S002"]["error"])
        self.assertGreater(reports["S001"]["motion_w_over_sleep"] or 0, 0)
        rows = (self.out / "report.csv").read_text().splitlines()
        self.assertEqual(len(rows), 3)
        with self.assertRaises(SystemExit):                                       # a failed participant -> exit 1
            quiet(ea.main, ["--raw-dir", str(self.raw), "--output-dir", str(self.out), "--subjects", "S002"])

    def test_resume_keeps_written_participants(self):
        before = (self.out / "S001.npz").stat().st_mtime_ns
        summary = quiet(ea.run, ea.parse_args(["--raw-dir", str(self.raw), "--output-dir", str(self.out),
                                               "--subjects", "S001"]))
        self.assertEqual(summary["subjects"]["S001"]["status"], "kept_existing")
        self.assertEqual((self.out / "S001.npz").stat().st_mtime_ns, before)

    def test_check_nights(self):
        nights = Path(self.tmp.name) / "nights"
        nights.mkdir(exist_ok=True)
        index, stages, starts = self.acc["epoch_index"], self.acc["stages"], self.acc["epoch_start_s"]
        pick = np.arange(3, len(index) - 2)                                       # a night may hold fewer epochs
        night = dict(data=np.zeros((pick.size * 750, 1), np.float32),
                     stages=np.repeat(stages[pick].astype(np.int64), 750), fs=np.array(25),
                     epoch_index=index[pick], epoch_start_seconds=starts[pick])
        np.savez_compressed(nights / "S001.npz", **night)
        results = ea.check_nights(nights, self.out)
        self.assertEqual(results, [("S001", None, pick.size)])
        shifted = dict(night, epoch_index=index[pick] + 1)                        # one epoch off
        np.savez_compressed(nights / "S001.npz", **shifted)
        self.assertIsNotNone(ea.check_nights(nights, self.out)[0][1])
        np.savez_compressed(nights / "S009.npz", **night)
        self.assertEqual(ea.check_nights(nights, self.out)[1][1], "no ACC file")


if __name__ == "__main__":
    unittest.main()
