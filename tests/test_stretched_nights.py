"""Stretched stage bouts (scripts/generate_stretched_nights.py): the mapping, and a tiny model end to end (CPU)."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

HAVE_STACK = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("neurokit2") is not None


class MappingTests(unittest.TestCase):
    def test_bouts_end_at_stage_changes_and_recording_gaps(self):
        from scripts.generate_stretched_nights import bouts

        stages = np.array([0, 0, 2, 2, 2, 3, 3, 2, 2])
        index = np.array([0, 1, 2, 3, 4, 5, 6, 10, 11])             # a gap before the last two epochs
        self.assertEqual(bouts(stages, index), [(0, 2), (2, 5), (5, 7), (7, 9)])
        self.assertEqual(bouts(np.array([]), np.array([])), [])

    def test_stretch_rows_repeats_drops_and_keeps_the_order(self):
        from scripts import generate_stretched_nights as gs

        stages = np.array([0] * 4 + [2] * 6 + [4] * 2)
        index = np.arange(12)

        class Fixed:                                                  # factor per bout, in order
            def __init__(self, values):
                self.values = list(values)

            def uniform(self, low, high):
                return self.values.pop(0)

        rows, factors = gs.stretch_rows(stages, index, 0.5, 2.0, Fixed([1.0, 0.5, 2.0]))
        self.assertEqual(rows.tolist(), [0, 1, 2, 3, 4, 6, 8, 10, 10, 11, 11])
        np.testing.assert_allclose(factors, [1.0, 0.5, 2.0])
        rows, _ = gs.stretch_rows(np.array([3]), np.array([0]), 0.5, 0.5, Fixed([0.5]))
        self.assertEqual(rows.tolist(), [0])                          # never shorter than one epoch
        rng = gs.participant_rng(7, "S001")
        rows, factors = gs.stretch_rows(stages, index, 0.7, 1.3, rng)
        self.assertTrue(np.all(np.diff(rows) >= 0))                   # bouts and epochs stay in order
        self.assertTrue(np.all((factors >= 0.7) & (factors <= 1.3)))
        again, _ = gs.stretch_rows(stages, index, 0.7, 1.3, gs.participant_rng(7, "S001"))
        np.testing.assert_array_equal(rows, again)                    # reproducible per participant


@unittest.skipUnless(HAVE_STACK, "torch and neurokit2 are needed")
class StretchedNightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_ppg_training import tiny_config, write_cohort
        from scripts import train_ppg

        cls.temporary = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.temporary.name)
        data, metadata = write_cohort(cls.folder)
        cls.config = tiny_config(data, metadata, cls.folder / "runs")
        path = cls.folder / "tiny.json"
        path.write_text(json.dumps(cls.config))
        cls.run_dir = cls.folder / "run"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            train_ppg.main(["--config", str(path), "--output-dir", str(cls.run_dir), "--device", "cpu", "--allow-cpu"])

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def generate(self, out, *extra):
        from scripts import generate_stretched_nights as gs

        args = ["--run", str(self.run_dir), "--output-dir", str(out), "--device", "cpu", "--allow-cpu",
                "--batch-size", "8", "--subjects", "S001", "S002", *extra]
        with contextlib.redirect_stdout(io.StringIO()) as log:
            result = gs.main(args)
        return result, log.getvalue()

    def test_nights_follow_their_source_epochs_and_convert_to_ibi(self):
        import ppg_training as pt
        from scripts import generate_stretched_nights as gs
        from scripts import ppg_nights_to_ibi

        out = self.folder / "stretched"
        result, _ = self.generate(out, "--stretch", "0.5", "1.5")
        self.assertEqual((result["status"], result["written"], result["remaining"]), ("completed", 2, 0))
        cohort = pt.PpgCohort(self.config)
        for sid in ("S001", "S002"):
            with np.load(out / "subjects" / f"{sid}.npz") as z:
                rows, stages, ppg = z["source_row"], z["stages"], z["generated_ppg"]
                record = cohort.records[sid]
                self.assertEqual(ppg.shape, (rows.size, 1500))
                np.testing.assert_array_equal(stages, record["stages"][rows])
                np.testing.assert_array_equal(z["epoch_index"], record["epoch_index"][rows])
                np.testing.assert_array_equal(z["apnea_25hz"], record["apnea"][rows][:, ::2])
                runs = gs.bouts(record["stages"], record["epoch_index"])
                self.assertEqual(z["bout_factor"].size, len(runs))
                for (start, stop), factor in zip(runs, z["bout_factor"]):
                    count = int(((rows >= start) & (rows < stop)).sum())
                    self.assertEqual(count, max(1, int(round((stop - start) * factor))))
        manifest = json.loads((out / "generation.json").read_text())
        self.assertEqual(manifest["options"]["stretch"], [0.5, 1.5])

        with mock.patch("ppg_generation.generate_windows", side_effect=AssertionError("regenerated")):
            again, _ = self.generate(out, "--stretch", "0.5", "1.5")         # same command: kept
        self.assertEqual((again["written"], again["kept_existing"]), (0, 2))
        with self.assertRaises(SystemExit):                                    # other options: refused
            self.generate(out, "--stretch", "0.6", "1.4")

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            ppg_nights_to_ibi.main(["--nights", str(out), "--workers", "1"])
        night = np.load(out / "ibi_elgendi_local_fix" / "night_npz" / "S001.npz")
        with np.load(out / "subjects" / "S001.npz") as z:
            n = z["stages"].size
            np.testing.assert_array_equal(night["stages"], np.repeat(z["stages"].astype(np.int64), 750))
        self.assertEqual(night["data"].shape, (n * 750, 1))
        real = np.load(out / "ibi_elgendi_local_fix" / "night_npz_real" / "S001.npz")
        self.assertEqual(real["data"].shape, (n * 750, 1))                    # real windows of the source epochs

    def test_refusals(self):
        with self.assertRaises(SystemExit):
            self.generate(self.folder / "bad_range", "--stretch", "1.3", "0.7")
        with self.assertRaises(SystemExit):
            self.generate(self.folder / "bad_subject", "--subjects", "S999")
        from scripts import generate_stretched_nights as gs
        with self.assertRaises(SystemExit):                                    # GPU required without --allow-cpu
            with mock.patch("torch.cuda.is_available", return_value=False):
                gs.main(["--run", str(self.run_dir), "--output-dir", str(self.folder / "no_gpu")])


if __name__ == "__main__":
    unittest.main()
