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


class StageRangeTests(unittest.TestCase):
    def test_stage_ranges_stretch_only_their_stage(self):
        from scripts import generate_stretched_nights as gs

        stages = np.array([0] * 4 + [2] * 6 + [3] * 4 + [2] * 2)
        index = np.arange(stages.size)
        ranges = gs.stage_ranges([("N3", "2", "2")])
        self.assertEqual(ranges, {3: (2.0, 2.0)})
        rows, factors = gs.stretch_rows(stages, index, 1.0, 1.0, gs.participant_rng(1, "S001"), ranges)
        self.assertEqual(rows.tolist(), list(range(10)) + [10, 10, 11, 11, 12, 12, 13, 13] + [14, 15])
        np.testing.assert_allclose(factors, [1.0, 1.0, 2.0, 1.0])
        first = gs.first_copies(rows)
        self.assertEqual(int(first.sum()), 16)                        # every source epoch once
        self.assertEqual(rows[~first].tolist(), [10, 11, 12, 13])     # the extra Deep copies
        with self.assertRaises(SystemExit):
            gs.stage_ranges([("N4", "1", "2")])
        with self.assertRaises(SystemExit):
            gs.stage_ranges([("N3", "2", "1")])
        plain, _ = gs.stretch_rows(stages, index, 0.7, 1.3, gs.participant_rng(1, "S001"))
        same, _ = gs.stretch_rows(stages, index, 0.7, 1.3, gs.participant_rng(1, "S001"), {})
        np.testing.assert_array_equal(plain, same)                    # no ranges: as before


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

    def test_deep_only_stretch_reuses_the_plain_night(self):
        from scripts import generate_ppg_nights
        from scripts import generate_stretched_nights as gs

        plain = self.folder / "plain"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            generate_ppg_nights.main(["--run", str(self.run_dir), "--output-dir", str(plain), "--device", "cpu",
                                      "--allow-cpu", "--batch-size", "8", "--subjects", "S001", "S002"])
        out = self.folder / "deep_only"
        result, _ = self.generate(out, "--stretch", "1", "1", "--stage-stretch", "N3", "2", "2", "--reuse", str(plain))
        self.assertEqual(result["written"], 2)
        with np.load(out / "subjects" / "S001.npz") as z, np.load(plain / "subjects" / "S001.npz") as p:
            rows, reused = z["source_row"], z["reused"]
            self.assertEqual(int((z["stages"] == 3).sum()), 2 * int((p["stages"] == 3).sum()))
            self.assertEqual(rows.size, p["stages"].size + int((p["stages"] == 3).sum()))
            np.testing.assert_array_equal(z["generated_ppg"][reused], p["generated_ppg"][rows[reused]])
            self.assertTrue((z["stages"][~reused] == 3).all())             # only Deep copies are new
            self.assertFalse(np.allclose(z["generated_ppg"][~reused], p["generated_ppg"][rows[~reused]]))
        manifest = json.loads((out / "generation.json").read_text())
        self.assertEqual(manifest["options"]["stage_stretch"], {"N3": [2.0, 2.0]})
        whole = self.folder / "deep_only_all"                                # no --subjects: the plain folder's
        args = ["--run", str(self.run_dir), "--output-dir", str(whole), "--device", "cpu", "--allow-cpu",
                "--batch-size", "8", "--stretch", "1", "1", "--stage-stretch", "N3", "2", "2", "--reuse", str(plain)]
        with contextlib.redirect_stdout(io.StringIO()) as log:
            result = gs.main(args)
        self.assertEqual(result["written"], 2)
        self.assertEqual(sorted(p.stem for p in (whole / "subjects").glob("*.npz")), ["S001", "S002"])
        self.assertIn("reuse_subset", log.getvalue())
        with self.assertRaises(SystemExit):                                  # asked for one it lacks
            with contextlib.redirect_stdout(io.StringIO()):
                gs.main(args[:4] + [str(self.folder / "deep_lacking")] + args[5:] + ["--subjects", "S003"])

    def test_hypnogram_transfer_uses_a_training_donor_and_the_persons_own_data(self):
        import torch
        import ppg_generation as pg
        import ppg_training as pt
        from scripts import ppg_nights_to_ibi

        cohort = pt.PpgCohort(self.config)
        cohort.scaler = pg.load_generator(self.run_dir / "best.pt", torch.device("cpu"))[1]["scaler"]
        sids = sorted(cohort.subjects)
        folds = self.folder / "folds.json"
        train, val = sids[:3], sids[3:4]
        folds.write_text(json.dumps(dict(folds=[dict(fold=0, train=train, val=val, test=sids[4:])])))
        out = self.folder / "transfer"
        from scripts import generate_stretched_nights as gs
        args = ["--run", str(self.run_dir), "--output-dir", str(out), "--device", "cpu", "--allow-cpu",
                "--batch-size", "8", "--hypnogram-from", str(folds), "--fold", "0", "--donor-min-share", "0.1"]
        with contextlib.redirect_stdout(io.StringIO()):
            result = gs.main(args)
        self.assertEqual(result["written"], 3)                              # the fold's training participants
        captured = {}
        real_generate = gs.pg.generate_windows

        def spy(model, conditions, *rest):
            captured["conditions"] = conditions
            return real_generate(model, conditions, *rest)

        for sid in train:
            with np.load(out / "subjects" / f"{sid}.npz") as z:
                donor = str(z["donor"])
                self.assertIn(donor, train)
                self.assertNotEqual(donor, sid)
                np.testing.assert_array_equal(z["stages"], cohort.records[donor]["stages"])
                np.testing.assert_array_equal(z["epoch_index"], cohort.records[donor]["epoch_index"])
        again = self.folder / "transfer_spy"
        with mock.patch.object(gs.pg, "generate_windows", side_effect=spy), contextlib.redirect_stdout(io.StringIO()):
            gs.main(["--run", str(self.run_dir), "--output-dir", str(again), "--device", "cpu", "--allow-cpu",
                     "--batch-size", "8", "--hypnogram-from", str(folds), "--fold", "0", "--subjects", train[0]])
        with np.load(again / "subjects" / f"{train[0]}.npz") as z:
            donor = str(z["donor"])
        k = len(pt.stage_layout(cohort.config)[0])
        person = slice(1 + k, 6 + k)
        own = cohort.window_array(train[0], 0)[:, person]
        np.testing.assert_allclose(captured["conditions"][:, :, person], np.broadcast_to(own, captured["conditions"][:, :, person].shape))
        donor_stage = cohort.window_array(donor, 0)[:, 1:1 + k]
        np.testing.assert_allclose(captured["conditions"][0, :, 1:1 + k], donor_stage)   # the donor's stages
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            ppg_nights_to_ibi.main(["--nights", str(out), "--workers", "1"])
        night = np.load(out / "ibi_elgendi_local_fix" / "night_npz" / f"{train[0]}.npz")
        self.assertIn("donor", night.files)
        with self.assertRaises(SystemExit):                                   # no stretching in a transfer
            with contextlib.redirect_stdout(io.StringIO()):
                gs.main(args[:4] + [str(self.folder / "bad_transfer")] + args[5:] + ["--stage-stretch", "N3", "1", "2"])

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
