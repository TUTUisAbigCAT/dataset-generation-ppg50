"""scripts/generate_context_nights.py: whole nights from a context model, left to right (CPU, tiny models)."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

HAVE_TORCH = importlib.util.find_spec("torch") is not None

CONTEXT = dict(enabled=True, patch_samples=25, encoder_layers=1, heads=4, attention="self")


@unittest.skipUnless(HAVE_TORCH, "torch is needed")
class ContextNightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts import train_ppg
        from test_ppg_training import tiny_config, write_cohort

        cls.temporary = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.temporary.name)
        data, metadata = write_cohort(cls.folder)
        base, warm = cls.folder / "base.json", cls.folder / "warm.json"
        base.write_text(json.dumps(tiny_config(data, metadata, cls.folder / "runs")))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            train_ppg.main(["--config", str(base), "--output-dir", str(cls.folder / "base_run"), "--device", "cpu",
                            "--allow-cpu"])
            warm.write_text(json.dumps(tiny_config(
                data, metadata, cls.folder / "runs",
                context=dict(CONTEXT, init_checkpoint=str(cls.folder / "base_run" / "best.pt")))))
            train_ppg.main(["--config", str(warm), "--output-dir", str(cls.folder / "ctx_run"), "--device", "cpu",
                            "--allow-cpu"])
        cls.ctx_run = cls.folder / "ctx_run"

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def generate(self, name, *extra, sampler=None, run=None, checkpoint="last"):
        from scripts import generate_context_nights as gcn

        with contextlib.redirect_stdout(io.StringIO()):
            return gcn.main(["--run", str(run or self.ctx_run), "--checkpoint", checkpoint,
                             "--output-dir", str(self.folder / name), "--device", "cpu", "--allow-cpu", *extra],
                            sampler=sampler)

    def test_rollout_feeds_back_what_it_generated(self):
        import ppg_training as pt
        from scripts import generate_context_nights as gcn

        seen = []

        def fake(model, conditions, schedule, device, generator, context):
            seen.append((conditions.copy(), context[0].copy(), context[1].copy()))
            return np.full(conditions.shape[:2], float(len(seen)), np.float32)       # epoch k returns k + 1

        result = self.generate("fake", "--subjects", "S002", "S001", sampler=fake)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(seen), 14)                                  # one call per epoch, both nights at once
        self.assertEqual(seen[0][0].shape[0], 2)
        self.assertFalse(seen[0][2].any())                               # the first window: no neighbour
        np.testing.assert_array_equal(seen[3][1][:, 0, :, 0], 3.0)       # epoch 3 sees what epoch 2 got
        self.assertEqual(seen[3][2].tolist(), [[True, False]] * 2)       # t+1 always masked
        self.assertTrue(seen[6][2][:, 0].all())                          # after the unusable epoch 5: generated
        self.assertFalse(seen[8][2].any())                               # after the gap: no neighbour
        _, weights, config = gcn.load_model(self.ctx_run / "last.pt", "cpu")
        cohort = pt.PpgCohort(config)
        cohort.scaler = weights["scaler"]
        columns = pt.context_channels(config)
        real = cohort.window_array("S001", 2)
        np.testing.assert_array_equal(seen[3][1][0, 0, :, 1:], real[:, columns][:, 1:])   # real stage and events
        np.testing.assert_array_equal(seen[2][0][0][:, 1:], real[:, 1:])                   # the night's conditions
        out = self.folder / "fake"
        with np.load(out / "subjects" / "S002.npz") as z:
            self.assertEqual(z["generated_ppg"].shape, (14, 1500))
            np.testing.assert_array_equal(z["generated_ppg"][:, 0], np.arange(1, 15))
            self.assertEqual(z["apnea_25hz"].shape, (14, 750))
            for key in ("stages", "epoch_index", "epoch_ok"):
                np.testing.assert_array_equal(z[key], cohort.records["S002"][key])
        manifest = json.loads((out / "generation.json").read_text())
        self.assertEqual(manifest["options"]["subjects"], ["S001", "S002"])
        self.assertEqual(manifest["checkpoint"]["source"], str(self.ctx_run / "last.pt"))
        self.assertTrue((out / "checkpoint.pt").is_file())
        self.assertFalse((out / "rollout" / "windows.f32").exists())     # removed once every night is written
        again = self.generate("fake", "--subjects", "S001", "S002", sampler=fake)
        self.assertEqual((again["status"], len(seen)), ("completed", 14))  # a finished output is not redone

    def test_pausing_and_continuing_gives_the_same_nights(self):
        whole = self.generate("whole", "--subjects", "S001", "S003")
        self.assertEqual(whole["status"], "completed")
        parts = [self.generate("parts", "--subjects", "S001", "S003", "--max-hours", "1e-9")]
        while parts[-1]["status"] == "paused" and len(parts) < 30:
            parts.append(self.generate("parts", "--subjects", "S001", "S003", "--max-hours", "1e-9"))
        self.assertEqual(parts[0]["next_epoch"], 1)                      # pauses after its first epoch
        self.assertEqual(parts[-1]["status"], "completed")
        self.assertGreater(len(parts), 10)
        for sid in ("S001", "S003"):
            with np.load(self.folder / "whole" / "subjects" / f"{sid}.npz") as a, \
                    np.load(self.folder / "parts" / "subjects" / f"{sid}.npz") as b:
                np.testing.assert_array_equal(a["generated_ppg"], b["generated_ppg"])
                self.assertTrue(np.isfinite(a["generated_ppg"]).all())
                self.assertGreater(float(np.abs(a["generated_ppg"]).mean()), 0.0)

    def test_refusals(self):
        with self.assertRaises(SystemExit):                              # the independent model
            self.generate("base", run=self.folder / "base_run")
        self.generate("once", "--subjects", "S001", "--max-hours", "1e-9")
        with self.assertRaises(SystemExit):                              # another checkpoint into the same folder
            self.generate("once", "--subjects", "S001", checkpoint="best")
        with self.assertRaises(SystemExit):                              # other participants
            self.generate("once", "--subjects", "S001", "S002")
        with self.assertRaises(SystemExit):                              # not in the cohort
            self.generate("unknown", "--subjects", "S777")

    def bridge(self, name, selection, sampler=None, run=None):
        from scripts import generate_context_bridge as gcb

        path = self.folder / f"{name}.json"
        path.write_text(json.dumps(selection))
        with contextlib.redirect_stdout(io.StringIO()):
            return gcb.main(["--run", str(run or self.ctx_run), "--checkpoint", "last", "--epochs-json", str(path),
                             "--output-dir", str(self.folder / name), "--device", "cpu", "--allow-cpu"],
                            sampler=sampler)

    def test_bridge_regenerates_chosen_epochs_from_real_neighbours(self):
        import ppg_training as pt
        from scripts import generate_context_bridge as gcb
        from scripts import generate_context_nights as gcn

        calls = []

        def fake(model, conditions, schedule, device, generator, context):
            calls.append((conditions.copy(), context[0].copy(), context[1].copy()))
            return np.full(conditions.shape[:2], 100.0 + len(calls), np.float32)

        result = self.bridge("bridged", {"S001": [12, 3, 6, 7, 8]}, sampler=fake)
        self.assertEqual((result["runs"], result["windows"]), (4, 5))     # 3 | 6, 7 | 8 (after the gap) | 12
        self.assertEqual(len(calls), 2)                                    # step 0: four runs, step 1: one
        _, neigh, avail = calls[0]
        _, weights, config = gcn.load_model(self.ctx_run / "last.pt", "cpu")
        cohort = pt.PpgCohort(config)
        cohort.scaler = weights["scaler"]
        columns = pt.context_channels(config)
        self.assertEqual(avail.tolist(), [[True, True], [False, False], [False, True], [True, True]])
        np.testing.assert_array_equal(neigh[0, 0], cohort.window_array("S001", 2)[:, columns])     # real before
        np.testing.assert_array_equal(neigh[0, 1], cohort.window_array("S001", 4)[:, columns])     # real after
        _, neigh, avail = calls[1]
        self.assertEqual(avail.tolist(), [[True, False]])                  # 7: generated 6 before, 8 after the gap
        np.testing.assert_array_equal(neigh[0, 0, :, 0], 101.0)
        with np.load(self.folder / "bridged" / "subjects" / "S001.npz") as z:
            ppg, bridged = z["generated_ppg"], z["bridged"]
            self.assertEqual(sorted(np.flatnonzero(bridged).tolist()), [3, 6, 7, 8, 12])
            np.testing.assert_array_equal(ppg[7], 102.0)
            np.testing.assert_array_equal(ppg[3], 101.0)
            np.testing.assert_array_equal(ppg[0], cohort.window_array("S001", 0)[:, 0])
            self.assertEqual(z["apnea_25hz"].shape, (14, 750))
        manifest = json.loads((self.folder / "bridged" / "generation.json").read_text())
        self.assertEqual(manifest["selection"]["windows"], 5)
        self.assertIn("data_dir", manifest)
        self.assertEqual(gcb.runs_of([1, 2, 4], np.array([0, 1, 2, 3, 4])), [(1, 3), (4, 5)])
        with self.assertRaises(SystemExit):                                # never overwritten
            self.bridge("bridged", {"S001": [3]}, sampler=fake)
        with self.assertRaises(SystemExit):
            self.bridge("unknown", {"S777": [3]}, sampler=fake)
        with self.assertRaises(SystemExit):
            self.bridge("outside", {"S001": [14]}, sampler=fake)

    def test_bridge_output_converts_to_ibi(self):
        from scripts import ppg_nights_to_ibi

        self.bridge("bridge_ibi", {"S001": [3, 4, 9], "S002": [0, 13]})
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            ppg_nights_to_ibi.main(["--nights", str(self.folder / "bridge_ibi")])
        nights = self.folder / "bridge_ibi" / "ibi_elgendi_local_fix" / "night_npz"
        self.assertEqual(sorted(p.name for p in nights.glob("S*.npz")), ["S001.npz", "S002.npz"])

    def test_ibi_conversion_reads_the_output(self):
        from scripts import ppg_nights_to_ibi

        self.generate("for_ibi", "--subjects", "S001", "S002")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            ppg_nights_to_ibi.main(["--nights", str(self.folder / "for_ibi")])
        nights = self.folder / "for_ibi" / "ibi_elgendi_local_fix" / "night_npz"
        self.assertEqual(sorted(p.name for p in nights.glob("S*.npz")), ["S001.npz", "S002.npz"])
        with np.load(nights / "S001.npz") as z:
            self.assertEqual(z["data"].shape, (14 * 750, 1))


class ContextFoldConfigTests(unittest.TestCase):
    """scripts/make_context_fold_configs.py: fold 0's context settings on the other folds' configurations."""

    def setUp(self):
        from test_ppg_training import tiny_config, write_cohort

        self.temporary = tempfile.TemporaryDirectory()
        self.folder = Path(self.temporary.name)
        data, metadata = write_cohort(self.folder)
        self.configs = self.folder / "fold_configs"
        self.configs.mkdir()
        runs = self.folder / "runs"
        for k, excluded in enumerate((["S001"], ["S002"], ["S003"])):
            given = dict(data_dir=str(data), metadata_path=str(metadata), output_root=str(runs),
                         exclude_subjects=excluded, stage_condition="n1n2", training=dict(epochs=300))
            (self.configs / f"fold{k}.json").write_text(json.dumps(given))
            if k < 2:
                (runs / f"ppg50n1n2_fold{k}").mkdir(parents=True)
                (runs / f"ppg50n1n2_fold{k}" / "best.pt").write_bytes(b"x")
        template = json.loads((self.configs / "fold0.json").read_text())
        template["training"]["epochs"] = 30
        template["context"] = dict(CONTEXT, init_checkpoint=str(runs / "ppg50n1n2_fold0" / "best.pt"))
        self.template = self.configs / "fold0_context_self.json"
        self.template.write_text(json.dumps(template))
        self.runs = runs
        tiny_config(data, metadata, runs)                                     # the synthetic cohort loads

    def tearDown(self):
        self.temporary.cleanup()

    def make(self, *folds):
        from scripts import make_context_fold_configs as mc

        with contextlib.redirect_stdout(io.StringIO()):
            return mc.main(["--template", str(self.template), "--folds", *map(str, folds)])

    def test_applies_the_template_changes_to_another_fold(self):
        out = self.make(1)
        self.assertEqual(out["written"], ["fold1_context_self.json"])
        self.assertEqual(sorted(out["changed"]), sorted(["training.epochs"] + [f"context.{k}" for k in CONTEXT]
                                                         + ["context.init_checkpoint"]))
        config = json.loads((self.configs / "fold1_context_self.json").read_text())
        self.assertEqual(config["exclude_subjects"], ["S002"])                 # fold 1's test participants
        self.assertEqual(config["training"]["epochs"], 30)
        self.assertEqual(config["context"]["attention"], "self")
        self.assertEqual(config["context"]["init_checkpoint"], str(self.runs / "ppg50n1n2_fold1" / "best.pt"))
        self.assertEqual(config["stage_condition"], "n1n2")
        with self.assertRaises(SystemExit):                                   # never overwritten
            self.make(1)

    def test_refuses_a_fold_without_its_generator_and_writes_nothing(self):
        with self.assertRaises(SystemExit):
            self.make(1, 2)                                                   # no ppg50n1n2_fold2/best.pt
        self.assertFalse((self.configs / "fold1_context_self.json").exists())
        with self.assertRaises(SystemExit):
            self.make(0)                                                      # the template's own fold


if __name__ == "__main__":
    unittest.main()
