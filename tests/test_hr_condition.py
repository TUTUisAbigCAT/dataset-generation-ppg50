"""Heart-rate level and spread conditions (hr_condition.py) on the synthetic cohort, CPU only."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

HAVE_TORCH = importlib.util.find_spec("torch") is not None
CONTEXT = dict(enabled=True, patch_samples=25, encoder_layers=1, heads=4, attention="self")
HR = dict(enabled=True, level_epochs=3, spread="rmssd", spread_epochs=1, workers=1)


class StatisticsTests(unittest.TestCase):
    def test_rmssd_breaks_at_gaps(self):
        import hr_condition as hr

        ibi = np.repeat([0.9, 1.0, 0.0, 1.1, 0.95], 150)
        self.assertAlmostEqual(hr.rmssd_ms(ibi), np.sqrt((100 ** 2 + 150 ** 2) / 2))
        self.assertTrue(np.isnan(hr.rmssd_ms(np.repeat([0.9, 0.0], 375))))      # one beat: no difference

    def test_centred_mean_stays_inside_the_recording_stretch(self):
        import hr_condition as hr

        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        index = np.array([0, 1, 2, 10, 11, 12])                               # a gap after the third epoch
        usable = np.array([True, True, False, True, True, True])
        out = hr.centred_mean(values, index, usable, 1)
        np.testing.assert_allclose(out, [1.5, 1.5, 2.0, 4.5, 5.0, 5.5])          # 3 unusable; no mean over the gap

    def test_conditions_fall_back_to_the_participant_median(self):
        import hr_condition as hr

        stats = dict(level_ms=np.array([800.0, 820.0, np.nan, 900.0, 910.0]),
                     sd_ms=np.full(5, 30.0), rmssd_ms=np.array([40.0, 50.0, np.nan, 20.0, 25.0]),
                     valid=np.array([1.0, 1.0, 0.0, 0.2, 1.0]))
        options = dict(hr.DEFAULTS, level_epochs=1, spread_epochs=1)
        values, usable = hr.conditions(stats, np.arange(5), np.ones(5, bool), options)
        self.assertEqual(usable.tolist(), [True, True, False, False, True])    # epoch 3: 20 % valid
        np.testing.assert_allclose(values[:, 0], [800, 820, 820, 820, 910])     # median of 800, 820, 910
        np.testing.assert_allclose(values[[0, 4], 1], np.log([40.0, 25.0]))
        np.testing.assert_allclose(values[2, 1], np.median(np.log([40.0, 50.0, 25.0])))
        filtered, usable = hr.conditions(stats, np.arange(5), np.array([1, 0, 1, 1, 1], bool), options)
        self.assertFalse(usable[1])                                               # not epoch_ok
        self.assertTrue(np.isfinite(filtered).all())

    def test_check_rejects_bad_options(self):
        import hr_condition as hr

        for bad in (dict(level_epochs=4), dict(spread_epochs=0), dict(spread="mad"), dict(min_valid=0),
                    dict(workers=0)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                hr.check(dict(hr.DEFAULTS, **bad))


@unittest.skipUnless(HAVE_TORCH, "torch is needed")
class CohortAndTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_ppg_training import tiny_config, write_cohort

        cls.temporary = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.temporary.name)
        cls.data, cls.metadata = write_cohort(cls.folder)
        cls.tiny_config = staticmethod(tiny_config)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def config(self, **overrides):
        return self.tiny_config(self.data, self.metadata, self.folder / "runs", **overrides)

    def test_epoch_statistics_follow_the_pulse_rate(self):
        import hr_condition as hr

        stats = hr.participant_stats(self.data / "S001.npz")                  # synthetic beats every 0.8 s
        self.assertGreater(float(np.median(stats["valid"])), 0.8)
        self.assertAlmostEqual(float(np.nanmedian(stats["level_ms"])), 800.0, delta=15.0)
        later = hr.participant_stats(self.data / "S003.npz")                  # every 0.9 s
        self.assertAlmostEqual(float(np.nanmedian(later["level_ms"])), 900.0, delta=15.0)

    def test_channels_scaler_and_window_values(self):
        import ppg_training as pt

        config = self.config(hr_condition=HR)
        names = pt.channel_names(config)
        self.assertEqual(names[-2:], ("ibi_level", "ibi_spread"))
        self.assertEqual(pt.channel_names(self.config())[-1], "apnea_event")    # off: no new channels
        cohort = pt.PpgCohort(config)
        scaler = cohort.fit_scaler(cohort.subjects)
        self.assertEqual(scaler["hr_condition"]["channels"], ["ibi_level", "ibi_spread"])
        self.assertGreater(scaler["hr_condition"]["usable_epochs"], 50)
        arrays = {sid: cohort.window_array(sid, 2) for sid in cohort.subjects}
        for array in arrays.values():
            self.assertEqual(array.shape[1], len(names))
            self.assertTrue(np.all(array[:, -2:] == array[:1, -2:]))          # constant over the window
        levels = [float(arrays[s][0, -2]) for s in sorted(cohort.subjects)]
        self.assertEqual(levels, sorted(levels))                                # slower pulse: higher level
        stats = np.concatenate([cohort.records[s]["hr"][cohort.records[s]["hr_usable"]] for s in cohort.subjects])
        z = (stats - np.asarray(scaler["hr_condition"]["mean"])) / np.asarray(scaler["hr_condition"]["std"])
        np.testing.assert_allclose(z.mean(axis=0), 0.0, atol=1e-9)
        self.assertTrue((self.folder / "runs" / "hr_epoch_stats" / "S001.npz").is_file())   # cached

    def test_cache_is_read_and_renewed_when_the_file_changes(self):
        import hr_condition as hr

        cache = self.folder / "cache"
        first = hr.all_stats([self.data / "S002.npz"], cache, workers=1)
        with mock.patch.object(hr, "epoch_stats", side_effect=AssertionError("recomputed")):
            again = hr.all_stats([self.data / "S002.npz"], cache, workers=1)
        np.testing.assert_array_equal(first["S002"]["level_ms"], again["S002"]["level_ms"])
        path = self.data / "S002.npz"
        stamp = path.stat().st_mtime_ns + 10 ** 9
        os.utime(path, ns=(stamp, stamp))
        with mock.patch.object(hr, "epoch_stats", wraps=hr.epoch_stats) as computed:
            hr.all_stats([path], cache, workers=1)
        self.assertEqual(computed.call_count, 1)
        parallel = hr.all_stats([self.data / "S001.npz", self.data / "S002.npz"], self.folder / "cache2", workers=2)
        self.assertEqual(sorted(parallel), ["S001", "S002"])

    def test_config_rules(self):
        with self.assertRaises(ValueError):
            self.config(hr_condition=dict(HR, level_epochs=2))
        with self.assertRaises(ValueError):
            self.config(init_checkpoint="a.pt", context=dict(CONTEXT, init_checkpoint="b.pt"))

    def test_start_from_a_model_without_the_channels_is_that_model(self):
        """Zero weights for the new channels: the warm-started model gives the old model's output."""
        import torch
        import ppg_training as pt
        from scripts import train_ppg

        base_path, base_run = self.folder / "ctx.json", self.folder / "ctx_run"
        base_path.write_text(json.dumps(self.config(context=CONTEXT)))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            train_ppg.main(["--config", str(base_path), "--output-dir", str(base_run), "--device", "cpu", "--allow-cpu"])
        weights = torch.load(base_run / "best.pt", map_location="cpu", weights_only=False)
        config = self.config(context=CONTEXT, hr_condition=HR, init_checkpoint=str(base_run / "best.pt"))
        cohort = pt.PpgCohort(config)
        cohort.fit_scaler([s for s in cohort.subjects])
        channels = pt.channel_names(config)
        torch.manual_seed(1)
        model = pt.build_model(config, len(channels)).eval()
        info = pt.load_initial_weights(model, config, channels, cohort.scaler)
        self.assertEqual(info["added_channels"], ["ibi_level", "ibi_spread"])
        old = pt.build_model(pt.load_config(None, weights["config"]), len(weights["channels"])).eval()
        old.load_state_dict(weights["ema"])
        with torch.no_grad():                   # the zero-initialised last layer barely moved in one epoch
            for mine, theirs in zip(model.final_conv[2].parameters(), old.final_conv[2].parameters()):
                theirs.copy_(torch.randn_like(theirs))
                mine.copy_(theirs)
        window = torch.from_numpy(cohort.window_array("S001", 3))[None]
        neighbours, available = (torch.from_numpy(a)[None] for a in cohort.context_arrays("S001", 3))
        steps = torch.tensor([[2]])
        with torch.no_grad():
            new_out = model(window, steps, model.encode_context(neighbours, available))
            window[..., -2:] += 5.0                                             # any condition value
            moved = model(window, steps, model.encode_context(neighbours, available))
            old_out = old(window[..., :-2], steps, old.encode_context(neighbours, available))
        self.assertGreater(float(old_out.abs().max()), 0.1)
        torch.testing.assert_close(new_out, old_out, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(moved, old_out, atol=1e-5, rtol=1e-5)

        other = self.config(context=CONTEXT, hr_condition=HR, apnea_condition=False,
                            init_checkpoint=str(base_run / "best.pt"))
        with self.assertRaisesRegex(ValueError, "channels"):
            pt.load_initial_weights(pt.build_model(other, len(pt.channel_names(other))), other,
                                    pt.channel_names(other), cohort.scaler)
        stranger = dict(cohort.scaler, subjects=cohort.scaler["subjects"][:-1])
        with self.assertRaisesRegex(ValueError, "other participants"):
            pt.load_initial_weights(pt.build_model(config, len(channels)), config, channels, stranger)

    def test_hr_run_trains_resumes_and_generates_nights(self):
        import ppg_training as pt
        from scripts import generate_context_bridge as gcb
        from scripts import make_hr_fold_configs as mk
        from scripts import train_ppg

        runs = self.folder / "hr_runs"
        source = runs / "ctx_fold0"
        source.mkdir(parents=True)
        config = self.config(context=CONTEXT)
        (source / "config.json").write_text(json.dumps(config))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            train_ppg.main(["--config", str(source / "config.json"), "--output-dir", str(source / "trained"),
                            "--device", "cpu", "--allow-cpu"])
        (source / "checkpoints").mkdir()
        (source / "checkpoints" / "epoch_001.pt").write_bytes((source / "trained" / "best.pt").read_bytes())
        configs = self.folder / "hr_configs"
        with contextlib.redirect_stdout(io.StringIO()):
            mk.main(["--runs", str(runs), "--source", "ctx_fold{fold}", "--checkpoint", "1", "--folds", "0",
                     "--output-dir", str(configs), "--epochs", "1", "--level-epochs", "3"])
        made = json.loads((configs / "fold0_context_hr.json").read_text())
        self.assertTrue(made["hr_condition"]["enabled"])
        self.assertIsNone(made["context"]["init_checkpoint"])
        self.assertTrue(made["init_checkpoint"].endswith("epoch_001.pt"))
        with self.assertRaises(SystemExit):                                   # never overwritten
            with contextlib.redirect_stdout(io.StringIO()):
                mk.main(["--runs", str(runs), "--source", "ctx_fold{fold}", "--checkpoint", "1", "--folds", "0",
                         "--output-dir", str(configs)])
        with self.assertRaises(SystemExit):                                   # no such checkpoint
            mk.main(["--runs", str(runs), "--source", "ctx_fold{fold}", "--checkpoint", "9", "--folds", "0",
                     "--output-dir", str(self.folder / "elsewhere")])

        made["hr_condition"]["workers"] = 1
        (configs / "fold0_context_hr.json").write_text(json.dumps(made))
        out = runs / "hr_fold0"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            first = train_ppg.main(["--config", str(configs / "fold0_context_hr.json"), "--output-dir", str(out),
                                    "--device", "cpu", "--allow-cpu"])
            second = train_ppg.main(["--resume", str(out), "--epochs", "2", "--device", "cpu", "--allow-cpu"])
        self.assertEqual((first["status"], second["status"]), ("completed", "completed"))
        summary = json.loads((out / "run_summary.json").read_text())
        self.assertEqual(summary["initialized_from"]["added_channels"], ["ibi_level", "ibi_spread"])
        self.assertEqual(summary["channels"][-2:], ["ibi_level", "ibi_spread"])
        self.assertIn("scaler", summary["hr_condition"])
        self.assertTrue((out / "source" / "hr_condition.py").is_file())          # in the run's code snapshot
        import torch
        trained = torch.load(out / "last.pt", map_location="cpu", weights_only=False)["model"]
        self.assertGreater(float(trained[pt.INIT_CONV_WEIGHT][:, -2:].abs().sum()), 0.0)   # the new inputs learn

        # an old run without the new keys still resumes
        old = self.folder / "old_run"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            train_ppg.main(["--config", str(source / "config.json"), "--output-dir", str(old), "--device", "cpu",
                            "--allow-cpu"])
        import torch
        state = torch.load(old / "state.pt", map_location="cpu", weights_only=False)
        for key in ("hr_condition", "init_checkpoint"):
            state["config"].pop(key)
        torch.save(state, old / "state.pt")
        saved = json.loads((old / "config.json").read_text())
        for key in ("hr_condition", "init_checkpoint"):
            saved.pop(key, None)
        (old / "config.json").write_text(json.dumps(saved))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            resumed = train_ppg.main(["--resume", str(old), "--epochs", "2", "--device", "cpu", "--allow-cpu"])
        self.assertEqual(resumed["status"], "completed")

        # bridge generation reads the new conditions through window_array
        seen = []

        def fake(model, conditions, schedule, device, generator, context):
            seen.append(conditions.copy())
            return np.zeros(conditions.shape[:2], np.float32)

        selection = self.folder / "selection.json"
        selection.write_text(json.dumps({"S001": [3, 4]}))
        with contextlib.redirect_stdout(io.StringIO()):
            gcb.main(["--run", str(out), "--checkpoint", "last", "--epochs-json", str(selection),
                      "--output-dir", str(self.folder / "hr_bridge"), "--device", "cpu", "--allow-cpu"], sampler=fake)
        self.assertEqual(seen[0].shape[-1], len(summary["channels"]))
        cohort = pt.PpgCohort(pt.load_config(None, made))
        cohort.scaler = summary["scaler"]
        np.testing.assert_allclose(seen[0][0], cohort.window_array("S001", 3), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
