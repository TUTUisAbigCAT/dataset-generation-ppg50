"""Cross-attention to the neighbouring windows (context_model.py) on the synthetic cohort, CPU only."""
from __future__ import annotations

import contextlib
import csv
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

CONTEXT = dict(enabled=True, patch_samples=25, encoder_layers=1, heads=4)


@unittest.skipUnless(HAVE_TORCH, "torch is needed")
class ContextModelTests(unittest.TestCase):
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

    def config(self, **context):
        return self.tiny_config(self.data, self.metadata, self.folder / "runs", context=dict(CONTEXT, **context))

    def base_config(self):
        return self.tiny_config(self.data, self.metadata, self.folder / "runs")

    def test_time_axis_is_the_agreed_table(self):
        import ppg_training as pt

        model = pt.build_model(self.config(), 11)
        times = {k: v.numpy() for k, v in model.times.items()}
        np.testing.assert_allclose(times["query"], np.arange(1500) * 0.02)
        np.testing.assert_allclose(times["previous"], -29.75 + 0.5 * np.arange(60))
        np.testing.assert_allclose(times["next"], 30.25 + 0.5 * np.arange(60))
        self.assertEqual((times["query"][-1], times["previous"][-1], times["next"][-1]), (29.98, -0.25, 59.75))
        fine = pt.build_model(self.config(patch_samples=10), 11).times     # 0.2 s tokens
        self.assertEqual(fine["previous"].numel(), 150)
        np.testing.assert_allclose(fine["previous"][[0, -1]].numpy(), [-29.9, -0.1])
        np.testing.assert_allclose(fine["next"][[0, -1]].numpy(), [30.1, 59.9])

    def test_rope_scores_depend_only_on_the_signed_time_difference(self):
        import torch
        from context_model import rope_angles, rope_periods, rotate

        g = torch.Generator().manual_seed(0)
        q, k = torch.randn(3, 7, 32, generator=g), torch.randn(3, 5, 32, generator=g)
        tq = torch.rand(7, generator=g, dtype=torch.float64) * 30
        tk = torch.rand(5, generator=g, dtype=torch.float64) * 90 - 30
        periods = rope_periods(32, 1.0, 200.0)

        def scores(shift_q, shift_k):
            rq, rk = rotate(q, *rope_angles(tq + shift_q, periods)), rotate(k, *rope_angles(tk + shift_k, periods))
            return rq @ rk.transpose(-1, -2)

        base = scores(0.0, 0.0)
        torch.testing.assert_close(scores(100.0, 100.0), base, atol=1e-4, rtol=1e-4)        # whole axis moved
        self.assertGreater(float((scores(0.0, 5.0) - base).abs().max()), 1e-2)               # distance changed
        # the sign of t_q - t_k matters: a key 2 s in the past is not a key 2 s in the future
        one_q, one_k = torch.randn(1, 1, 32, generator=g), torch.randn(1, 1, 32, generator=g)
        at = lambda tq_, tk_: float(rotate(one_q, *rope_angles(torch.tensor([tq_], dtype=torch.float64), periods))
                                    @ rotate(one_k, *rope_angles(torch.tensor([tk_], dtype=torch.float64), periods)).transpose(-1, -2))
        self.assertNotAlmostEqual(at(10.0, 8.0), at(10.0, 12.0), places=3)

    def test_new_model_equals_the_base_model(self):
        import torch
        import ppg_training as pt

        torch.manual_seed(0)
        base = pt.build_model(self.base_config(), 11).eval()
        with torch.no_grad():                   # upstream's last layer starts at zero: give it weights
            for parameter in base.final_conv[2].parameters():
                parameter.normal_()
        model = pt.build_model(self.config(), 11).eval()
        result = model.load_state_dict(base.state_dict(), strict=False)
        self.assertEqual(result.unexpected_keys, [])
        self.assertTrue(result.missing_keys and all(k.startswith(("context_prev.", "context_next.", "cross_attention."))
                                                    for k in result.missing_keys))
        x, steps = torch.randn(3, 1500, 11), torch.tensor([[0], [5], [3]])
        neighbours = torch.randn(3, 2, 1500, len(pt.context_channels(self.config())))
        with torch.no_grad():
            expected = base(x, steps)
            both = torch.ones(3, 2, dtype=torch.bool)
            none = torch.zeros(3, 2, dtype=torch.bool)
            torch.testing.assert_close(model(x, steps), expected, atol=0, rtol=0)                  # no context
            torch.testing.assert_close(model(x, steps, model.encode_context(neighbours, both)), expected,
                                       atol=1e-6, rtol=1e-6)                                     # W_out = 0
            for attention in model.cross_attention:
                attention.out.weight.normal_(0, 0.5)
            with_context = model(x, steps, model.encode_context(neighbours, both))
            self.assertGreater(float((with_context - expected).abs().max()), 1e-4)
            torch.testing.assert_close(model(x, steps, model.encode_context(neighbours, none)), expected,
                                       atol=1e-6, rtol=1e-6)                                         # none there
            only_prev = model(x, steps, model.encode_context(neighbours, torch.tensor([[True, False]] * 3)))
            changed = neighbours.clone()
            changed[:, 1] += 5.0                                                                  # a masked next
            again = model(x, steps, model.encode_context(changed, torch.tensor([[True, False]] * 3)))
            torch.testing.assert_close(again, only_prev, atol=1e-6, rtol=1e-6)

    def test_output_projection_learns_from_the_first_step(self):
        import torch
        import ppg_training as pt

        config = self.config()
        model = pt.build_model(config, 11)
        with torch.no_grad():                   # as after a first update of upstream's zero last layer
            for parameter in model.final_conv[2].parameters():
                parameter.normal_()
        schedule = pt.build_diffusion(config, torch.device("cpu"))
        neighbours = torch.randn(4, 2, 1500, len(pt.context_channels(config)))
        loss = pt.diffusion_loss(model, torch.randn(4, 1500, 11), schedule,
                                 context=(neighbours, torch.ones(4, 2, dtype=torch.bool)))
        loss.backward()
        self.assertTrue(all(float(a.out.weight.grad.abs().max()) > 0 for a in model.cross_attention))
        out = pt.sample(model.eval(), torch.randn(2, 1500, 11), schedule, generator=torch.Generator().manual_seed(1),
                        context=(neighbours[:2], torch.tensor([[True, False], [False, False]])))
        self.assertEqual(tuple(out.shape), (2, 1500))
        dropped = pt.drop_context(torch.ones(1000, 2, dtype=torch.bool), dict(drop_prev=0.0, drop_next=1.0))
        self.assertTrue(bool(dropped[:, 0].all()) and not bool(dropped[:, 1].any()))

    def test_neighbours_are_only_usable_epochs_30_s_away(self):
        import ppg_training as pt

        config = self.config()
        cohort = pt.PpgCohort(config)
        cohort.fit_scaler(cohort.subjects)
        # fixture: epoch 5 is not usable, and epoch_index jumps between rows 7 and 8
        expected = {0: (None, 1), 4: (3, None), 6: (None, 7), 7: (6, None), 8: (None, 9), 13: (12, None)}
        for row, rows in expected.items():
            self.assertEqual(cohort.neighbour_rows("S001", row), rows, row)
        neighbours, available = cohort.context_arrays("S001", 7)
        columns = pt.context_channels(config)
        self.assertEqual([pt.channel_names(config)[i] for i in columns],
                         ["PPG", "stage_W", "stage_Light", "stage_REM", "stage_Deep", "apnea_event"])
        self.assertEqual(neighbours.shape, (2, 1500, 6))
        self.assertEqual(available.tolist(), [True, False])
        np.testing.assert_array_equal(neighbours[0], cohort.window_array("S001", 6)[:, columns])
        self.assertFalse(neighbours[1].any())
        everything = pt.PpgCohort(dict(config, epoch_filter="all"))
        self.assertEqual(everything.neighbour_rows("S001", 4), (3, 5))     # epoch 5 counts without the filter

    def test_init_checkpoint_of_the_same_participants_only(self):
        import torch
        import ppg_training as pt

        base_config, config = self.base_config(), self.config()
        cohort = pt.PpgCohort(config)
        scaler = cohort.fit_scaler(cohort.subjects)
        channels = pt.channel_names(config)
        base = pt.build_model(base_config, len(channels))
        path = self.folder / "base_best.pt"
        torch.save(dict(schema=pt.SCHEMA, config=base_config, channels=list(channels), scaler=scaler, epoch=7,
                        model=base.state_dict(), ema=base.state_dict(), validation=dict(ibi_w1_ms=12.5)), path)
        config["context"]["init_checkpoint"] = str(path)
        model = pt.build_model(config, len(channels))
        info = pt.load_initial_weights(model, config, channels, scaler)
        self.assertEqual((info["checkpoint_epoch"], info["checkpoint_ibi_w1_ms"]), (7, 12.5))
        for name, tensor in base.state_dict().items():
            self.assertTrue(torch.equal(model.state_dict()[name], tensor), name)
        other = dict(scaler, subjects=scaler["subjects"][1:])                    # e.g. another fold
        with self.assertRaisesRegex(ValueError, "other participants"):
            pt.load_initial_weights(pt.build_model(config, len(channels)), config, channels, other)
        self.assertIsNone(pt.load_initial_weights(base, base_config, channels, scaler))

    def test_context_run_trains_resumes_and_old_runs_still_resume(self):
        import torch
        import ppg_generation as pg
        import ppg_training as pt
        from scripts import train_ppg

        config = self.config()
        config_path = self.folder / "context.json"
        config_path.write_text(json.dumps(config))
        out = self.folder / "context_run"
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            train_ppg.main(["--config", str(config_path), "--output-dir", str(out), "--check-only"])
        text = printed.getvalue()
        check = json.loads(text[text.index("{"):])         # after S4's extension notice
        self.assertEqual(check["model_output_shape"], [1, 1, 1500])
        self.assertGreater(check["context"]["training_windows_with_previous"], 0)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            first = train_ppg.main(["--config", str(config_path), "--output-dir", str(out), "--device", "cpu",
                                    "--allow-cpu"])
            self.assertEqual(first["status"], "completed")
            second = train_ppg.main(["--resume", str(out), "--epochs", "2", "--device", "cpu", "--allow-cpu"])
        self.assertEqual(second["status"], "completed")
        rows = list(csv.DictReader((out / "metrics.csv").read_text().splitlines()))
        self.assertEqual([int(r["epoch"]) for r in rows], [1, 2])
        self.assertTrue(all(np.isfinite(float(r["train_loss"])) and np.isfinite(float(r["ibi_w1_ms"])) for r in rows))
        best = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
        self.assertTrue(any(k.startswith("cross_attention.") for k in best["ema"]))
        self.assertTrue((out / "source" / "context_model.py").is_file())
        with self.assertRaisesRegex(ValueError, "not implemented yet"):
            pg.load_generator(out / "best.pt", "cpu")
        from scripts import check_context
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            checked = check_context.main([str(out), "--device", "cpu", "--sample",
                                          "--output-dir", str(self.folder / "context_check")])
        self.assertTrue((self.folder / "context_check" / "context_check.json").is_file())
        self.assertEqual(checked["checkpoint_epoch"], 2)
        for row in checked["denoising"].values():
            self.assertEqual(len(row["attention_share"]), 1)
            self.assertTrue(all(np.isfinite(row[v]["x0_mse"]) for v in ("real", "next_masked", "both_masked")))
        self.assertEqual(set(checked["sampling"]), {"real", "previous_only", "both_masked"})   # no init checkpoint
        self.assertIn("rmssd_gen", checked["sampling"]["real"]["by_stage"]["all"])
        saved = np.load(self.folder / "context_check" / "sampled_windows.npz")
        self.assertEqual(saved["gen_real"].shape, saved["real"].shape)
        self.assertEqual(len(saved["stages"]), checked["validation_windows"])

        # warm start from a base run of the same participants
        base_path, base_out = self.folder / "base.json", self.folder / "base_run"
        base_path.write_text(json.dumps(self.base_config()))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            train_ppg.main(["--config", str(base_path), "--output-dir", str(base_out), "--device", "cpu", "--allow-cpu"])
            warm = self.config(init_checkpoint=str(base_out / "best.pt"))
            (self.folder / "warm.json").write_text(json.dumps(warm))
            train_ppg.main(["--config", str(self.folder / "warm.json"), "--output-dir", str(self.folder / "warm_run"),
                            "--device", "cpu", "--allow-cpu"])
        summary = json.loads((self.folder / "warm_run" / "run_summary.json").read_text())
        self.assertEqual(summary["initialized_from"]["checkpoint_epoch"], 1)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            warm_check = check_context.main([str(self.folder / "warm_run"), "--device", "cpu", "--sample",
                                             "--output-dir", str(self.folder / "warm_check")])
        self.assertEqual(warm_check["baseline"], str(base_out / "best.pt"))       # the run's init checkpoint
        self.assertEqual(set(warm_check["sampling"]), {"real", "previous_only", "both_masked", "baseline"})
        np.testing.assert_array_equal(np.load(self.folder / "warm_check" / "sampled_windows.npz")["real"],
                                      np.load(self.folder / "context_check" / "sampled_windows.npz")["real"])

        # a run saved before the context key existed (folds 0-4 now) continues unchanged
        legacy = self.folder / "legacy_run"
        import shutil
        shutil.copytree(base_out, legacy)
        saved = json.loads((legacy / "config.json").read_text())
        saved.pop("context")
        (legacy / "config.json").write_text(json.dumps(saved))
        state = torch.load(legacy / "state.pt", map_location="cpu", weights_only=False)
        state["config"].pop("context")
        torch.save(state, legacy / "state.pt")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            longer = train_ppg.main(["--resume", str(legacy), "--epochs", "2", "--device", "cpu", "--allow-cpu"])
        self.assertEqual(longer["status"], "completed")
        self.assertNotIn("context", json.loads((base_out / "run_summary.json").read_text()))
        model, _ = pg.load_generator(legacy / "best.pt", "cpu")            # base generators still load
        self.assertNotIn("cross_attention", dict(model.named_children()))


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAVE_TORCH, "torch is needed")
class NightCheckTests(unittest.TestCase):
    """scripts/context_night_check.py: night structure, seams, neighbours and a tiny end-to-end run."""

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

    def nights(self, **context):
        import ppg_training as pt
        from scripts import context_night_check as nc

        config = self.tiny_config(self.data, self.metadata, self.folder / "runs", context=dict(CONTEXT, **context))
        cohort = pt.PpgCohort(config)
        cohort.fit_scaler(cohort.subjects)
        return config, cohort, nc.load_nights(cohort, ["S001", "S002"], 1.0, config)

    def test_runs_respect_gaps(self):
        from scripts import context_night_check as nc

        _, _, nights = self.nights()
        n = nights["S001"]                     # stages 0 0 1 2 2 2 3 3 | 4 4 2 2 0 0 (gap before row 8)
        self.assertEqual(n["contiguous"].tolist(), [False] + [True] * 7 + [False] + [True] * 5)
        self.assertEqual(nc.runs_of(n["stages"], n["contiguous"], {3, 4}), [(6, 8), (8, 10)])
        self.assertEqual(nc.runs_of(n["stages"], n["contiguous"], {2}), [(3, 6), (10, 12)])
        self.assertEqual(nc.runs_of(np.array([3, 3]), np.array([False, True]), {3}), [(0, 2)])

    def test_seam_jumps(self):
        from scripts import context_night_check as nc

        ibi = np.zeros((3, 750))
        ibi[0], ibi[1] = 1.0, 0.75                                # 60 bpm, then 80 bpm
        ibi[2, :50] = 0.75                                        # too few valid samples in its first 5 s
        jumps = nc.seam_jumps(ibi, np.array([False, True, True]), np.ones(3, bool))
        self.assertTrue(np.isnan(jumps[0]) and np.isnan(jumps[2]))
        self.assertAlmostEqual(jumps[1], 20.0)
        self.assertTrue(np.isnan(nc.seam_jumps(ibi, np.array([False, False, True]), np.ones(3, bool))[1]))  # gap
        self.assertTrue(np.isnan(nc.seam_jumps(ibi, np.array([False, True, True]), np.array([True, False, True]))[1]))

    def test_bridge_neighbours_follow_training_rules(self):
        import ppg_training as pt
        from scripts import context_night_check as nc

        config, _, nights = self.nights()
        n, columns = nights["S001"], pt.context_channels(config)
        spliced = n["real"] + 7.0                                  # stands for the windows generated so far
        _, avail = nc.bridge_neighbours(n, 6, 8, 0, columns, spliced)
        self.assertEqual(avail.tolist(), [False, False])           # epoch 5 is not usable
        neigh, avail = nc.bridge_neighbours(n, 6, 8, 1, columns, spliced)
        self.assertEqual(avail.tolist(), [True, False])            # the generated epoch 6; epoch 8 is after a gap
        np.testing.assert_array_equal(neigh[0, :, 0], spliced[6])
        _, avail = nc.bridge_neighbours(n, 8, 10, 0, columns, spliced)
        self.assertEqual(avail.tolist(), [False, False])           # epoch 7 is before the gap
        neigh, avail = nc.bridge_neighbours(n, 8, 10, 1, columns, spliced)
        self.assertEqual(avail.tolist(), [True, True])             # last window: the real epoch 10 after the run
        np.testing.assert_array_equal(neigh[1], n["conditions"][10][:, columns])

    def test_rollout_feeds_back_what_it_generated(self):
        import ppg_training as pt
        from scripts import context_night_check as nc

        config, _, nights = self.nights()
        seen = []

        def fake(model, conditions, schedule, device, generator, context=None, context_until=0):
            seen.append(context)
            return np.full(conditions.shape[:2], float(len(seen)), np.float32)     # step k returns k + 1

        original = nc.sample_batch
        nc.sample_batch = fake
        try:
            out = nc.generate_rollout(None, nights, None, "cpu", None, pt.context_channels(config))
        finally:
            nc.sample_batch = original
        self.assertEqual(len(seen), 14)                            # one call per epoch, both participants at once
        self.assertFalse(seen[0][1].any())                         # the first window: no neighbour
        np.testing.assert_array_equal(seen[3][0][:, 0, :, 0], 3.0)  # epoch 3 sees what epoch 2 got
        self.assertEqual(seen[3][1].tolist(), [[True, False]] * 2)  # t+1 always masked
        self.assertFalse(seen[8][1].any())                         # after the gap: no neighbour
        np.testing.assert_array_equal(out["S002"][13], 14.0)
        switches = []
        def record(model, conditions, schedule, device, generator, context=None, context_until=0):
            switches.append(context_until)
            return np.zeros(conditions.shape[:2], np.float32)

        nc.sample_batch = record
        try:
            nc.generate_rollout(None, nights, None, "cpu", None, pt.context_channels(config), context_until=60)
        finally:
            nc.sample_batch = original
        self.assertEqual(set(switches), {60})                    # the switch reaches every sampling call

    def test_end_to_end(self):
        from scripts import check_context, context_night_check, train_ppg

        base, warm = self.folder / "base.json", self.folder / "warm.json"
        base.write_text(json.dumps(self.tiny_config(self.data, self.metadata, self.folder / "runs")))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            train_ppg.main(["--config", str(base), "--output-dir", str(self.folder / "base_run"), "--device", "cpu",
                            "--allow-cpu"])
            warm.write_text(json.dumps(self.tiny_config(
                self.data, self.metadata, self.folder / "runs",
                context=dict(CONTEXT, init_checkpoint=str(self.folder / "base_run" / "best.pt")))))
            train_ppg.main(["--config", str(warm), "--output-dir", str(self.folder / "ctx_run"), "--device", "cpu",
                            "--allow-cpu"])
            out = context_night_check.main([str(self.folder / "ctx_run"), "--device", "cpu", "--hours", "0.1",
                                            "--output-dir", str(self.folder / "night")])
        self.assertEqual(out["windows"], 2 * 12)                   # 0.1 h = 12 epochs, the 2 validation participants
        v = out["versions"]
        self.assertEqual(set(v), {"real", "independent", "rollout", "bridge_independent", "bridge_context"})
        self.assertEqual(v["real"]["seam_jump_median_bpm"], v["real"]["real_seam_jump_median_bpm"])
        self.assertEqual(v["bridge_context"]["runs"], 4)            # (6, 8) and (8, 10) for both participants
        self.assertIn("into_run", v["bridge_independent"]["seam_types"])
        saved = np.load(self.folder / "night" / "night_windows.npz")
        sid = out["subjects"][0]
        real, bridged = saved[f"real_{sid}"], saved[f"bridge_context_{sid}"]
        np.testing.assert_array_equal(real[:6], bridged[:6])        # outside the runs the night stays real
        self.assertFalse(np.allclose(real[6:10], bridged[6:10]))
        np.testing.assert_array_equal(saved[f"bridge_independent_{sid}"][6:10], saved[f"independent_{sid}"][6:10])
        self.assertTrue((self.folder / "night" / "subjects.csv").is_file())


@unittest.skipUnless(HAVE_TORCH, "torch is needed")
class SelfAttentionTests(unittest.TestCase):
    """context.attention = "self": [t-1 tokens, t, t+1 tokens] through one self-attention, t's outputs kept."""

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

    def config(self, **context):
        return self.tiny_config(self.data, self.metadata, self.folder / "runs",
                                context=dict(CONTEXT, **dict(dict(attention="self"), **context)))

    def models(self):
        import torch
        import ppg_training as pt

        torch.manual_seed(0)
        base = pt.build_model(self.tiny_config(self.data, self.metadata, self.folder / "runs"), 11).eval()
        with torch.no_grad():
            for parameter in base.final_conv[2].parameters():
                parameter.normal_()
        model = pt.build_model(self.config(), 11).eval()
        model.load_state_dict(base.state_dict(), strict=False)
        return base, model

    def test_config(self):
        import ppg_training as pt

        self.assertEqual(pt.load_config(None, {})["context"]["attention"], "cross")
        self.assertEqual(pt.build_model(self.config(), 11).attention, "self")
        with self.assertRaisesRegex(ValueError, "attention"):
            self.config(attention="both")

    def test_starts_as_base_and_attends_within_t_without_neighbours(self):
        import torch
        import ppg_training as pt

        base, model = self.models()
        x, steps = torch.randn(3, 1500, 11), torch.tensor([[0], [2], [3]])
        neighbours = torch.randn(3, 2, 1500, len(pt.context_channels(self.config())))
        both, none = torch.ones(3, 2, dtype=torch.bool), torch.zeros(3, 2, dtype=torch.bool)
        with torch.no_grad():
            expected = base(x, steps)
            torch.testing.assert_close(model(x, steps, model.encode_context(neighbours, both)), expected,
                                       atol=1e-6, rtol=1e-6)                                  # W_out = 0
            for attention in model.cross_attention:
                attention.out.weight.normal_(0, 0.5)
            alone = model(x, steps, model.encode_context(neighbours, none))
            self.assertTrue(torch.isfinite(alone).all())
            self.assertGreater(float((alone - expected).abs().max()), 1e-4)        # attends within t
            only_prev = torch.tensor([[True, False]] * 3)
            changed = neighbours.clone()
            changed[:, 1] += 5.0
            torch.testing.assert_close(model(x, steps, model.encode_context(changed, only_prev)),
                                       model(x, steps, model.encode_context(neighbours, only_prev)),
                                       atol=1e-6, rtol=1e-6)                         # a masked t+1 is ignored

    def test_equals_full_self_attention_keeping_t(self):
        """Explicit self-attention over [t-1 tokens, t, t+1 tokens], then t's outputs, gives the same block."""
        import torch
        import torch.nn.functional as F
        import ppg_training as pt
        from context_model import rotate

        _, model = self.models()
        attention = model.cross_attention[0]
        with torch.no_grad():
            attention.out.weight.normal_(0, 0.5)
            attention.out.bias.normal_(0, 0.1)
            h = torch.randn(2, 16, 1500)
            neighbours = torch.randn(2, 2, 1500, len(pt.context_channels(self.config())))
            available = torch.tensor([[True, True], [False, True]])
            context = model.encode_context(neighbours, available)
            got = attention(h, context, (model.query_cos, model.query_sin), (model.key_cos, model.key_sin))

            B, n = 2, context["tokens"].shape[1] // 2
            x = attention.norm(h.transpose(1, 2))
            seq = torch.cat((context["tokens"][:, :n], x, context["tokens"][:, n:]), dim=1)        # t-1, t, t+1
            cos = torch.cat((model.key_cos[:n], model.query_cos, model.key_cos[n:]))
            sin = torch.cat((model.key_sin[:n], model.query_sin, model.key_sin[n:]))
            split = lambda z: z.view(B, seq.shape[1], attention.heads, -1).transpose(1, 2)
            q, k, v = split(attention.q(seq)), split(attention.k(seq)), split(attention.v(seq))
            q, k = rotate(q, cos, sin), rotate(k, cos, sin)
            mask = torch.cat((context["neighbour_mask"][:, :n], torch.ones(B, 1500, dtype=torch.bool),
                              context["neighbour_mask"][:, n:]), dim=1)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
            out = attention.out(out.transpose(1, 2).reshape(B, seq.shape[1], -1))[:, n:n + 1500]   # keep t
            torch.testing.assert_close(got, h + out.transpose(1, 2), atol=1e-5, rtol=1e-5)

    def test_switching_the_neighbours_off_for_the_low_noise_steps(self):
        import torch
        import ppg_training as pt

        _, model = self.models()
        with torch.no_grad():
            for attention in model.cross_attention:
                attention.out.weight.normal_(0, 0.5)
        config = self.config()
        schedule = pt.build_diffusion(config, torch.device("cpu"))
        x = torch.randn(2, 1500, 11)
        neighbours = torch.randn(2, 2, 1500, len(pt.context_channels(config)))
        both, none = torch.ones(2, 2, dtype=torch.bool), torch.zeros(2, 2, dtype=torch.bool)
        run = lambda avail, until=None: pt.sample(model, x, schedule, generator=torch.Generator().manual_seed(3),
                                                  context=(neighbours, avail),
                                                  **({} if until is None else dict(context_until=until)))
        with_all, masked = run(both), run(none)
        torch.testing.assert_close(run(both, 0), with_all, atol=0, rtol=0)               # default: always given
        torch.testing.assert_close(run(both, schedule["T"]), masked, atol=1e-6, rtol=1e-6)   # never given
        halfway = run(both, schedule["T"] // 2)
        self.assertGreater(float((halfway - with_all).abs().max()), 1e-5)
        self.assertGreater(float((halfway - masked).abs().max()), 1e-5)

    def test_trains_checks_and_old_context_runs_resume(self):
        import torch
        from scripts import check_context, train_ppg

        base, cross, selfc = (self.folder / f"{n}.json" for n in ("base", "cross", "self"))
        base.write_text(json.dumps(self.tiny_config(self.data, self.metadata, self.folder / "runs")))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            train_ppg.main(["--config", str(base), "--output-dir", str(self.folder / "base_run"), "--device", "cpu",
                            "--allow-cpu"])
            init = str(self.folder / "base_run" / "best.pt")
            selfc.write_text(json.dumps(self.config(init_checkpoint=init)))
            train_ppg.main(["--config", str(selfc), "--output-dir", str(self.folder / "self_run"), "--device", "cpu",
                            "--allow-cpu"])
            checked = check_context.main([str(self.folder / "self_run"), "--device", "cpu", "--sample",
                                          "--switch-steps", "2", "--output-dir", str(self.folder / "self_check")])
            with self.assertRaises(SystemExit):
                check_context.main([str(self.folder / "self_run"), "--device", "cpu", "--sample",
                                    "--switch-steps", "4", "--output-dir", str(self.folder / "bad_check")])
            from scripts import context_night_check
            night = context_night_check.main([str(self.folder / "self_run"), "--device", "cpu", "--hours", "0.1",
                                              "--switch-step", "2", "--output-dir", str(self.folder / "self_night")])
            cross.write_text(json.dumps(self.tiny_config(self.data, self.metadata, self.folder / "runs",
                                                         context=dict(CONTEXT, init_checkpoint=init))))
            train_ppg.main(["--config", str(cross), "--output-dir", str(self.folder / "cross_run"), "--device", "cpu",
                            "--allow-cpu"])
        self.assertEqual(set(checked["sampling"]), {"real", "previous_only", "both_masked", "baseline",
                                                    "real_s2", "previous_only_s2"})
        self.assertEqual(checked["switch_steps"], [2])
        self.assertIn("beat_to_beat_ms", checked["sampling"]["real_s2"]["by_stage"]["all"])
        self.assertIn("beat_to_beat_ms", checked["sampling_real_by_stage"]["all"])
        self.assertEqual(night["switch_step"], 2)
        self.assertIn("replaced_beat_to_beat_ms", night["versions"]["bridge_context"])
        best = torch.load(self.folder / "self_run" / "best.pt", map_location="cpu", weights_only=False)
        self.assertEqual(best["config"]["context"]["attention"], "self")

        # a context run saved before context.attention existed (v1, v2a, v2b) resumes as cross-attention
        run = self.folder / "cross_run"
        saved = json.loads((run / "config.json").read_text())
        saved["context"].pop("attention")
        (run / "config.json").write_text(json.dumps(saved))
        state = torch.load(run / "state.pt", map_location="cpu", weights_only=False)
        state["config"]["context"].pop("attention")
        torch.save(state, run / "state.pt")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            longer = train_ppg.main(["--resume", str(run), "--epochs", "2", "--device", "cpu", "--allow-cpu"])
        self.assertEqual(longer["status"], "completed")
