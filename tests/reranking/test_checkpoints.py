"""Regression for MF13's strict resume identity."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from src.reranking.checkpoints import (CheckpointRun, EpochState, _contract, _legacy_window_fingerprints, _load,
                                       _pre_win04_fingerprints, restore_training, save_epoch)
from src.reranking.config import Model, ResolvedVariant, Run
from src.reranking.model import WindowReranker


class CheckpointIdentityTests(unittest.TestCase):
    def test_console_cadence_preserves_existing_checkpoint_contract(self):
        legacy = {"log": {"mode": "disabled", "every_steps": 25}}
        updated = {"log": {**legacy["log"], "console_every_steps": 500}}
        self.assertEqual(_contract(legacy), _contract(updated))
        self.assertNotEqual(_contract(legacy), _contract({"log": {**updated["log"], "every_steps": 1}}))

    def test_legacy_ra_window_code_is_readable_with_exact_data_identity(self):
        with TemporaryDirectory(prefix="win01-legacy-") as temporary, torch.random.fork_rng(devices=[]):
            run = Run("RA", 42, "synthetic", Path(temporary), None)
            ra = ResolvedVariant("RA", "mean", "synthetic", (run,), Model(2, 0.), None, None, None)
            model = WindowReranker(2, 2, ra)
            settings = {"variant": "RA", "sweep": {"ks": [4], "seeds": [42]}, "model": {"hidden_dim": 2, "dropout": 0.}}
            fingerprints = {"input_dimensions": {"d_h": 2, "d_g": 2}, "data": "original",
                            "code": dict.fromkeys(("model.py", "dataset.py", "device_batches.py"), "current")}
            legacy = CheckpointRun(run, "mean", 4, settings, _legacy_window_fingerprints(fingerprints), ())
            state = EpochState(0, 1, "benchmark_protein_fmax", 0, .5, .4, 0, ({"epoch": 0},))
            path = save_epoch(legacy, state, model=model, optimizer=torch.optim.AdamW(model.parameters()), scheduler=None)
            active = replace(legacy, fingerprints=fingerprints, config={**settings, "sweep": {
                **settings["sweep"], "window_candidate_k": 4, "selection_seed": 42}})
            self.assertEqual(_load(path, active)[1], state)
            with self.assertRaisesRegex(ValueError, "identity differs in.*fingerprints"):
                _load(path, replace(active, fingerprints={**fingerprints, "data": "changed"}))

    def test_restore_rejects_a_checkpoint_with_the_wrong_run_identity(self):
        with TemporaryDirectory(prefix="mf13-synthetic-") as temporary, torch.random.fork_rng(devices=[]), \
                patch.object(torch.cuda, "is_available", return_value=False):
            root = Path(temporary)
            torch.manual_seed(42)
            run = Run("RA", 42, "synthetic", root / "original", None)
            ra = ResolvedVariant("RA", "mean", "synthetic", (run,), Model(2, 0.), None, None, None)
            model = WindowReranker(2, 2, ra)
            original = CheckpointRun(run, "mean", 4, {"model": {"hidden_dim": 2, "dropout": 0.}},
                                     {"input_dimensions": {"d_h": 2, "d_g": 2}, "data": "original"}, ())
            state = EpochState(0, 1, "benchmark_protein_fmax", 0, .5, .4, 0, ({"epoch": 0},))
            saved = save_epoch(original, state, model=model, optimizer=torch.optim.AdamW(model.parameters()), scheduler=None)
            for field in ("variant", "seed", "k", "fingerprints"):
                with self.subTest(field=field):
                    target = replace(run, directory=root / field, resume_checkpoint=saved)
                    if field == "variant":
                        target = replace(target, variant="RB")
                    if field == "seed":
                        target = replace(target, seed=43)
                    pooling = "attention" if target.variant == "RB" else "mean"
                    resolved = replace(ra, variant=target.variant, pooling=pooling, runs=(target,))
                    context = replace(original, run=target, pooling=pooling,
                                      k=2 if field == "k" else original.k,
                                      fingerprints={**original.fingerprints, "data": "changed"}
                                      if field == "fingerprints" else original.fingerprints)
                    receiver = WindowReranker(2, 2, resolved)
                    with self.assertRaisesRegex(ValueError, f"identity differs in .*'{field}'"):
                        restore_training(context, model=receiver, optimizer=torch.optim.AdamW(receiver.parameters()),
                                         scheduler=None)
                    self.assertFalse((target.directory / "last.pt").exists())

    def test_pre_win04_checkpoints_restore_optimizer_and_reject_attention_variant(self):
        with TemporaryDirectory(prefix="win04-resume-") as temporary, torch.random.fork_rng(devices=[]):
            for variant in ("RA", "RB", "RRan", "RA-K3"):
                with self.subTest(variant=variant):
                    run = Run(variant, 42, "fixture", Path(temporary) / variant, None)
                    pooling = "attention" if variant == "RB" else "mean"
                    resolved = ResolvedVariant(variant, pooling, "fixture", (run,), Model(2, 0.), None, None, None)
                    model = WindowReranker(2, 2, resolved)
                    optimizer = torch.optim.AdamW(model.parameters())
                    sum(p.square().sum() for p in model.parameters()).backward()
                    optimizer.step()
                    fingerprints = {"input_dimensions": {"d_h": 2, "d_g": 2}, "code": {"model.py": "current"}}
                    settings = {"model": {"hidden_dim": 2, "dropout": 0.}}
                    legacy = CheckpointRun(run, pooling, 4, settings, _pre_win04_fingerprints(fingerprints), ())
                    state = EpochState(0, 1, "benchmark_protein_fmax", 0, .5, .4, 0, ({"epoch": 0},))
                    path = save_epoch(legacy, state, model=model, optimizer=optimizer, scheduler=None)
                    current = replace(legacy, run=replace(run, resume_checkpoint=path), fingerprints=fingerprints)
                    restored = WindowReranker(2, 2, resolved)
                    active = torch.optim.AdamW(restored.parameters())
                    self.assertEqual(restore_training(current, model=restored, optimizer=active, scheduler=None), state)
                    for name, tensor in model.state_dict().items():
                        torch.testing.assert_close(restored.state_dict()[name], tensor, atol=0, rtol=0)
                    for recovered, saved in zip(active.state.values(), optimizer.state.values()):
                        for key in saved:
                            torch.testing.assert_close(recovered[key], saved[key], atol=0, rtol=0)
                    with self.assertRaisesRegex(ValueError, "identity differs in.*variant"):
                        _load(path, replace(current, run=replace(current.run, variant="RA-K3-attn")))
