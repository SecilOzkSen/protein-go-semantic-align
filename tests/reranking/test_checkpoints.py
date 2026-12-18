"""Regression for MF13's strict resume identity."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from src.reranking.checkpoints import CheckpointRun, EpochState, _contract, restore_training, save_epoch
from src.reranking.config import Model, ResolvedVariant, Run
from src.reranking.model import WindowReranker


class CheckpointIdentityTests(unittest.TestCase):
    def test_console_cadence_preserves_existing_checkpoint_contract(self):
        legacy = {"log": {"mode": "disabled", "every_steps": 25}}
        updated = {"log": {**legacy["log"], "console_every_steps": 500}}
        self.assertEqual(_contract(legacy), _contract(updated))
        self.assertNotEqual(_contract(legacy), _contract({"log": {**updated["log"], "every_steps": 1}}))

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
