"""Exercise the real MF CLI with explicitly synthetic, offline CPU inputs."""

from contextlib import redirect_stdout
from dataclasses import replace
from functools import wraps
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

from src.reranking import candidates, go_tokens, protocol, windows
from src.reranking.checkpoints import _PRE_WIN04_REPLAYS, _load, prepare_checkpoint_run, window_reference_path
from src.reranking.compare import compare_runs
from src.reranking.config import load_config, resolve_variant
from src.reranking.dataset import CandidateDataset
from src.reranking.evaluate import (check_attention_reference, check_window_reference, evaluate_variant, open_cached_token_bank,
                                    prepare_validation_dataset)
from src.reranking.main import main
from src.reranking.model import WindowReranker
from src.reranking.tracking import RunLogger


REPO = Path(__file__).resolve().parents[2]
SEED = 42
GO_IDS = tuple(range(1, 11))
TRAIN = ("synthetic-train-1", "synthetic-train-2", "synthetic-train-3", "synthetic-train-4")
VALIDATION = ("synthetic-validation-1", "synthetic-validation-2")
RUN_ID = "mf21-synthetic"


def _write_sources(root):
    """Create the metadata that the existing protocol authenticates."""
    paths = {name: root / name for name in ("train_ids", "val_ids", "canonical_text", "candidate_ids",
                                            "temporal_ids", "annotations", "frozen_bank", "general_bank", "checkpoint")}
    paths["train_ids"].write_text("\n".join(TRAIN) + "\n", encoding="utf-8")
    paths["val_ids"].write_text("\n".join(VALIDATION) + "\n", encoding="utf-8")
    paths["canonical_text"].write_text('{"fixture":"synthetic MF21 GO text"}\n', encoding="utf-8")
    refs = dict(zip(TRAIN, ([2, 10], [4], [10], [2, 4]))) | dict.fromkeys(VALIDATION, [2, 4])
    candidates._write_json(paths["annotations"], refs)
    candidates._write_json(paths["candidate_ids"], (*GO_IDS, 11))
    candidates._write_json(paths["temporal_ids"], [11])
    bank = {"format": "mzsgo_frozen_segment_parent_v1", "go_ids": [*GO_IDS, 11], "fixture": "synthetic MF21"}
    torch.save(bank, paths["frozen_bank"])
    torch.save({**bank, "metadata": {"base_bank_sha256": protocol._digest(paths["frozen_bank"])}}, paths["general_bank"])
    paths["checkpoint"].write_bytes(b"synthetic frozen checkpoint identity; no extractor weights")
    hashes = {name: protocol._digest(path) for name, path in paths.items()}
    source = REPO / "src/ablations/b3_frequency_infonce"
    saved = {
        "ablation_id": "B3-FA", "branch": "MF", "root": str(root), "encoder_name": "fixture/mf21-encoder",
        "go_text_path": str(paths["canonical_text"]), "branch_go_ids_path": str(paths["candidate_ids"]),
        "temporal_go_ids_path": str(paths["temporal_ids"]), "go_segment_max_len": 3, "go_text_store_max_len": 3,
        "window_length": 4, "window_stride": 2, "mil_tau": .1, "go_chunk_size": 2, "max_len": 16, "overlap": 4,
        "fp16": False, "seed": SEED, "batch_size": 2, "eval_batch_size": 2,
    }
    run = {
        "fixture": "synthetic MF21", "config": saved, "architecture": {"d_h": 4, "d_g": 4, "window_length": 4},
        "data": {"branch": "MF", "input_sha256": hashes, "n_train_proteins": len(TRAIN),
                 "n_val_proteins": len(VALIDATION), "n_active_go": len(GO_IDS),
                 "active_go_ids_sha256": protocol._order_digest(GO_IDS),
                 "validation_label_policy": "legacy_exclude_train_unobserved_positives",
                 "n_val_source_positive_pairs": 4, "n_val_evaluated_positive_pairs": 4, "n_train_positive_pairs": 6},
        "source_sha256": {name: protocol._digest(source / name) for name in
                          ("aligner.py", "config.py", "inference.py", "checkpoints.py", "data.py")},
    }
    candidates._write_json(root / "run_manifest.json", run)

    # Development checks General identities and disjointness. Intentionally supply no General labels or RAW matrix.
    raw = root / "general_sidecars"
    raw.mkdir()
    candidates._write_json(raw / "protein_ids.json", ["synthetic-general-1"])
    candidates._write_json(raw / "go_ids.json", GO_IDS)
    candidates._write_json(raw / "metrics.json", {
        "branch": "MF", "mode": "general", "model": "B3-FA", "n_proteins": 1, "n_candidates": len(GO_IDS),
        "checkpoint_sha256": hashes["checkpoint"], "bank_sha256": hashes["general_bank"],
    })
    candidates._write_json(raw / "evaluation_manifest.json", {
        "format": "mzsgo_fa_general_eval_v1", "branch": "MF", "n_proteins": 1, "n_candidates": len(GO_IDS),
        "checkpoint_sha256": hashes["checkpoint"], "files": {path.name: protocol._digest(path) for path in raw.iterdir()},
    })
    return paths, hashes, run


def _write_residues(root):
    root.mkdir()
    residues = np.random.default_rng(SEED).normal(size=(5 * len(TRAIN + VALIDATION), 4)).astype(np.float32)
    indices = root / "res_esm2_00000.index.tsv"
    meta = root / "res_esm2_00000.meta.json"
    data = root / "res_esm2_00000.data.npy"
    indices.write_text("".join(f"{pid}\t{row * 5}\t{(row + 1) * 5}\n" for row, pid in enumerate(TRAIN + VALIDATION)),
                       encoding="utf-8")
    candidates._write_json(meta, {"used_rows": len(residues)})
    np.save(data, residues, allow_pickle=False)
    return protocol._digest(data), _inventory_digest((indices, meta, data))


def _inventory_digest(paths):
    inventory = [(path.name, protocol._digest(path)) for path in paths]
    return hashlib.sha256(json.dumps(inventory, separators=(",", ":")).encode()).hexdigest()


def _write_yaml(root, paths, hashes, residue_digest):
    config = yaml.safe_load((REPO / "configs/reranking/mf_rerank.yaml").read_text())
    config["paths"] = {"repo_root": str(REPO), "data_root": str(root), "residue_store": str(root / "residues"),
                       "general_raw_dir": str(root / "general_sidecars"), "candidate_cache_dir": str(root / "candidates")}
    config["split"] = {"train_ids": str(paths["train_ids"]), "train_ids_sha256": hashes["train_ids"],
                       "validation_ids": str(paths["val_ids"]), "validation_ids_sha256": hashes["val_ids"],
                       "train_validation_labels": str(paths["annotations"])}
    manifest = root / "run_manifest.json"
    config["checkpoint"] = {"path": str(paths["checkpoint"]), "sha256": hashes["checkpoint"],
                            "run_manifest": str(manifest), "run_manifest_sha256": protocol._digest(manifest)}
    config["retrieval"].update(
        train_bank=str(paths["frozen_bank"]), train_bank_sha256=hashes["frozen_bank"],
        general_bank=str(paths["general_bank"]), general_bank_sha256=hashes["general_bank"],
        active_go_count=len(GO_IDS), general_go_count=len(GO_IDS), active_go_ids_sha256=protocol._order_digest(GO_IDS),
        general_go_ids_sha256=protocol._order_digest(GO_IDS), residue_store_sha256=residue_digest,
        general_raw_manifest_sha256=protocol._digest(root / "general_sidecars/evaluation_manifest.json"),
    )
    # Rank 2 and rank 4 are positive on validation. Recall is 1/2 at K=2 and 1 at K=4.
    # At K=4, oracle F is 1 and RAW Fmax is 2/3. Use the original decision rules.
    config["sweep"] = {"ks": [2, 4], "seeds": [SEED], "window_candidate_k": 4, "selection_seed": SEED}
    config["tokens"].update(cache_dir="${MF21_TOKEN_ROOT}", go_text=str(paths["canonical_text"]),
                            go_text_sha256=hashes["canonical_text"], encoder_id="fixture/mf21-encoder",
                            encoder_revision="a" * 40, tokenizer_revision="a" * 40, segment_max_length=3)
    config["model"] = {"hidden_dim": 4, "dropout": 0.0}
    config["optimizer"].update(epochs=1, patience=1, batch_size=2)
    config["runtime"].update(device="cpu", scorer_batch_size=2, scorer_autocast="disabled",
                             scorer_torch_version=str(torch.__version__), candidate_chunk_size=3, training_autocast="disabled",
                             reuse_validation_dataset=True)
    config["bootstrap"].update(repeats=8)
    config["log"] = {"mode": "disabled", "every_steps": 1}
    config["output"] = {"directory": "${MF21_OUTPUT_ROOT}", "run_id": RUN_ID}
    yaml_path = root / "mf21.yaml"
    yaml_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return yaml_path


def _write_candidate_cache(cfg, saved, split):
    view = protocol.build_protocol(cfg, split)
    plan, batching = candidates._batch_plan(view, saved)
    directory = candidates._cache_path(cfg, split)
    directory.mkdir(parents=True)
    k = max(cfg.sweep.ks)
    identity = candidates._identity(cfg, view, saved, batching, len(plan), k, None)
    _, stamps = candidates._store_inventory(cfg)
    manifest = directory / "manifest.json"
    marker = directory / "preflight.json"
    candidates._write_json(manifest, {"identity": identity, "residue_store_stamp": stamps, "split": split,
                                     "candidate_cache_id": candidates._cache_id(cfg), "k": k, "n_shards": len(plan)})
    candidates._write_json(marker, {"passed": True, "fixture": "synthetic marker; real RAW replay not executed"})
    parts = {}
    for index, pids in enumerate(plan):
        path = directory / f"part-{index:06d}"
        raw = np.tile(np.linspace(.9, -.9, len(GO_IDS), dtype=np.float32), (len(pids), 1))
        shape = (len(pids), k)
        arrays = {"go_ids": np.tile(GO_IDS[:k], (len(pids), 1)), "raw_scores": raw[:, :k],
                  "ranks": np.tile(np.arange(1, k + 1), (len(pids), 1)), "starts": np.zeros(shape, dtype=np.int64),
                  "ends": np.full(shape, 4), "padded_ends": np.full(shape, 4), "valid_lengths": np.full(shape, 4),
                  "weights": np.full(shape, .5)}
        candidates._publish_part(path, view, pids, raw, arrays, padded_length=5)
        parts[path.name] = protocol._digest(path / "shard.json")
    candidates._write_json(directory / "complete.json", {"manifest_sha256": protocol._digest(manifest),
                          "preflight_sha256": protocol._digest(marker), "parts": parts})
    return directory


def _write_token_bank(cfg, run, hub):
    snapshot = hub / "models--fixture--mf21-encoder" / "snapshots" / cfg.tokens.encoder_revision
    snapshot.mkdir(parents=True)
    # Identity-only stand-ins. Encoding with an accidental cache miss must fail.
    for filename in ("config.json", "pytorch_model.bin", "vocab.txt"):
        (snapshot / filename).write_text(f"Synthetic MF21 identity for {filename}\n", encoding="utf-8")
    validation = protocol.build_protocol(cfg, "validation")
    identity = go_tokens._source_identity(cfg, validation, run, GO_IDS, snapshot, snapshot)
    key = hashlib.sha256(candidates._json_bytes(identity)).hexdigest()
    directory = cfg.tokens.cache_dir / key
    directory.mkdir(parents=True)
    shape = (len(GO_IDS), 2, 3)
    embeddings = directory / "embeddings.npy"
    tokens = directory / "tokens.npz"
    values = np.random.default_rng(SEED + 1).normal(size=(*shape, 4)).astype(np.float32)
    np.save(embeddings, values, allow_pickle=False)
    np.savez(tokens, input_ids=np.ones(shape, dtype=np.int64), attention_mask=np.ones(shape, dtype=bool),
             special_tokens_mask=np.zeros(shape, dtype=bool), segment_present=np.ones(shape[:2], dtype=bool))
    manifest = {"fixture": "synthetic MF21", "identity": identity, "go_ids": GO_IDS,
                "go_id_to_row": {str(go): row for row, go in enumerate(GO_IDS)},
                "audit": {"shape": list(values.shape), "snapshot_contextual_state_exact": True,
                          "checkpoint_encoder_state_exact": True},
                "files": {file.name: protocol._digest(file) for file in (embeddings, tokens)}}
    candidates._write_json(directory / "manifest.json", manifest)
    return directory


class PipelineTests(unittest.TestCase):
    def test_training_console_uses_a_separate_500_step_interval(self):
        with TemporaryDirectory(prefix="mf-logging-") as temporary:
            root = Path(temporary)
            paths, hashes, _ = _write_sources(root)
            yaml_path = _write_yaml(root, paths, hashes, "a" * 64)
            with patch.dict(os.environ, MF21_TOKEN_ROOT=str(root / "tokens"), MF21_OUTPUT_ROOT=str(root / "runs")):
                cfg = load_config(yaml_path, variant="RA")
            cfg = replace(cfg, log=replace(cfg.log, every_steps=25))
            stdout = StringIO()
            with RunLogger(cfg, SEED, k=4) as logger, redirect_stdout(stdout):
                for step in (25, 499, 500, 501, 1000):
                    logger.log_train(step=step, bce=.125, lr=.001, elapsed_seconds=.4, n_proteins=2)

            lines = stdout.getvalue().splitlines()
            self.assertEqual(len(lines), 2)
            for step, line in zip((500, 1000), lines):
                self.assertTrue(line.startswith(f"[MF TRAIN] RA/{SEED} step={step} K=4 "))
                self.assertEqual(json.loads(line[line.index("{"):])["bce"], .125)
            events = (logger.directory / "metrics.jsonl").read_text().splitlines()
            self.assertEqual([json.loads(line)["trainer_step"] for line in events], [25, 500, 1000])

    def _cli(self, config, variant, env, *, stage="validation", seed=None):
        command = [sys.executable, "-B", "-u", "-m", "src.reranking.main", "--config", str(config),
                   "--stage", stage, "--variant", variant]
        if seed is not None:
            command.extend(("--seed", str(seed)))
        timeout = int(env.get("MF21_CLI_TIMEOUT_SECONDS", "300"))
        self.assertGreater(timeout, 0, "MF21_CLI_TIMEOUT_SECONDS must be positive")
        start = monotonic()
        print(f"[MF21] Starting synthetic CPU {stage} for {variant} (timeout {timeout}s)", flush=True)
        try:
            # Allow posix_spawn on macOS after the parent imports torch.
            run = subprocess.run(command, env=env, capture_output=True, text=True, timeout=timeout,
                                 close_fds=sys.platform != "darwin")
        except subprocess.TimeoutExpired as error:
            stdout, stderr = (stream.decode("utf-8", errors="replace") if isinstance(stream, bytes) else stream
                              for stream in (error.stdout, error.stderr))
            self.fail(f"MF21 {variant} exceeded {timeout}s: {command!r}\n"
                      f"--- stdout ---\n{stdout or '(empty)'}\n--- stderr ---\n{stderr or '(empty)'}")
        self.assertEqual(run.returncode, 0, f"{command!r}\n{run.stdout}\n{run.stderr}")
        print(f"[MF21] {variant} completed in {monotonic() - start:.1f}s", flush=True)
        return run.stdout

    def test_r0_shared_validation_and_isolated_rb(self):
        with TemporaryDirectory(prefix="mf21-synthetic-") as temporary:
            root = Path(temporary).resolve()
            paths, hashes, run = _write_sources(root)
            residue_sha, inventory_sha = _write_residues(root / "residues")
            yaml_path = _write_yaml(root, paths, hashes, inventory_sha)
            output = root / "shared_runs"
            token_root = root / "go_tokens"
            hub = root / "hf" / "hub"
            env = {**os.environ, "MF21_TOKEN_ROOT": str(token_root), "MF21_OUTPUT_ROOT": str(output),
                   "PYTHONPATH": os.pathsep.join([str(REPO), str(REPO / "src"), os.environ.get("PYTHONPATH", "")]),
                   "HF_HOME": str(hub.parent), "HF_HUB_CACHE": str(hub), "HF_HUB_OFFLINE": "1",
                   "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
            with patch.dict(os.environ, env):
                cfg = load_config(yaml_path)
                shards = [_write_candidate_cache(cfg, run["config"], split) for split in ("train", "validation")]

            # R0 uses the same YAML with its token-path variable deliberately unset and no token cache on disk.
            r0_env = {key: value for key, value in env.items() if key != "MF21_TOKEN_ROOT"}
            r0_log = self._cli(yaml_path, "R0", r0_env)
            experiment = output / RUN_ID
            r0 = experiment / "R0" / f"seed_{SEED}"
            self.assertIn("[MF18 EVALUATE] R0/42 validation", r0_log)
            self.assertNotIn("[MF18 TRAIN]", r0_log)
            self.assertFalse(token_root.exists())
            self.assertFalse((experiment / "prepared_inputs.json").exists())
            self.assertFalse((r0 / "last.pt").exists() or (r0 / "tracking").exists())
            budget_path = experiment / "budget_lock.json"
            budget = protocol._read_json(budget_path)
            self.assertEqual(budget["k"], 4)
            self.assertEqual([row["passed"] for row in budget["r0_at_k"]], [False, True])
            r0_summary = r0 / "evaluation/validation/R0-full/summary.json"

            token_bank = _write_token_bank(cfg, run, hub)
            stable = [budget_path, r0_summary, *(path / "complete.json" for path in shards),
                      *(path / "manifest.json" for path in shards), token_bank / "manifest.json", token_bank / "embeddings.npy"]
            before = {path: (protocol._digest(path), path.stat().st_mtime_ns) for path in stable}
            all_log = self._cli(yaml_path, "all", env)
            self.assertIn("[MF18 SKIP] R0/42 validation evaluation complete", all_log)
            self.assertLess(all_log.index("[MF18 TRAIN] RA/42"), all_log.index("[MF18 TRAIN] RB/42"))
            self.assertEqual(all_log.count("[MF18 TOKENS]"), 1)
            self.assertEqual(before, {path: (protocol._digest(path), path.stat().st_mtime_ns) for path in stable})
            self.assertEqual(list(token_root.glob("*/manifest.json")), [token_bank / "manifest.json"])
            comparison = protocol._read_json(experiment / "comparison.validation.json")
            self.assertEqual(comparison["status"], "complete")
            self.assertEqual(comparison["provenance"]["token_cache_id"], token_bank.name)

            ra, rb = (experiment / variant / f"seed_{SEED}" for variant in ("RA", "RB"))
            learned = []
            for name, directory in (("RA", ra), ("RB", rb)):
                source = directory / "last.pt"
                state = torch.load(source, map_location="cpu", weights_only=True)
                learned.append(state)
                identity = state["identity"]
                self.assertEqual((identity["variant"], identity["seed"], identity["run_id"], identity["k"]),
                                 (name, SEED, RUN_ID, 4))
                self.assertEqual((state["progress"]["completed_epoch"], state["progress"]["global_step"]), (0, 2))
                self.assertEqual(state["config"]["model"], {"hidden_dim": 4, "dropout": 0.0})
                self.assertEqual(state["config"]["output"]["directory"], str(output))
                optimizer_rows = state["optimizer"]["state"]["state"]
                self.assertTrue(optimizer_rows)
                self.assertTrue(all(int(row["step"].item()) == 2 for row in optimizer_rows.values()))
                fingerprints = identity["fingerprints"]
                self.assertEqual(fingerprints["budget_sha256"], protocol._digest(budget_path))
                self.assertEqual(fingerprints["token_bank_manifest_sha256"], protocol._digest(token_bank / "manifest.json"))
                self.assertEqual(fingerprints["data_sources"]["train_validation_annotations"], hashes["annotations"])
                summary = protocol._read_json(directory / "evaluation" / "validation" / name / "summary.json")
                self.assertEqual((summary["identity"]["variant"], summary["identity"]["seed"]), (name, SEED))
                self.assertEqual(summary["identity"]["reranker_checkpoint_sha256"], protocol._digest(directory / "best.pt"))
                self.assertEqual(summary["identity"]["candidate_cache_id"], budget["candidate_cache_id"])
                self.assertEqual(summary["identity"]["protein_order_sha256"], protocol._order_digest(VALIDATION))
                begin = f"[MF VALIDATION START] {name}/{SEED} step=2 K=4 epoch=1"
                result = f"[MF VALIDATION RESULT] {name}/{SEED} step=2 K=4 epoch=1 "
                self.assertLess(all_log.index(begin), all_log.index(result))
                payload = json.loads(next(line.removeprefix(result) for line in all_log.splitlines()
                                          if line.startswith(result)))
                for key, value in summary["metrics"].items():
                    if key.startswith("benchmark_") or key == "candidate_coverage_recall":
                        self.assertEqual(payload[key], value, key)
                self.assertEqual(payload["benchmark_oracle_f_at_k"], summary["metrics"]["retrieval"]["4"]["benchmark_oracle_f_at_k"])
                self.assertEqual(payload["train_bce"], state["progress"]["history"][0]["train_bce"])
                self.assertEqual(payload["selection_epoch"], 1)
            left, right = learned
            self.assertEqual(left["identity"]["fingerprints"], right["identity"]["fingerprints"])
            self.assertTrue(any(not torch.equal(left["model"][key], right["model"][key]) for key in left["model"]))
            left_moments, right_moments = (state["optimizer"]["state"]["state"] for state in learned)
            self.assertEqual(left_moments.keys(), right_moments.keys())
            self.assertTrue(any(not torch.equal(row["exp_avg"], right_moments[key]["exp_avg"])
                                for key, row in left_moments.items()))

            isolated_output = root / "isolated_runs"
            isolated_log = self._cli(yaml_path, "RB", {**env, "MF21_OUTPUT_ROOT": str(isolated_output)})
            self.assertIn("[MF18 TRAIN] RB/42 on cpu", isolated_log)
            self.assertNotIn("[MF18 TRAIN] RA/42", isolated_log)
            self.assertEqual(protocol._digest(isolated_output / RUN_ID / "budget_lock.json"), protocol._digest(budget_path))
            self.assertEqual(before, {path: (protocol._digest(path), path.stat().st_mtime_ns) for path in stable})
            isolated = isolated_output / RUN_ID / "RB" / f"seed_{SEED}"
            pairing = [protocol._read_json(path / "training_identity.json") for path in (ra, rb, isolated)]
            for record in pairing[1:]:
                self.assertEqual(record["initial"], pairing[0]["initial"])
                self.assertEqual(record["candidate_order_sha256_by_epoch"], pairing[0]["candidate_order_sha256_by_epoch"])
            prediction = Path("evaluation/validation/RB/predictions.npz")
            with np.load(rb / prediction) as shared, np.load(isolated / prediction) as single:
                for key in ("protein_ids", "go_ids", "labels", "candidate_go_ids"):
                    np.testing.assert_array_equal(shared[key], single[key])
                # Float32 CPU logits, identical batch and chunk lengths in each process.
                np.testing.assert_allclose(shared["scores"], single["scores"], atol=1e-7, rtol=0)
                max_difference = float(np.max(np.abs(shared["scores"] - single["scores"])))
            self.assertEqual(protocol._digest(root / "residues/res_esm2_00000.data.npy"), residue_sha)
            self.assertEqual(protocol._digest(paths["checkpoint"]), hashes["checkpoint"])
            self.assertFalse((experiment / "experiment_lock.json").exists())
            self.assertFalse(list(experiment.glob("*/seed_*/evaluation/general")))
            self._check_window_extensions(cfg, env, yaml_path, token_bank, experiment, before)
            print(f"[MF21 PASS] synthetic CPU fixture={root} seed={SEED} K=4; "
                  f"RA/RB each ran 2 steps; isolated RB max logit difference={max_difference:.8g}", flush=True)

    def _check_window_extensions(self, cfg, env, yaml_path, token_bank, experiment, before):
        # This fixture has two valid grid starts, 0 and 1, and intentionally lacks real B3-FA weights.
        simulated = SimpleNamespace(parity={"passed": True, "fixture": "synthetic RAW stub"},
                                    bank=SimpleNamespace(go_ids=GO_IDS))

        @wraps(windows.replay_ranked_windows)
        def ranked(_retriever, _batch, ids, _raw, count):
            self.assertEqual(count, 3)
            return np.broadcast_to(np.array([0, 1, -1], dtype=np.int32), (*ids.shape, count)).copy()

        with patch.dict(os.environ, env), patch("src.reranking.retriever.load_frozen", return_value=simulated), \
                patch("src.reranking.windows.replay_ranked_windows", new=ranked):
            bank = open_cached_token_bank(cfg, token_bank)
            reference = check_window_reference(cfg, SEED, bank)
            self.assertEqual(reference["ra_replay"]["max_absolute_logit_difference"], 0.)
            # The existing train/compare paths must authenticate the archived replay without rewriting it.
            reference["replay_code"] = _PRE_WIN04_REPLAYS[-1]
            candidates._atomic_json(window_reference_path(cfg, SEED), reference)
            ra = CandidateDataset(cfg, "validation", bank)
            for variant in ("RRan", "RA-K3"):
                selected = replace(cfg, variant=variant)
                for split in ("train", "validation"):
                    directory = candidates.prepare_window_cache(selected, split, 4)
                    self.assertEqual(candidates.prepare_window_cache(selected, split, 4), directory)
                active = CandidateDataset(selected, "validation", bank)
                for original, new in zip(ra, active):
                    self.assertEqual(original.token_bank_path, new.token_bank_path)
                    torch.testing.assert_close(original.go_ids, new.go_ids, atol=0, rtol=0)
                    torch.testing.assert_close(original.raw_scores, new.raw_scores, atol=0, rtol=0)
                    torch.testing.assert_close(original.labels, new.labels, atol=0, rtol=0)
                directory, receipt = candidates.window_cache_record(selected, "validation", 4)
                stats = receipt["coverage"]
                self.assertEqual(stats["n_one_window" if variant == "RRan" else "n_two_windows"], 8)
                manifest = directory / "manifest.json"
                original_manifest = manifest.read_bytes()
                for key, value in (("policy", "wrong"), ("windows_per_candidate", 9), ("selection_seed", 17)):
                    candidates._atomic_json(manifest, {**json.loads(original_manifest), key: value})
                    with self.assertRaisesRegex(ValueError, "policy or manifest mismatch"):
                        candidates.window_cache_record(selected, "validation", 4)
                manifest.write_bytes(original_manifest)
                with self.assertRaisesRegex(ValueError, "compatible.*window cache"):
                    candidates.window_cache_record(replace(selected, sweep=replace(selected.sweep, selection_seed=9)),
                                                   "validation", 4)
                if variant == "RA-K3":
                    self._check_ra_only_attention(cfg, env, yaml_path, bank, experiment)
                log = self._cli(yaml_path, variant, env)
                self.assertIn(f"[MF18 TRAIN] {variant}/{SEED} on cpu", log)
                run = experiment / variant / f"seed_{SEED}"
                checkpoint = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
                self.assertEqual(checkpoint["progress"]["global_step"], reference["global_step"])
                self.assertEqual(checkpoint["identity"]["fingerprints"]["windows"]["validation"]["cache_id"], directory.name)
                summary = protocol._read_json(run / "evaluation" / "validation" / variant / "summary.json")
                self.assertEqual(summary["identity"]["window_selection"]["coverage"], stats)
                self.assertEqual(summary["identity"]["token_cache_id"], token_bank.name)
                comparison = compare_runs(selected, window_variant=variant, seed=SEED)
                self.assertEqual(comparison["status"], "complete")
                self.assertEqual(comparison["contrasts"][0]["contrast"], f"{variant} - RA")
                context = prepare_checkpoint_run(selected, SEED, bank)
                for field, value in (("policy", "wrong"), ("windows_per_candidate", 9), ("selection_seed", 17)):
                    altered = {**context.fingerprints, "windows": {**context.fingerprints["windows"], field: value}}
                    with self.assertRaisesRegex(ValueError, "identity differs in.*fingerprints"):
                        _load(run / "last.pt", replace(context, fingerprints=altered))
                self._check_validation_reuse(selected, bank)
                print(f"[WIN01 FIXTURE PASS] {variant}/{SEED} K=4 steps={reference['global_step']} "
                      f"RA replay max_abs_diff={reference['ra_replay']['max_absolute_logit_difference']} "
                      f"coverage={stats}", flush=True)
            self._check_attention_extension(cfg, env, yaml_path, bank, experiment)
            self.assertEqual(before, {path: (protocol._digest(path), path.stat().st_mtime_ns) for path in before})

    def _check_ra_only_attention(self, cfg, env, yaml_path, bank, experiment):
        attention = replace(cfg, variant="RA-K3-attn")
        path = window_reference_path(attention, SEED)
        command = ["--config", str(yaml_path), "--variant", attention.variant, "--stage", "window-check", "--seed", str(SEED)]
        self.assertFalse((experiment / "RA-K3" / f"seed_{SEED}").exists())
        with redirect_stdout(StringIO()) as stdout:
            self.assertEqual(main([*command, "--skip-ra-k3-control"]), 0)
        self.assertIn("RA only; RA-K3 control skipped", stdout.getvalue())
        reference = protocol._read_json(path)
        self.assertTrue(reference["raw_replay"]["passed"] and reference["ra_replay"]["passed"])
        self.assertEqual(reference["ra_k3_control"], {"status": "skipped"})
        context = prepare_checkpoint_run(attention, SEED, bank)
        self.assertEqual(context.fingerprints["window_reference"]["sha256"], protocol._digest(path))
        report = compare_runs(attention, window_variant=attention.variant, seed=SEED)
        self.assertEqual([row["model"] for row in report["missing"]], [attention.variant])
        self.assertEqual(report["decision"]["primary_contrast"], "RA-K3-attn - RA")
        self.assertIn(f"[MF18 TRAIN] {attention.variant}/{SEED} on cpu", self._cli(yaml_path, attention.variant, env))
        self.assertFalse((experiment / "RA-K3" / f"seed_{SEED}").exists())
        self.assertEqual(_load(context.run.directory / "last.pt", context)[1].global_step, reference["global_step"])
        report = compare_runs(attention, window_variant=attention.variant, seed=SEED)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["decision"]["status"], "descriptive_only")
        self.assertEqual([row["contrast"] for row in report["contrasts"]], ["RA-K3-attn - RA"])
        # The same temporary fixture also exercises the matched-control path below.
        context.run.directory.parent.rename(experiment / "RA-K3-attn.ra-only-fixture")
        path.unlink()

    def _check_attention_extension(self, cfg, env, yaml_path, bank, experiment):
        attention = replace(cfg, variant="RA-K3-attn")
        control = replace(cfg, variant="RA-K3")
        watched = [window_reference_path(cfg, SEED)]
        for split in ("train", "validation"):
            old, receipt = candidates.window_cache_record(control, split, 4)
            self.assertEqual(candidates.prepare_window_cache(attention, split, 4), old)
            watched += [old / "manifest.json", old / "complete.json"]
            watched += [old / part / "windows.npz" for part in receipt["parts"]]
        for variant in ("RA", "RA-K3"):
            run = experiment / variant / f"seed_{SEED}"
            watched += [run / name for name in ("best.pt", "last.pt", "training_identity.json")]
            watched += list((run / "evaluation" / "validation" / variant).iterdir())
        old_files = {path: (protocol._digest(path), path.stat().st_mtime_ns) for path in watched}
        self.assertIn("[WIN01 COVERAGE] RA-K3-attn validation", self._cli(yaml_path, attention.variant, env, stage="prepare"))
        for original, linked in zip(CandidateDataset(control, "validation", bank),
                                    CandidateDataset(attention, "validation", bank)):
            for field in ("go_ids", "raw_scores", "windows", "window_indices", "window_masks"):
                torch.testing.assert_close(getattr(linked, field), getattr(original, field), atol=0, rtol=0)
            self.assertEqual(linked.token_bank_path, original.token_bank_path)
        reference = check_attention_reference(attention, SEED, bank)
        self.assertEqual(reference["ra_k3_control"]["replay"]["max_absolute_logit_difference"], 0.)
        self.assertTrue(reference["raw_replay"]["passed"])
        self.assertEqual(set(reference["attention_probe"]["repeats"]), {"RA-K3", "RA-K3-attn"})
        candidates._atomic_json(window_reference_path(attention, SEED), reference)
        self.assertIn("[WIN04 PASS]", self._cli(yaml_path, attention.variant, env, stage="window-check", seed=SEED))
        log = self._cli(yaml_path, attention.variant, env)
        self.assertIn(f"[MF18 TRAIN] RA-K3-attn/{SEED} on cpu", log)
        run = experiment / attention.variant / f"seed_{SEED}"
        context = prepare_checkpoint_run(attention, SEED, bank)
        self.assertEqual(_load(run / "last.pt", context)[1].global_step, reference["global_step"])
        changed = {**context.fingerprints, "windows": {**context.fingerprints["windows"], "aggregation": "mean"}}
        with self.assertRaisesRegex(ValueError, "identity differs in.*fingerprints"):
            _load(run / "last.pt", replace(context, fingerprints=changed))
        report = compare_runs(attention, window_variant=attention.variant, seed=SEED)
        self.assertEqual(report["status"], "complete")
        self.assertEqual([row["contrast"] for row in report["contrasts"]], ["RA-K3-attn - RA-K3", "RA-K3-attn - RA"])
        self.assertIn("comparison.validation.RA-K3-attn.seed_42.json",
                      self._cli(yaml_path, attention.variant, env, stage="compare", seed=SEED))
        self.assertEqual(old_files, {path: (protocol._digest(path), path.stat().st_mtime_ns) for path in watched})
        print(f"[WIN04 FIXTURE PASS] RA-K3 replay max_abs_diff=0.0; shared cache; {reference['attention_probe']}", flush=True)

    def _check_validation_reuse(self, cfg, bank):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED)
            model = WindowReranker(4, 4, resolve_variant(cfg, cfg.variant))
            initial_rng = torch.get_rng_state()
            retained = prepare_validation_dataset(cfg, bank, 4)
            kwargs = {"model": model, "seed": SEED, "token_bank": bank, "save": False}
            evaluate_variant(cfg, "validation", validation_dataset=retained, **kwargs)
            with patch.object(candidates, "_part_hashes", wraps=candidates._part_hashes) as audits:
                started = perf_counter()
                fresh = evaluate_variant(cfg, "validation", **kwargs)[cfg.variant]
                fresh_seconds = perf_counter() - started
                before = audits.call_count
                started = perf_counter()
                reuse = evaluate_variant(cfg, "validation", validation_dataset=retained, **kwargs)[cfg.variant]
                retained_seconds = perf_counter() - started
                after = audits.call_count - before
            self.assertLess(after, before)
            self.assertIsNotNone(retained.dataset._store)
            self.assertTrue(model.training)
            torch.testing.assert_close(torch.get_rng_state(), initial_rng, atol=0, rtol=0)
            np.testing.assert_array_equal(fresh.scores, reuse.scores)
            np.testing.assert_array_equal(fresh.labels, reuse.labels)
            np.testing.assert_array_equal(fresh.candidate_columns, reuse.candidate_columns)
            np.testing.assert_equal(fresh.metrics, reuse.metrics)
            self.assertEqual(fresh.summary["identity"], reuse.summary["identity"])
            modified = next(path for path in retained.sources if path.name == "windows.npz")
            info = modified.stat()
            os.utime(modified, ns=(info.st_atime_ns, info.st_mtime_ns + 10000))
            with self.assertRaisesRegex(ValueError, "window plan or ESM residue store changed"):
                retained.verify(cfg, bank)
            print(f"[WIN03 FIXTURE PASS] {cfg.variant}: shard audits {before} -> {after}; exact logits and metrics; "
                  f"one warm CPU validation {fresh_seconds:.4f}s -> {retained_seconds:.4f}s",
                  flush=True)
