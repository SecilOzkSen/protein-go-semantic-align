"""Evaluate the MF pilot variants on the same audited benchmark."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields, replace
import hashlib
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter
from typing import TYPE_CHECKING, Literal

import numpy as np

from src.mzsgo_fa_benchmark import evaluate_mzsgo_generic
from src.reranking import metrics
from src.reranking.baseline import _validation_inputs
from src.reranking.candidates import (_cache_path, _exclusive, _json_bytes, _store_inventory, _top_columns,
                                     _window_cache_spec, _write_json, load_budget_lock)
from src.reranking.config import (LEARNED_VARIANTS, WINDOW_ATTENTION, WINDOW_VARIANTS, Config, load_config,
                                  resolve_variant, window_policy)
from src.reranking.protocol import Protocol, _digest, _require, _read_json, build_protocol

if TYPE_CHECKING:
    from src.reranking.dataset import CandidateBatch, CandidateDataset
    from src.reranking.device_batches import DeviceTokenBank
    from src.reranking.go_tokens import GoTokenBank
    from src.reranking.model import WindowReranker


EvalSplit = Literal["validation", "general"]
_SELECTION_METRIC = "benchmark_protein_fmax"


@dataclass(frozen=True)
class Evaluation:
    """Native score rows, full references, and the shared metric outputs."""

    metrics: dict
    summary: dict
    protein_ids: tuple[str, ...]
    go_ids: tuple[int, ...]
    labels: np.ndarray
    scores: np.ndarray
    candidate_columns: np.ndarray | None


def _file_stamps(paths: tuple[Path, ...]) -> tuple[tuple[int, ...], ...]:
    stamps = []
    for path in paths:
        state = path.stat()
        stamps.append((state.st_dev, state.st_ino, state.st_size, state.st_mtime_ns, state.st_ctime_ns))
    return tuple(stamps)


@dataclass(frozen=True)
class ValidationDataset:
    """Process-local candidate rows and ESM index for successive validation epochs."""

    cfg: Config
    token_bank: GoTokenBank
    dataset: CandidateDataset
    sources: tuple[Path, ...]
    stamps: tuple[tuple[int, ...], ...]

    def verify(self, cfg: Config, token_bank: GoTokenBank) -> None:
        _require(cfg == self.cfg and token_bank is self.token_bank, "Retained validation inputs belong to another run")
        _require(_file_stamps(self.sources) == self.stamps, "Validation window plan or ESM residue store changed")


def prepare_validation_dataset(cfg: Config, token_bank: GoTokenBank, k: int) -> ValidationDataset:
    """Retain only authenticated inputs; the budget and protocol are re-audited each evaluation."""
    from src.reranking.dataset import CandidateDataset

    esm_files, _ = _store_inventory(cfg)
    sources = [cfg.paths.residue_store, *esm_files]
    if cfg.variant in WINDOW_VARIANTS:
        directory, _ = _window_cache_spec(cfg, "validation", k)
        parts = sorted(directory.glob("part-*"))
        sources += [directory, directory / "manifest.json", directory / "complete.json", *parts]
        sources += [part / name for part in parts for name in ("shard.json", "windows.npz")]
    paths = tuple(sources)
    stamps = _file_stamps(paths)
    dataset = CandidateDataset(cfg, "validation", token_bank)
    _require(dataset.k == k, "Retained validation dataset uses a different K")
    prepared = ValidationDataset(cfg, token_bank, dataset, paths, stamps)
    prepared.verify(cfg, token_bank)
    return prepared


def _full_labels(protocol: Protocol) -> np.ndarray:
    go_columns = {go: index for index, go in enumerate(protocol.go_ids)}
    _require(bool(protocol.protein_ids) and len(set(protocol.protein_ids)) == len(protocol.protein_ids)
             and bool(go_columns) and len(go_columns) == len(protocol.go_ids)
             and set(protocol.references) == set(protocol.protein_ids),
             "Invalid protein or GO identities in the evaluation protocol")
    labels = np.zeros((len(protocol.protein_ids), len(go_columns)), dtype=bool)
    for row, pid in enumerate(protocol.protein_ids):
        refs = protocol.references[pid]
        _require(bool(refs) and refs <= go_columns.keys(), f"Missing or out-of-universe references for {pid}")
        labels[row, [go_columns[go] for go in refs]] = True
    return labels


def _general_raw(cfg: Config, protocol: Protocol, labels: np.ndarray) -> dict:
    from src.evaluation.mzsgo_saved_retrieval import load_artifacts
    from src.ablations.b3_frequency_infonce.data import go_int

    source = load_artifacts(cfg.paths.general_raw_dir)
    _require(source["metadata"]["checkpoint_sha256"] == cfg.checkpoint.sha256
             and source["input_sha256"]["evaluation_manifest.json"] == cfg.retrieval.general_raw_manifest_sha256
             and tuple(source["protein_ids"]) == protocol.protein_ids
             and tuple(map(go_int, source["go_ids"])) == protocol.go_ids
             and np.array_equal(source["labels"], labels), "General RAW archive and protocol are misaligned")
    return source


def _native_top_k(raw: np.ndarray, k: int, batch_size: int) -> np.ndarray:
    columns = np.empty((len(raw), k), dtype=np.int64)
    for start in range(0, len(raw), batch_size):
        rows = slice(start, start + batch_size)
        columns[rows] = _top_columns(raw[rows], k)
    return columns


def _score_batch(
    model: WindowReranker, batch: CandidateBatch, token_bank: GoTokenBank, *,
    expected_ids: np.ndarray, expected_raw: np.ndarray, expected_labels: np.ndarray, device,
    device_tokens: DeviceTokenBank | None = None,
) -> np.ndarray:
    import torch

    k = expected_ids.shape[1]
    values = np.empty(expected_ids.size, dtype=np.float32)
    if device_tokens is None:
        chunks = batch.iter_chunks(token_bank)
    else:
        _require(device_tokens.source is token_bank and device_tokens.device == torch.device(device),
                 "Resident GO tokens differ from the active bank or device")
        chunks = device_tokens.iter_chunks(batch)
        gpu_values = torch.empty(expected_ids.size, dtype=torch.float32, device=device)
    seen = np.zeros(expected_ids.size, dtype=bool)
    offset = 0
    for chunk in chunks:
        pair = chunk.pairs
        groups, ids, ranks = (getattr(pair, key).numpy() for key in ("protein_indices", "go_ids", "ranks"))
        size = len(ids)
        _require(size > 0 and offset + size <= len(values)
                 and all(array.shape == (size,) and array.dtype.kind in "iu" for array in (groups, ids, ranks))
                 and bool(((groups >= 0) & (groups < len(expected_ids)) & (ranks >= 1) & (ranks <= k)).all()),
                 "Extra, empty or invalid candidate chunk")
        indices = groups * k + ranks - 1
        _require(len(np.unique(indices)) == size and not bool(seen[indices].any()),
                 "Duplicate candidate row in reranker output")
        _require(np.array_equal(indices, np.arange(offset, offset + size))
                 and np.array_equal(ids, expected_ids[groups, ranks - 1]),
                 "Protein or GO candidate order differs from the audited locked prefix")
        rows = slice(offset, offset + size)
        raw = chunk.inputs.raw_scores if device_tokens is None else batch.raw_scores[rows]
        _require(np.array_equal(pair.labels.numpy(), expected_labels[groups, ranks - 1])
                 and np.array_equal(raw.numpy(), expected_raw[groups, ranks - 1]),
                 "Candidate annotations or RAW values changed during collation")
        if device_tokens is None:
            inputs = replace(chunk.inputs, **{field.name: getattr(chunk.inputs, field.name).to(device)
                                             for field in fields(chunk.inputs)})
            logits = model(inputs)
        else:
            logits = model(chunk.inputs, window_mask_checked=True)
        _require(logits.shape == (size,), "Reranker returned a missing or extra logit row")
        if device_tokens is None:
            values[indices] = logits.float().cpu().numpy()
        else:
            gpu_values[rows].copy_(logits)
        seen[indices] = True
        offset += size
    _require(offset == len(values) and bool(seen.all()), "Missing reranker candidate rows")
    if device_tokens is not None:
        values = gpu_values.cpu().numpy()
    _require(bool(np.isfinite(values).all()), "Nonfinite reranker logit")
    return values.reshape(expected_ids.shape)


def _reranked(cfg, protocol, labels, k, lock_sha, token_bank, model, general_raw, device_tokens,
              validation_dataset: ValidationDataset | None = None):
    import torch
    from src.reranking.dataset import CandidateDataset, collate
    from src.reranking.device_batches import stage_cuda_tokens

    setup_start = perf_counter()
    if validation_dataset is None:
        dataset = CandidateDataset(cfg, protocol.split, token_bank)
    else:
        _require(protocol.split == "validation", "Retained datasets are validation-only")
        validation_dataset.verify(cfg, token_bank)
        dataset = validation_dataset.dataset
    _require(len(dataset) == len(labels) and dataset.k == k and dataset.budget_sha256 == lock_sha,
             "Candidate dataset differs from the audited cohort or budget lock")
    device = torch.device(cfg.runtime.device)
    active_device = next(model.parameters()).device
    _require(active_device.type == device.type and (device.index is None or active_device.index == device.index),
             "Reranker device differs from the configured runtime")
    device = active_device
    if device_tokens is None:
        device_tokens = stage_cuda_tokens(token_bank, device)
    columns = np.empty((len(labels), k), dtype=np.int64)
    logits = np.empty(columns.shape, dtype=np.float32)
    go_index = {go: index for index, go in enumerate(protocol.go_ids)}
    size = cfg.optimizer.batch_size
    was_training = model.training
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    model.eval()
    try:
        bf16 = cfg.runtime.training_autocast == "bfloat16"
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            for first in range(0, len(dataset), size):
                end = min(first + size, len(dataset))
                rows = [dataset[i] for i in range(first, end)]
                pids = protocol.protein_ids[first:end]
                _require(tuple(row.protein_id for row in rows) == pids
                         and all(row.references == protocol.references[pid]
                                 and row.source_references == protocol.source_references[pid]
                                 for row, pid in zip(rows, pids)), "Protein order or full reference sets changed")
                ids = np.stack([row.go_ids.numpy() for row in rows])
                try:
                    picked = np.array([[go_index[go] for go in row] for row in ids], dtype=np.int64)
                except KeyError as error:
                    raise ValueError(f"Candidate GO ID is outside the evaluation universe: {error.args[0]}") from error
                _require(picked.shape == (len(rows), k) and all(len(set(row)) == k for row in picked),
                         "Duplicate or missing GO IDs in the locked prefix")
                if general_raw is not None:
                    _require(np.array_equal(picked, _top_columns(general_raw[first:end], k)),
                             "General candidates differ from the archived natural RAW Top-K")
                batch = collate(rows, chunk_size=cfg.runtime.candidate_chunk_size)
                _require(batch.protein_ids == pids and batch.references == tuple(protocol.references[pid] for pid in pids),
                         "Collation changed protein order or full reference sets")
                logits[first:end] = _score_batch(
                    model, batch, token_bank, expected_ids=ids,
                    expected_raw=np.stack([row.raw_scores.numpy() for row in rows]),
                    expected_labels=np.take_along_axis(labels[first:end], picked, axis=1), device=device,
                    device_tokens=device_tokens,
                )
                columns[first:end] = picked
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        if validation_dataset is not None:
            validation_dataset.verify(cfg, token_bank)
        return logits, columns, start - setup_start, perf_counter() - start, peak, dataset.window_selection
    finally:
        model.train(was_training)


def _benchmark(
    protocol: Protocol, labels: np.ndarray, scores: np.ndarray, columns: np.ndarray | None, *,
    name: str, score_kind: metrics.ScoreKind, k: int, threshold: float, identity: dict, cost: dict,
) -> Evaluation:
    start = perf_counter()
    if columns is None:
        dense, mask = scores, None
    else:
        _require(scores.shape == columns.shape == (len(labels), k)
                 and bool(((columns >= 0) & (columns < labels.shape[1])).all())
                 and all(len(set(row)) == k for row in columns), "Invalid scoring matrix or locked candidate columns")
        dense = np.zeros(labels.shape, dtype=scores.dtype)
        mask = np.zeros(labels.shape, dtype=bool)
        np.put_along_axis(dense, columns, scores, axis=1)
        np.put_along_axis(mask, columns, True, axis=1)
    result = metrics.evaluate_scores(dense, labels, mask, score_kind=score_kind, fixed_threshold=threshold, ks=(k,))
    metric_seconds = perf_counter() - start
    total = cost["setup_seconds"] + cost["reranker_seconds"] + metric_seconds
    cost = {**cost, "metrics_seconds": metric_seconds, "total_seconds": total, "seconds_per_protein": total / len(labels)}
    best_index = int(result["curve"]["f1"].argmax())
    fixed_indices = np.flatnonzero(result["curve"]["thresholds"] == threshold)
    _require(len(fixed_indices) == 1, "Fixed operating threshold is outside the validation benchmark grid")
    counts = result["bootstrap_counts"]["predictions"]
    recall = result["curve"]["recall"]
    summary = {
        "name": name, "split": protocol.split, "score_kind": score_kind, "k": k,
        "score_scope": "full" if columns is None else "top_k", "n_proteins": len(labels), "n_go": labels.shape[1],
        "n_scored_pairs": scores.size, "n_reference_positive_pairs": int(labels.sum()),
        "n_source_reference_positive_pairs": protocol.manifest["n_source_positive_pairs"],
        "n_predictions_at_best_threshold": int(counts[:, best_index].sum()),
        "n_predictions_at_fixed_threshold": int(counts[:, fixed_indices[0]].sum()),
        "pr_recall_range": [float(recall.min()), float(recall.max())],
        "candidate_order_sha256": (hashlib.sha256(np.asarray(protocol.go_ids)[columns].astype("<i8").tobytes()).hexdigest()
                                   if columns is not None else None),
        "ties": {"rank": "descending native score, then audited GO order", "threshold": "first maximum, score >= threshold"},
        "metrics": {key: value for key, value in result.items() if key not in ("curve", "bootstrap_counts")},
        "identity": identity, "cost": cost,
    }
    if protocol.split == "validation":
        summary["validation_selection_threshold"] = result["benchmark_best_threshold"]
    return Evaluation(result, summary, protocol.protein_ids, protocol.go_ids, labels, scores, columns)


def _check_r0_parity(item: Evaluation, expected: dict) -> None:
    keys = (_SELECTION_METRIC, "benchmark_protein_pr_trapezoidal_aupr", "benchmark_best_threshold")
    _require(np.allclose([item.metrics[key] for key in keys], [expected[key] for key in keys], rtol=0, atol=1e-12),
             f"{item.summary['name']} differs from the recorded RAW benchmark")


def _save_results(directory: Path, results: dict[str, Evaluation]) -> None:
    directory.parent.mkdir(parents=True, exist_ok=True)
    with _exclusive(directory.parent):
        _require(not directory.exists(), f"Evaluation output already exists: {directory}")
        with tempfile.TemporaryDirectory(prefix=".stage-", dir=directory.parent) as temp:
            stage = Path(temp) / "evaluation"
            stage.mkdir()
            for name, item in results.items():
                target = stage / name
                target.mkdir()
                ids = np.asarray(item.go_ids, dtype=np.int64)
                predictions = {
                    "protein_ids": np.asarray(item.protein_ids), "go_ids": ids, "labels": item.labels,
                    "scores": item.scores,
                }
                if item.candidate_columns is not None:
                    predictions["candidate_go_ids"] = ids[item.candidate_columns]
                curve, counts = item.metrics["curve"], item.metrics["bootstrap_counts"]
                artifacts = {
                    "predictions.npz": predictions,
                    "protein_threshold_stats.npz": {**counts, **curve, "protein_ids": predictions["protein_ids"]},
                }
                for filename, arrays in artifacts.items():
                    with (target / filename).open("wb") as handle:
                        np.savez_compressed(handle, **arrays)
                        handle.flush()
                        os.fsync(handle.fileno())
                _write_json(target / "summary.json", {
                    **item.summary, "files": {filename: _digest(target / filename) for filename in artifacts},
                })
            stage.rename(directory)


def evaluate_variant(
    cfg: Config, split: EvalSplit, *, seed: int | None = None, token_bank: GoTokenBank | None = None,
    model: WindowReranker | None = None, save: bool = True,
    device_tokens: DeviceTokenBank | None = None,
    validation_dataset: ValidationDataset | None = None,
) -> dict[str, Evaluation]:
    """Evaluate R0-full/R0@K or the selected learned variant.

    A live model is only accepted on validation. The trainer can use save=False
    for epoch selection. General always uses the locked validation threshold.
    """
    _require(split in ("validation", "general"), "Only validation and locked General evaluation are supported")
    _require(cfg.variant not in WINDOW_VARIANTS or split == "validation", "Window experiments are validation-only")
    _require(model is None or (split == "validation" and cfg.variant in LEARNED_VARIANTS),
             "A live reranker can only be evaluated on validation")
    _require(validation_dataset is None or (model is not None and split == "validation" and not save),
             "Retained inputs are only for in-process validation")
    if cfg.variant == "R0":
        _require(token_bank is None and device_tokens is None, "R0 reads archived RAW scores without a token bank")
        cfg = replace(cfg, tokens=None)
    else:
        _require(token_bank is not None, "Learned variants require the completed MF09 token bank")
    resolved = resolve_variant(cfg, cfg.variant)
    chosen_seed = cfg.sweep.screening_seed if seed is None else seed
    _require(type(chosen_seed) is int and chosen_seed in cfg.sweep.seeds, "Evaluation seed is outside the configured sweep")
    run = next(item for item in resolved.runs if item.seed == chosen_seed)
    destination = run.directory / "evaluation" / split
    if save:
        _require(not destination.exists(), f"Evaluation output already exists: {destination}")

    start = perf_counter()
    lock_path = cfg.output.directory / cfg.output.run_id / "budget_lock.json"
    k, lock_sha = load_budget_lock(cfg, lock_path)
    lock = _read_json(lock_path)
    _require(k == lock["k"] and lock_sha == _digest(lock_path), "Validation budget lock changed during evaluation setup")
    metric_version = {
        "protocol": "mzsgo-general-raw-protein-101-thresholds",
        "reranking_metrics_sha256": _digest(Path(metrics.__file__)),
        "benchmark_metrics_sha256": _digest(Path(evaluate_mzsgo_generic.__file__)), "numpy": np.__version__,
    }
    _require(lock.get("metric_version") == metric_version, "Current metric implementation differs from the MF08 lock")
    selected_rows = [row for row in lock["r0_at_k"] if row["k"] == k and row["passed"] is True]
    _require(len(selected_rows) == 1, "MF08 lock lacks a unique passing validation record for the selected K")
    top_k_record = selected_rows[0]
    fixed = top_k_record["benchmark_best_threshold"]
    best = None
    model_sha = None
    if cfg.variant != "R0":
        import torch
        from src.reranking.checkpoints import load_best, prepare_checkpoint_run
        from src.reranking.model import WindowReranker

        if model is None:
            context = prepare_checkpoint_run(cfg, chosen_seed, token_bank)
            _require(context.k == k and context.fingerprints["budget_sha256"] == lock_sha,
                     "Reranker checkpoint and evaluation budget differ")
            dims = context.fingerprints["input_dimensions"]
            # Loading a winner must not consume the caller's training RNG.
            with torch.random.fork_rng(devices=[]):
                model = WindowReranker(dims["d_h"], dims["d_g"], resolved)
            best = load_best(context, model=model)
            _require(best.selection_metric == _SELECTION_METRIC, "Checkpoint was selected using a different metric")
            fixed = best.best_threshold
            model_sha = _digest(context.run.directory / "best.pt")
            model.to(cfg.runtime.device)
        _require(isinstance(model, WindowReranker) and model.pooling == resolved.pooling
                 and model.window_aggregation == resolved.window_aggregation
                 and model.go_projection.out_features == cfg.model.hidden_dim and model.head[2].p == cfg.model.dropout,
                 "Reranker readout or head differs from the configured variant")

    # Complete the lock, checkpoint and operating-threshold checks before opening General targets.
    grid = np.linspace(0, 1, 101)
    thresholds = [fixed]
    if cfg.variant == "R0":
        thresholds.append(lock["r0_full"]["benchmark_best_threshold"])
    _require(all(np.count_nonzero(grid == threshold) == 1 for threshold in thresholds),
             "An operating threshold is outside the validation benchmark grid")
    protocol = build_protocol(cfg, split, audit_general=split == "general")
    labels = _full_labels(protocol)
    archive = _general_raw(cfg, protocol, labels) if split == "general" else None
    identity = {
        "variant": cfg.variant, "seed": chosen_seed, "run_id": run.run_id, "budget_sha256": lock_sha,
        "candidate_cache_id": resolved.candidate_cache_id,
        "token_cache_id": token_bank.directory.name if token_bank is not None else None,
        "frozen_checkpoint_sha256": cfg.checkpoint.sha256, "reranker_checkpoint_sha256": model_sha,
        "selected_validation_epoch": best.completed_epoch if best is not None else None,
        "protein_order_sha256": protocol.manifest["protein_order_sha256"],
        "go_order_sha256": protocol.manifest["go_order_sha256"], "metric_version": metric_version,
    }
    if cfg.variant == "R0":
        if archive is None:
            manifest = _read_json(_cache_path(cfg, "validation") / "manifest.json")
            raw, cached_labels, columns = _validation_inputs(cfg, manifest)
            _require(np.array_equal(labels, cached_labels), "Validation RAW and full reference rows differ")
            columns = columns[:, :k]
        else:
            raw = archive["scores"]
            columns = _native_top_k(raw, k, cfg.runtime.scorer_batch_size)
        cost = {"setup_seconds": perf_counter() - start, "reranker_seconds": 0.0, "peak_gpu_memory_bytes": None,
                "shared_extraction_included": False}
        baseline_identity = {**identity, "fixed_threshold_source": "MF08 validation budget lock"}
        full = _benchmark(protocol, labels, raw, None, name="R0-full", score_kind="raw", k=k,
                          threshold=lock["r0_full"]["benchmark_best_threshold"], identity=baseline_identity, cost=cost)
        top = _benchmark(protocol, labels, np.take_along_axis(raw, columns, axis=1), columns,
                         name="R0@K", score_kind="raw", k=k, threshold=fixed, identity=baseline_identity, cost=cost)
        if split == "validation":
            _check_r0_parity(full, lock["r0_full"])
            _check_r0_parity(top, top_k_record)
        else:
            recorded = archive["metadata"]["overall_generic_crosscheck"]
            _check_r0_parity(full, {_SELECTION_METRIC: recorded["Fmax"],
                                    "benchmark_protein_pr_trapezoidal_aupr": recorded["AUPR"],
                                    "benchmark_best_threshold": recorded["threshold"]})
        results = {"R0-full": full, "R0-at-K": top}
    else:
        setup = perf_counter() - start
        logits, columns, dataset_setup, seconds, peak, window_selection = _reranked(
            cfg, protocol, labels, k, lock_sha, token_bank, model, archive["scores"] if archive is not None else None,
            device_tokens, validation_dataset,
        )
        cost = {"setup_seconds": setup + dataset_setup, "reranker_seconds": seconds, "peak_gpu_memory_bytes": peak,
                "shared_extraction_included": False}
        identity["fixed_threshold_source"] = ("MF13 selected validation checkpoint" if best is not None
                                               else "MF08 R0@K validation threshold")
        if window_selection is not None:
            from src.reranking.checkpoints import window_reference_path

            identity["window_selection"] = {**window_policy(cfg), **window_selection}
            identity["window_reference_sha256"] = _digest(window_reference_path(cfg, chosen_seed))
        results = {cfg.variant: _benchmark(protocol, labels, logits, columns, name=cfg.variant, score_kind="logit",
                                           k=k, threshold=fixed, identity=identity, cost=cost)}
    if save:
        _save_results(destination, results)
    return results


def check_window_reference(cfg: Config, seed: int, token_bank: GoTokenBank) -> dict:
    """Replay a small original RAW check and one RA batch against its saved evaluation."""
    import torch
    from src.reranking.checkpoints import (_checked_best, _load, prepare_checkpoint_run, window_reference_sources,
                                           window_replay_code)
    from src.reranking.model import WindowReranker
    from src.reranking.retriever import load_frozen
    from src.reranking.trainer import _LEGACY_TRAINER_SHA256, _initial_identity

    ra = replace(cfg, variant="RA", resume=None)
    paths = window_reference_sources(ra, seed)
    hashes = {key: _digest(path) for key, path in paths.items()}
    sources = _read_json(paths["frozen_manifest"])
    context = prepare_checkpoint_run(ra, seed, token_bank)
    _require(context.k == cfg.sweep.window_candidate_k, "Reference RA must use the locked window experiment GO budget")
    last_payload, last = _load(paths["last"], context)
    payload, best = _checked_best(paths["best"], context, last)
    _require(last.next_epoch == cfg.optimizer.epochs or last.patience_count >= cfg.optimizer.patience,
             "The matched RA reference must have completed training")
    _require(best.selection_metric == _SELECTION_METRIC, "Reference RA was selected with a different metric")
    dims = context.fingerprints["input_dimensions"]
    n_train = sources["data"]["n_train_proteins"]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = WindowReranker(dims["d_h"], dims["d_g"], resolve_variant(ra, "RA"))
        initial = _initial_identity(context, model, n_train)
    record = _read_json(paths["training_identity"])
    original = record["initial"]
    equal_fields = ("parameter_sha256", "first_epoch_protein_order_sha256", "training_settings_sha256", "n_train_proteins", "k", "scheduler")
    epoch_order = [row["candidate_order_sha256"] for row in last.history]
    _require(record["format"] == "mf-reranker-training-order-v1" and record["variant"] == "RA"
             and record["run_id"] == cfg.output.run_id and record["seed"] == seed
             and all(original[key] == initial[key] for key in equal_fields)
             and original["trainer_source_sha256"] in (initial["trainer_source_sha256"], *_LEGACY_TRAINER_SHA256)
             and original["input_fingerprints_sha256"] == hashlib.sha256(_json_bytes(last_payload["identity"]["fingerprints"])).hexdigest()
             and record["candidate_order_sha256_by_epoch"] == epoch_order
             and last.global_step == last.next_epoch * ((n_train + cfg.optimizer.batch_size - 1) // cfg.optimizer.batch_size),
             "Reference RA initial weights, batch budget or candidate order cannot be verified")
    raw = load_frozen(ra, "validation", audit_general=False).parity
    replay, _, _ = _replay_window_winner(ra, seed, token_bank, model, payload, best, paths, hashes)
    return {"format": "mf-window-reference-v1", "seed": seed, "files": hashes,
            "replay_code": window_replay_code(), "raw_replay": raw, "reference_initial": original,
            "completed_epochs": last.next_epoch, "global_step": last.global_step, "candidate_order_sha256_by_epoch": epoch_order,
            "runtime": context.fingerprints["runtime"], "selected_epoch": best.completed_epoch,
            "selected_threshold": best.best_threshold, "ra_replay": replay}


def _replay_window_winner(cfg, seed, token_bank, model, payload, best, paths, hashes) -> tuple[dict, CandidateBatch, float]:
    import torch
    from src.reranking.compare import _check_summary
    from src.reranking.dataset import CandidateDataset, collate
    from src.reranking.device_batches import stage_cuda_tokens

    summary = _read_json(paths["summary"])
    _check_summary(summary, cfg.variant, seed, "validation", cfg, _read_json(paths["budget"]), hashes["budget"])
    _require(summary["files"]["predictions.npz"] == hashes["predictions"]
             and summary["identity"]["reranker_checkpoint_sha256"] == hashes["best"]
             and summary["identity"]["token_cache_id"] == token_bank.directory.name
             and summary["identity"]["selected_validation_epoch"] == best.completed_epoch
             and summary["metrics"]["fixed_threshold"] == best.best_threshold,
             f"{cfg.variant} archive is stale or checkpoint-mismatched")
    started = perf_counter()
    protocol = build_protocol(cfg, "validation", audit_general=False)
    dataset = CandidateDataset(cfg, "validation", token_bank)
    n = min(cfg.optimizer.batch_size, len(dataset))
    rows = [dataset[i] for i in range(n)]
    pids = tuple(row.protein_id for row in rows)
    ids = np.stack([row.go_ids.numpy() for row in rows])
    with np.load(paths["predictions"], allow_pickle=False) as archive:
        _require(tuple(archive["protein_ids"]) == protocol.protein_ids and pids == protocol.protein_ids[:n]
                 and tuple(archive["go_ids"]) == protocol.go_ids and np.array_equal(archive["candidate_go_ids"][:n], ids),
                 f"{cfg.variant} reference archive has a different protein or GO order")
        expected = archive["scores"][:n]
    batch = collate(rows, chunk_size=cfg.runtime.candidate_chunk_size)
    prepare_seconds = perf_counter() - started
    model.load_state_dict(payload["model"], strict=True)
    model.to(cfg.runtime.device).eval()
    device = next(model.parameters()).device
    bank = stage_cuda_tokens(token_bank, device)
    bf16 = cfg.runtime.training_autocast == "bfloat16"
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
        actual = _score_batch(model, batch, token_bank,
                              expected_ids=ids, expected_raw=np.stack([row.raw_scores.numpy() for row in rows]),
                              expected_labels=np.stack([row.labels.numpy() for row in rows]), device=device, device_tokens=bank)
    _require(actual.shape == expected.shape, f"{cfg.variant} reference archive has a different logit shape")
    delta = np.abs(actual.astype(np.float64) - expected)
    atol = cfg.checks.raw_atol
    _require(bool(np.isfinite(delta).all()) and float(delta.max()) <= atol,
             f"Old {cfg.variant} validation logit replay failed: max_abs_diff={delta.max()}, atol={atol}")
    _require(hashes == {key: _digest(path) for key, path in paths.items()}, f"{cfg.variant} reference changed during replay")
    return {"passed": True, "protein_ids": pids, "n_pairs": actual.size, "atol": atol, "rtol": 0,
            "max_absolute_logit_difference": float(delta.max())}, batch, prepare_seconds


def check_attention_reference(cfg: Config, seed: int, token_bank: GoTokenBank) -> dict:
    """Audit the shared lock, archived control, and both readouts on a small paired batch."""
    import torch
    from src.reranking.checkpoints import _checked_best, _load, prepare_checkpoint_run, window_reference_sources
    from src.reranking.model import WindowReranker
    from src.reranking.trainer import _LEGACY_TRAINER_SHA256

    _require(cfg.variant == WINDOW_ATTENTION, "Expected the window attention experiment")
    control = replace(cfg, variant="RA-K3", resume=None)
    paths = window_reference_sources(control, seed, control.variant)
    hashes = {key: _digest(path) for key, path in paths.items()}
    context = prepare_checkpoint_run(control, seed, token_bank)
    last_payload, last = _load(paths["last"], context)
    payload, best = _checked_best(paths["best"], context, last)
    reference = check_window_reference(cfg, seed, token_bank)
    order = [row["candidate_order_sha256"] for row in last.history]
    record = _read_json(paths["training_identity"])
    original = record["initial"]
    paired_keys = ("parameter_sha256", "first_epoch_protein_order_sha256", "training_settings_sha256",
                   "n_train_proteins", "k", "scheduler")
    _require(last.next_epoch == reference["completed_epochs"] and last.global_step == reference["global_step"]
             and order == reference["candidate_order_sha256_by_epoch"] == record["candidate_order_sha256_by_epoch"]
             and all(original[key] == reference["reference_initial"][key] for key in paired_keys)
             and original["input_fingerprints_sha256"] == hashlib.sha256(_json_bytes(last_payload["identity"]["fingerprints"])).hexdigest()
             and original["trainer_source_sha256"] in (*_LEGACY_TRAINER_SHA256, reference["replay_code"]["trainer.py"])
             and record["format"] == "mf-reranker-training-order-v1"
             and (record["variant"], record["seed"], record["run_id"]) == ("RA-K3", seed, cfg.output.run_id)
             and last.selection_metric == best.selection_metric == _SELECTION_METRIC,
             "RA-K3 control does not match the verified initialization, training order or budget")
    dims = context.fingerprints["input_dimensions"]
    with torch.random.fork_rng(devices=[]):
        model = WindowReranker(dims["d_h"], dims["d_g"], resolve_variant(control, control.variant))
    replay, batch, validation_prepare = _replay_window_winner(control, seed, token_bank, model, payload, best, paths, hashes)
    del model
    probe = _probe_window_readouts(cfg, control, seed, token_bank, dims, batch, original["parameter_sha256"])
    probe["validation_input_setup_seconds"] = validation_prepare
    _require(hashes == {key: _digest(path) for key, path in paths.items()}, "RA-K3 control changed during WIN04 checks")
    return {**reference, "ra_k3_control": {"files": hashes, "replay": replay}, "attention_probe": probe}


def _probe_window_readouts(cfg, control, seed, token_bank, dims, validation_batch, initial_sha) -> dict:
    """Measure forward/backward and scoring on shared disposable batches and weights."""
    import torch
    from src.reranking.dataset import CandidateDataset, collate
    from src.reranking.device_batches import stage_cuda_tokens
    from src.reranking.model import WindowReranker
    from src.reranking.trainer import _optimizer_step, _parameter_hash

    started = perf_counter()
    train = CandidateDataset(cfg, "train", token_bank)
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed))
    items = [train[i] for i in order[:cfg.optimizer.batch_size].tolist()]
    batch = collate(items, chunk_size=cfg.runtime.candidate_chunk_size)
    prepare_seconds = perf_counter() - started
    device = torch.device(cfg.runtime.device)
    gpu = device.type == "cuda"
    if gpu and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    amp = cfg.runtime.training_autocast == "bfloat16"
    resident = stage_cuda_tokens(token_bank, device)
    shape = (len(validation_batch.protein_ids), train.k)
    inputs = {"expected_ids": validation_batch.pairs.go_ids.numpy().reshape(shape),
              "expected_raw": validation_batch.raw_scores.numpy().reshape(shape),
              "expected_labels": validation_batch.pairs.labels.numpy().reshape(shape)}
    times = {}
    with torch.random.fork_rng(devices=[device.index] if gpu else []):
        for variant_cfg in (control, cfg):
            torch.random.default_generator.manual_seed(seed)
            if gpu:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            model = WindowReranker(dims["d_h"], dims["d_g"], resolve_variant(variant_cfg, variant_cfg.variant))
            _require(_parameter_hash(model) == initial_sha, "WIN04 probe does not match the recorded initial weights")
            model.to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.optimizer.learning_rate, weight_decay=cfg.optimizer.weight_decay)
            repeated = []
            for trial in range(3):
                model.train()
                if gpu:
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                clock = perf_counter()
                _optimizer_step(model, optimizer, batch, token_bank, device, amp, resident)
                if gpu:
                    torch.cuda.synchronize(device)
                train_elapsed = perf_counter() - clock
                model.eval()
                clock = perf_counter()
                with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    _score_batch(model, validation_batch, token_bank, device=device, device_tokens=resident, **inputs)
                if gpu:
                    torch.cuda.synchronize(device)
                if trial:
                    repeated.append({"train_update_seconds": train_elapsed,
                                     "validation_scoring_seconds": perf_counter() - clock,
                                     "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if gpu else None})
            times[variant_cfg.variant] = repeated
            del model, optimizer
    return {"device": str(device), "gpu": torch.cuda.get_device_name(device) if gpu else None,
            "training_autocast": cfg.runtime.training_autocast, "chunk_size": cfg.runtime.candidate_chunk_size,
            "train_proteins": len(items), "train_pairs": int(batch.raw_scores.numel()),
            "validation_proteins": shape[0], "validation_pairs": shape[0] * shape[1],
            "train_input_setup_seconds": prepare_seconds, "warmup_updates": 1, "repeats": times}


def open_cached_token_bank(cfg: Config, directory: Path) -> GoTokenBank:
    """Open a completed MF09 bank for the checkpoint input audit."""
    from src.reranking.go_tokens import _open_bank

    directory = directory.resolve()
    _require(cfg.tokens is not None and directory.parent == cfg.tokens.cache_dir.resolve(),
             "Use a completed token bank under the shared YAML cache directory")
    manifest = _read_json(directory / "manifest.json")
    identity = manifest["identity"]
    _require(directory.name == hashlib.sha256(_json_bytes(identity)).hexdigest(),
             "Token bank directory differs from its shared MF09 identity")
    return _open_bank(directory, identity, tuple(manifest["go_ids"]), verify=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--variant", choices=("R0", "RA", "RB"), help="Override the YAML variant for this evaluation")
    parser.add_argument("--split", choices=("validation", "general"), default="validation")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--token-bank", type=Path, help="Completed MF09 token cache for RA or RB")
    args = parser.parse_args()
    cfg = load_config(args.config, variant=args.variant, skip_r0_tokens=True)
    bank = None
    if cfg.variant != "R0":
        _require(args.token_bank is not None, "RA and RB evaluation requires --token-bank")
        bank = open_cached_token_bank(cfg, args.token_bank)
    else:
        _require(args.token_bank is None, "R0 does not take --token-bank")
    for result in evaluate_variant(cfg, args.split, seed=args.seed, token_bank=bank).values():
        print(json.dumps(result.summary, sort_keys=True))


if __name__ == "__main__":
    main()
