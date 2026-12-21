"""Compare completed MF15 artifacts using paired protein bootstrap."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import hashlib
import math
from pathlib import Path
import tempfile
from typing import Literal

import numpy as np

from src.mzsgo_fa_benchmark import evaluate_mzsgo_generic as benchmark
from src.reranking import metrics
from src.reranking.baseline import _meets
from src.reranking.candidates import BUDGET_LOCK_FORMAT, _budget_rule, _exclusive, _top_columns, _write_json
from src.reranking.config import WINDOW_ATTENTION, WINDOW_VARIANTS, Config, Variant, load_config, resolve_variant, window_policy
from src.reranking.protocol import _digest, _order_digest, _read_json, _require


Split = Literal["validation", "general"]
_FULL, _TOP = "R0-full", "R0-at-K"
_MODELS = (_FULL, _TOP, "RA", "RB")
_CONTRASTS = (("RB", "RA"), ("RA", _FULL), ("RB", _FULL), ("RA", _TOP), ("RB", _TOP), (_TOP, _FULL))
_FMAX = "benchmark_protein_fmax"
_AUPR = "benchmark_protein_pr_trapezoidal_aupr"
_FIXED = "benchmark_f1_at_fixed"
_AP = "protein_mean_truncated_ap_at_k"
_THRESHOLDS = np.linspace(0, 1, 101)
_COSTS = ("setup_seconds", "metrics_seconds", "reranker_seconds", "total_seconds", "seconds_per_protein",
          "peak_gpu_memory_bytes")


@dataclass(frozen=True)
class _RunResult:
    protein_ids: tuple[str, ...]
    go_ids: tuple[int, ...]
    labels: np.ndarray
    candidate_ids: np.ndarray
    raw_prefix: np.ndarray | None
    counts: dict
    record: dict


def _same_value(actual, expected, description: str) -> None:
    _require(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12), f"{description} differs from its source")


def _lock(cfg: Config, path: Path, cache_id: str) -> tuple[dict, dict, str]:
    lock_sha = _digest(path)
    lock = _read_json(path)
    version = {"protocol": "mzsgo-general-raw-protein-101-thresholds", "numpy": np.__version__,
               "reranking_metrics_sha256": _digest(Path(metrics.__file__)),
               "benchmark_metrics_sha256": _digest(Path(benchmark.__file__))}
    _require(lock["format"] == BUDGET_LOCK_FORMAT and lock["split"] == "validation"
             and lock["status"] == "selected" and type(lock["k"]) is int and lock["k"] in cfg.sweep.ks
             and lock["decision"] == _budget_rule(cfg) and lock["candidate_cache_id"] == cache_id
             and lock["validation_split_sha256"] == cfg.split.validation_ids_sha256
             and lock["validation_go_order_sha256"] == cfg.retrieval.active_go_ids_sha256
             and lock["validation_bank_sha256"] == cfg.retrieval.train_bank_sha256
             and lock["checkpoint_sha256"] == cfg.checkpoint.sha256 and lock["metric_version"] == version,
             "MF08 validation budget lock differs from the configured split, bank, candidate cache or metric version")
    passing = [row for row in lock["r0_at_k"] if row["passed"] is True]
    _require(bool(passing) and min(row["k"] for row in passing) == lock["k"], "Invalid MF08 selection")
    selected, = [row for row in passing if row["k"] == lock["k"]]
    return lock, selected, lock_sha


def _check_summary(summary: dict, name: str, seed: int, split: Split, cfg: Config, lock: dict, lock_sha: str) -> None:
    identity = summary["identity"]
    baseline = name in (_FULL, _TOP)
    _require(summary["name"] == ("R0@K" if name == _TOP else name) and summary["split"] == split
             and summary["k"] == lock["k"] and summary["score_kind"] == ("raw" if baseline else "logit")
             and summary["score_scope"] == ("full" if name == _FULL else "top_k"), "Unexpected MF15 run scope")
    _require(identity["variant"] == ("R0" if baseline else name) and identity["seed"] == seed
             and identity["run_id"] == cfg.output.run_id and identity["budget_sha256"] == lock_sha
             and identity["candidate_cache_id"] == lock["candidate_cache_id"]
             and identity["frozen_checkpoint_sha256"] == lock["checkpoint_sha256"]
             and identity["metric_version"] == lock["metric_version"], "MF15 run or protocol hash differs from the lock")
    _require(summary["ties"] == {"rank": "descending native score, then audited GO order",
                                "threshold": "first maximum, score >= threshold"}
             and summary["metrics"]["true_path_applied"] is False, "Unexpected MF15 ranking or benchmark policy")
    if baseline:
        _require(all(identity[key] is None for key in ("token_cache_id", "reranker_checkpoint_sha256",
                                                        "selected_validation_epoch"))
                 and identity["fixed_threshold_source"] == "MF08 validation budget lock", "Invalid R0 provenance")
    else:
        for key in ("token_cache_id", "reranker_checkpoint_sha256"):
            value = identity[key]
            _require(isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value),
                     f"Missing or invalid MF15 {key}")
        epoch = identity["selected_validation_epoch"]
        _require(type(epoch) is int and epoch >= 0 and identity["fixed_threshold_source"] == "MF13 selected validation checkpoint",
                 "Learned evaluation must come from a validation-selected checkpoint")
    if name in WINDOW_VARIANTS:
        from src.reranking.candidates import window_cache_record
        from src.reranking.checkpoints import window_reference, window_reference_path

        selected = replace(cfg, variant=name, resume=None)
        window_reference(selected, seed)
        directory, record = window_cache_record(selected, split, lock["k"])
        _require(identity["window_selection"] == {**window_policy(selected), "cache_id": directory.name,
                 "complete_sha256": _digest(directory / "complete.json"), "coverage": record["coverage"]},
                 "Window evaluation was produced with different cache or selection policy")
        _require(identity["window_reference_sha256"] == _digest(window_reference_path(selected, seed)),
                 "Window evaluation uses a different matched RA reference")


def _load_run(directory: Path, name: str, seed: int, split: Split, cfg: Config,
              lock: dict, selected: dict, lock_sha: str) -> _RunResult:
    summary_path = directory / "summary.json"
    summary = _read_json(summary_path)
    _check_summary(summary, name, seed, split, cfg, lock, lock_sha)
    identity = summary["identity"]
    k = lock["k"]
    predictions_path = directory / "predictions.npz"
    stats_path = directory / "protein_threshold_stats.npz"
    for path in (predictions_path, stats_path):
        _require(_digest(path) == summary["files"][path.name], f"MF15 artifact SHA256 differs: {path}")
    with np.load(predictions_path, allow_pickle=False) as data:
        raw_pids, raw_go = data["protein_ids"], data["go_ids"]
        _require(raw_pids.ndim == raw_go.ndim == 1 and raw_pids.dtype.kind == "U" and raw_go.dtype.kind in "iu",
                 "Invalid protein or GO identifiers")
        protein_ids, go_ids = tuple(raw_pids.tolist()), tuple(raw_go.tolist())
        labels, scores = data["labels"], data["scores"]
        _require(("candidate_go_ids" in data) == (name != _FULL), "Invalid candidate-score scope")
        candidates = data["candidate_go_ids"] if name != _FULL else None

    n, g = len(protein_ids), len(go_ids)
    protein_sha, go_sha = _order_digest(protein_ids), _order_digest(go_ids)
    expected_go_sha = cfg.retrieval.general_go_ids_sha256 if split == "general" else lock["validation_go_order_sha256"]
    _require(n == len(set(protein_ids)) == summary["n_proteins"] and all(pid and pid == pid.strip() for pid in protein_ids)
             and g == len(set(go_ids)) == summary["n_go"] and all(go > 0 for go in go_ids)
             and n > 0 and g >= k and protein_sha == identity["protein_order_sha256"]
             and go_sha == identity["go_order_sha256"] == expected_go_sha, "Protein or GO order differs from the audited protocol")
    _require(labels.shape == (n, g) and labels.dtype.kind == "b"
             and scores.shape == (n, g if candidates is None else k) and scores.size == summary["n_scored_pairs"]
             and scores.dtype.kind == "f" and bool(np.isfinite(scores).all()), "Invalid prediction or full-label array")
    positives = labels.sum(axis=1)
    _require(bool((positives > 0).all()) and positives.sum() == summary["n_reference_positive_pairs"],
             "Full positive references differ from the MF15 summary")
    if split == "validation":
        _require((n, g, int(positives.sum()), protein_sha) == (lock["n_proteins"], lock["n_go"],
                 lock["n_effective_positive_pairs"], lock["validation_protein_order_sha256"]), "Cohort differs from MF08")

    # Get the natural prefix from complete RAW scores and verify it against every restricted run.
    raw_prefix = None
    if candidates is None:
        columns = np.empty((n, k), dtype=np.int64)
        for start in range(0, n, cfg.runtime.scorer_batch_size):
            batch = slice(start, start + cfg.runtime.scorer_batch_size)
            columns[batch] = _top_columns(scores[batch], k)
        candidates = raw_go[columns]
        raw_prefix = np.take_along_axis(scores, columns, axis=1)
        _require(summary["candidate_order_sha256"] is None, "R0-full declares a restricted candidate order")
        scope_scores, scope_labels = scores, labels
    else:
        _require(candidates.shape == (n, k) and candidates.dtype.kind in "iu"
                 and hashlib.sha256(candidates.astype("<i8").tobytes()).hexdigest() == summary["candidate_order_sha256"],
                 "Candidate GO order SHA256 differs from the saved predictions")
        mapping = {go: column for column, go in enumerate(go_ids)}
        _require(bool(np.isin(candidates, raw_go).all()), "Candidate GO ID is outside the audited universe")
        columns = np.fromiter((mapping[int(go)] for go in candidates.flat), dtype=np.int64, count=n * k).reshape(n, k)
        order = np.argsort(columns, axis=1)
        ordered_columns = np.take_along_axis(columns, order, axis=1)
        _require(bool((np.diff(ordered_columns, axis=1) > 0).all()), "Duplicate candidate GO ID")
        scope_scores = np.take_along_axis(scores, order, axis=1)
        scope_labels = np.take_along_axis(labels, ordered_columns, axis=1)
        if name == _TOP:
            raw_prefix = scores

    with np.load(stats_path, allow_pickle=False) as data:
        _require(np.array_equal(data["protein_ids"], raw_pids)
                 and np.array_equal(data["thresholds"], _THRESHOLDS)
                 and np.array_equal(data["true_positives_total"], positives)
                 and np.array_equal(data["eligible"], positives > 0), "Bootstrap rows, grid or full denominator differ")
        counts = {key: data[key] for key in ("thresholds", "eligible", "true_positives_total", "true_positives", "predictions")}
        prob = metrics._to_probability(scope_scores, summary["score_kind"])
        tp, pred, _ = benchmark.mzsgo_threshold_counts(scope_labels, prob, _THRESHOLDS)
        _require(np.array_equal(tp, counts["true_positives"]) and np.array_equal(pred, counts["predictions"]),
                 "Bootstrap counts cannot be reproduced from the archived scores and references")
        result = metrics.benchmark_from_counts(counts)
        for key, values in result["curve"].items():
            _require(data[key].shape == values.shape and np.allclose(data[key], values, atol=1e-12, rtol=0),
                     f"Archived benchmark {key} differs from counts")

    recorded = summary["metrics"]
    for key in (_FMAX, _AUPR, "benchmark_best_threshold", "benchmark_max_recall"):
        _same_value(recorded[key], result[key], key)
    fixed = recorded["fixed_threshold"]
    indices = np.flatnonzero(_THRESHOLDS == fixed)
    _require(len(indices) == 1, "Fixed threshold is outside the audited grid")
    fixed_f = float(result["curve"]["f1"][indices[0]])
    _same_value(recorded[_FIXED], fixed_f, _FIXED)
    if name in (_FULL, _TOP):
        baseline = lock["r0_full"] if name == _FULL else selected
        _same_value(fixed, baseline["benchmark_best_threshold"], "Locked R0 threshold")
        if split == "validation":
            for key in (_FMAX, _AUPR, "benchmark_best_threshold"):
                _same_value(result[key], baseline[key], f"MF08 {key}")
    retrieval = metrics._retrieval(scope_scores, scope_labels, np.ones_like(scope_labels), positives,
                                   counts["eligible"], (k,), _THRESHOLDS)[k]
    for key, value in retrieval.items():
        _same_value(recorded["retrieval"][str(k)][key], value, key)
    recall = result["curve"]["recall"]
    recall_range = [float(recall.min()), float(recall.max())]
    _require(np.allclose(summary["pr_recall_range"], recall_range, rtol=0, atol=1e-12), "Saved PR recall interval differs")
    source_pairs = summary["n_source_reference_positive_pairs"]
    _require(type(source_pairs) is int and source_pairs >= positives.sum()
             and (split != "general" or source_pairs == positives.sum()), "Invalid source reference count")
    cost = {key: summary["cost"].get(key) for key in _COSTS}
    _require(summary["cost"]["shared_extraction_included"] is False
             and all(value is None or (type(value) in (int, float) and math.isfinite(value) and value >= 0)
                     for value in cost.values()), "Invalid MF15 evaluation cost")
    return _RunResult(protein_ids, go_ids, labels, candidates, raw_prefix, counts, {
        "identity": identity, "summary_path": str(summary_path), "summary_sha256": _digest(summary_path),
        "files": summary["files"], "candidate_order_sha256": summary["candidate_order_sha256"],
        "n_source_reference_positive_pairs": source_pairs, "n_reference_positive_pairs": int(positives.sum()),
        "pr_recall_range": recall_range, "best_threshold": result["benchmark_best_threshold"], "fixed_threshold": fixed,
        "metrics": {_FMAX: result[_FMAX], _AUPR: result[_AUPR], _FIXED: fixed_f, **retrieval}, "evaluation_cost": cost,
    })


def _pair(first: _RunResult, other: _RunResult) -> None:
    _require(first.protein_ids == other.protein_ids and first.go_ids == other.go_ids
             and np.array_equal(first.labels, other.labels)
             and first.record["n_source_reference_positive_pairs"] == other.record["n_source_reference_positive_pairs"],
             "Runs differ in protein order, GO order or full references")
    _require(np.array_equal(first.candidate_ids, other.candidate_ids), "Runs differ in ordered natural Top-K candidates")
    if first.raw_prefix is not None and other.raw_prefix is not None:
        _require(np.array_equal(first.raw_prefix, other.raw_prefix), "R0 RAW prefix scores differ")


def _fmax_terms(counts: dict) -> np.ndarray:
    """Build additive protein contributions for each benchmark threshold."""
    tp, pred = counts["true_positives"], counts["predictions"]
    eligible = counts["eligible"][:, None]
    has_pred = (pred > 0) & eligible
    precision = np.divide(tp, pred, out=np.zeros(tp.shape), where=has_pred)
    recall = np.divide(tp, counts["true_positives_total"][:, None], out=np.zeros(tp.shape), where=eligible)
    return np.concatenate((precision, has_pred, recall), axis=1)


def _fmax_samples(samples: np.ndarray, terms: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    precision_sum, predicted_proteins, recall_sum = np.split(np.dot(samples, terms), 3, axis=1)
    eligible_proteins = np.dot(samples, eligible)[:, None]
    precision = np.divide(precision_sum, predicted_proteins, out=np.zeros_like(precision_sum), where=predicted_proteins > 0)
    recall = np.divide(recall_sum, eligible_proteins, out=np.zeros_like(recall_sum), where=eligible_proteins > 0)
    return np.divide(2 * precision * recall, precision + recall,
                     out=np.zeros_like(recall), where=(precision + recall) > 0).max(axis=1)


def _bootstrap(cfg: Config, runs: dict, pairs: set[tuple]) -> dict:
    """Draw shared indices once per replicate and preserve repeated proteins as multiplicities."""
    if not pairs:
        return {}
    keys = set().union(*pairs)
    terms = {key: _fmax_terms(runs[key].counts) for key in keys}
    eligible = next(iter(runs.values())).counts["eligible"].astype(np.float64)
    n = len(eligible)
    rng = np.random.default_rng(cfg.bootstrap.seed)
    results = {key: np.empty(cfg.bootstrap.repeats) for key in keys}
    for start in range(0, cfg.bootstrap.repeats, 64):
        stop = min(start + 64, cfg.bootstrap.repeats)
        indices = rng.integers(0, n, size=(stop - start, n))
        weights = np.array([np.bincount(row, minlength=n) for row in indices], dtype=np.float64)
        for key, contributions in terms.items():
            results[key][start:stop] = _fmax_samples(weights, contributions, eligible)
    return results


def _interval(values: np.ndarray, confidence: float) -> list[float]:
    tail = (1 - confidence) / 2
    return np.quantile(values, [tail, 1 - tail]).tolist()


def _delta(left: _RunResult, right: _RunResult, left_name: str, right_name: str) -> dict:
    # A full-universe area uses a different prediction scope. Keep it in the absolute table.
    common_pr = (left_name != _FULL and right_name != _FULL
                 and left.record["pr_recall_range"] == right.record["pr_recall_range"])
    a, b = left.record["metrics"], right.record["metrics"]
    return {key: a[key] - b[key] if key != _AUPR or common_pr else None for key in (_FMAX, _AUPR, _AP, _FIXED)}


def compare_runs(cfg: Config, split: Split = "validation", *, window_variant: Variant | None = None,
                 seed: int | None = None) -> dict:
    """Reproduce paired contrasts from the MF08 lock and exported MF15 evaluation files."""
    _require(split in ("validation", "general"), "Only validation and locked General comparisons are supported")
    _require(window_variant is None or (window_variant in WINDOW_VARIANTS and split == "validation"),
             "Window comparisons require a validation window experiment")
    _require(seed is None or (window_variant is not None and seed in cfg.sweep.seeds), "Invalid comparison seed")
    resolved = resolve_variant(replace(cfg, resume=None), "R0")
    seeds = (seed if seed is not None else cfg.sweep.screening_seed,) if window_variant else cfg.sweep.seeds
    models = ("RA", window_variant) if window_variant else _MODELS
    comparisons = ((window_variant, "RA"),) if window_variant else _CONTRASTS
    ra_only = False
    if window_variant == WINDOW_ATTENTION:
        from src.reranking.checkpoints import window_reference, window_reference_path

        attention = replace(cfg, variant=window_variant, resume=None)
        if window_reference_path(attention, seeds[0]).is_file():
            ra_only = window_reference(attention, seeds[0])["ra_k3_control"] == {"status": "skipped"}
        if not ra_only:
            models = ("RA", "RA-K3", WINDOW_ATTENTION)
            comparisons = ((WINDOW_ATTENTION, "RA-K3"), (WINDOW_ATTENTION, "RA"))
    baseline_seed = cfg.sweep.screening_seed
    root = cfg.output.directory / cfg.output.run_id
    lock_path = root / "budget_lock.json"
    lock, selected, lock_sha = _lock(cfg, lock_path, resolved.candidate_cache_id)
    runs, missing = {}, []
    token_id = None
    anchor = None
    for name in models:
        variant = "R0" if name in (_FULL, _TOP) else name
        for seed in (baseline_seed,) if variant == "R0" else seeds:
            base = root / variant / f"seed_{seed}" / "evaluation" / split
            directory = base / name
            if not base.exists():
                missing.append({"model": name, "seed": seed, "path": str(directory)})
                continue
            try:
                run = _load_run(directory, name, seed, split, cfg, lock, selected, lock_sha)
                if anchor is not None:
                    _pair(anchor, run)
                if variant != "R0":
                    observed = run.record["identity"]["token_cache_id"]
                    _require(token_id is None or token_id == observed, "Learned runs use different MF09 token caches")
                    token_id = observed
            except (OSError, ValueError, KeyError, TypeError) as error:
                raise ValueError(f"Cannot compare {name}, seed {seed}, {directory}: {error}") from error
            if anchor is None:
                anchor = run
            runs[name, seed] = replace(run, protein_ids=anchor.protein_ids, go_ids=anchor.go_ids,
                                       labels=anchor.labels, candidate_ids=anchor.candidate_ids, raw_prefix=None)

    def key(name, seed):
        return name, baseline_seed if name in (_FULL, _TOP) else seed

    pairs = {(key(left, seed), key(right, seed)) for left, right in comparisons for seed in seeds
             if key(left, seed) in runs and key(right, seed) in runs}
    boot = _bootstrap(cfg, runs, pairs)
    per_seed, contrasts = [], []
    for left, right in comparisons:
        contrast = f"{left} - {right}"
        contrast_seeds = (baseline_seed,) if (left, right) == (_TOP, _FULL) else seeds
        differences, samples = [], []
        for seed in contrast_seeds:
            a, b = key(left, seed), key(right, seed)
            available = (a, b) in pairs
            delta = _delta(runs[a], runs[b], left, right) if available else dict.fromkeys((_FMAX, _AUPR, _AP, _FIXED))
            ci = None
            if available:
                values = boot[a] - boot[b]
                samples.append(values)
                differences.append(delta)
                ci = _interval(values, cfg.bootstrap.confidence)
            per_seed.append({"contrast": contrast, "seed": seed, "delta": delta, "paired_fmax_ci": ci})
        fmax = [delta[_FMAX] for delta in differences]
        means = {metric: float(np.mean([delta[metric] for delta in differences]))
                 if differences and all(delta[metric] is not None for delta in differences) else None
                 for metric in (_FMAX, _AUPR, _AP, _FIXED)}
        contrasts.append({"contrast": contrast, "observed_seeds": len(fmax), "expected_seeds": len(contrast_seeds),
                          "mean_delta": means, "fmax_seed_sd": float(np.std(fmax, ddof=1)) if len(fmax) > 1 else None,
                          "fmax_seed_range": [min(fmax), max(fmax)] if fmax else None,
                          "paired_mean_fmax_ci": _interval(np.mean(samples, axis=0), cfg.bootstrap.confidence) if samples else None})

    primary = contrasts[0]
    practical = cfg.decision.practical_fmax_difference
    if split == "general":
        decision = {"status": "descriptive_only", "comment": "General results are reported for held-out evaluation."}
    elif missing:
        decision = {"status": "pending", "comment": "The validation decision awaits all configured paired evaluations."}
    elif ra_only:
        decision = {"status": "descriptive_only", "comment": "RA-only pilot. The RA-K3 control was skipped, so the contrast includes both window count and aggregation."}
    elif window_variant == WINDOW_ATTENTION:
        positive = all(_meets(row["mean_delta"][_FMAX], practical) and row["paired_mean_fmax_ci"][0] > 0
                       for row in contrasts)
        decision = {"status": "positive_pilot_signal" if positive else "inconclusive",
                    "comment": ("Both matched validation gains meet the practical threshold with directional intervals."
                                if positive else "The single-seed validation evidence is inconclusive.")}
    elif window_variant:
        decision = {"status": "descriptive_only", "comment": "This comparison uses one matched validation seed."}
    else:
        delta, ci = primary["mean_delta"][_FMAX], primary["paired_mean_fmax_ci"]
        advantage = "RB" if _meets(delta, practical) and ci[0] > 0 else "RA" if _meets(-delta, practical) and ci[1] < 0 else None
        decision = {"status": "practical_advantage" if advantage else "inconclusive", "favored_variant": advantage,
                    "comment": (f"{advantage} meets the practical validation Fmax difference with a directional interval."
                                if advantage else "Validation has no directional interval with a practical point difference.")}
    _require(_digest(lock_path) == lock_sha, "Budget lock changed during comparison")
    model_rows = [{"model": name, "seed": seed, "result": runs[name, seed].record if (name, seed) in runs else None}
                  for name in models for seed in ((baseline_seed,) if name in (_FULL, _TOP) else seeds)]
    return {"format": "mf-paired-comparison-v1", "split": split, "run_id": cfg.output.run_id, "k": lock["k"],
            "status": "incomplete" if missing else "complete", "seeds": list(seeds),
            "shared_r0_seed": None if window_variant else baseline_seed,
            "provenance": {"budget_lock": str(lock_path), "budget_sha256": lock_sha,
                           "metric_version": lock["metric_version"], "comparison_sha256": _digest(Path(__file__)),
                           "candidate_cache_id": lock["candidate_cache_id"], "token_cache_id": token_id,
                           "n_proteins": len(anchor.protein_ids) if anchor else None,
                           "n_go": len(anchor.go_ids) if anchor else None},
            "bootstrap": {"unit": "whole protein", "sampling": "shared with replacement across runs and seeds",
                          "seed": cfg.bootstrap.seed, "repeats": cfg.bootstrap.repeats, "confidence": cfg.bootstrap.confidence,
                          "interval": "percentile; aggregate uses each replicate's mean across available paired seeds"},
            "decision": {**decision, "primary_contrast": primary["contrast"], "practical_fmax_difference": practical},
            "models": model_rows, "missing": missing, "seed_deltas": per_seed, "contrasts": contrasts}


def _markdown(report: dict) -> str:
    def show(value):
        if value is None:
            return "NA"
        if isinstance(value, list):
            return "[" + ", ".join(show(item) for item in value) + "]"
        return f"{value:.6f}" if isinstance(value, float) else str(value)

    def table(headers, rows):
        return ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
                *("| " + " | ".join(map(show, row)) + " |" for row in rows)]

    k = report["k"]
    decision = report["decision"]
    total_gains = [row for row in report["contrasts"] if row["contrast"] in (f"RA - {_FULL}", f"RB - {_FULL}")]
    total_comment = " ".join(f"{row['contrast']} mean Fmax difference {show(row['mean_delta'][_FMAX])} "
                             f"({row['observed_seeds']}/{row['expected_seeds']} seeds)." for row in total_gains)
    models, costs = [], []
    for row in report["models"]:
        result = row["result"] or {}
        values, cost = result.get("metrics", {}), result.get("evaluation_cost", {})
        keys = (_FMAX, _AUPR, _AP, "recall_at_k", _FIXED)
        models.append((row["model"], row["seed"], *(values.get(key) for key in keys),
                       result.get("best_threshold"), result.get("fixed_threshold"), result.get("pr_recall_range")))
        costs.append((row["model"], row["seed"], *(cost.get(key) for key in _COSTS)))
    confidence = f"{report['bootstrap']['confidence']:.0%} paired CI"
    keys = (_FMAX, _AUPR, _AP, _FIXED)
    r0_seed = report["shared_r0_seed"]
    return "\n".join([
        f"# MF reranker comparison · {report['split']} · K={k}", "", f"**{report['status']}**. {decision['comment']}",
        f"Primary contrast {decision['primary_contrast']}. Practical Fmax difference {show(decision['practical_fmax_difference'])}.",
        total_comment,
        f"R0 artifacts use seed {r0_seed}." if r0_seed is not None else "", "",
        "## Evaluation", "", *table(("Model", "Seed", "Fmax", "PR AUPR", f"mAP@{k}", f"Recall@{k}", "Fixed F1",
                                   "Best threshold", "Fixed threshold", "PR recall range"), models), "",
        "## Paired seed differences", "", *table(("Contrast", "Seed", "ΔFmax", "ΔAUPR", "ΔmAP@K", "ΔFixed F1", confidence),
            ((row["contrast"], row["seed"], *(row["delta"][key] for key in keys), row["paired_fmax_ci"])
             for row in report["seed_deltas"])), "",
        "## Paired means and seed spread", "", *table(("Contrast", "Observed seeds", "Mean ΔFmax", "Mean ΔAUPR", "Mean ΔmAP@K",
                                                        "Mean ΔFixed F1", "ΔFmax seed SD", "ΔFmax seed range", confidence),
            ((row["contrast"], f"{row['observed_seeds']}/{row['expected_seeds']}", *(row["mean_delta"][key] for key in keys),
              row["fmax_seed_sd"], row["fmax_seed_range"], row["paired_mean_fmax_ci"]) for row in report["contrasts"])), "",
        "AUPR differences require the same K restriction and matching reachable PR intervals.",
        "Intervals use shared protein draws across seeds. Seed SD describes the spread of paired point differences.", "",
        "## Evaluation cost", "", *table(("Model", "Seed", "Setup s", "Metrics s", "Reranker s", "Total s", "s/protein",
                                            "Peak GPU bytes"), costs), "",
        "Evaluation timings exclude shared candidate extraction.", "",
    ])


def save_comparison(cfg: Config, report: dict) -> int:
    """Publish the comparison used by the standalone and experiment CLIs."""
    root = cfg.output.directory / cfg.output.run_id
    base = f"comparison.{report['split']}"
    if report["shared_r0_seed"] is None:
        base += f".{report['models'][-1]['model']}.seed_{report['seeds'][0]}"
    with _exclusive(root), tempfile.TemporaryDirectory(prefix=".stage-", dir=root) as tmp:
        json_path, md_path = (Path(tmp) / f"{base}.{extension}" for extension in ("json", "md"))
        _write_json(json_path, report)
        md_path.write_text(_markdown(report), encoding="utf-8")
        for path in (json_path, md_path):
            target = root / path.name
            path.replace(target)
            print(f"[SAVED] {target}")
    print(f"[MF17 {report['status'].upper()}] {report['decision']['comment']}")
    return 0 if report["status"] == "complete" else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--split", choices=("validation", "general"), default="validation")
    args = parser.parse_args()
    cfg = load_config(args.config)
    return save_comparison(cfg, compare_runs(cfg, args.split))


if __name__ == "__main__":
    raise SystemExit(main())
