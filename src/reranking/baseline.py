"""Select and publish a shared MF reranking budget from validation RAW scores."""

from __future__ import annotations

import argparse
from itertools import chain
import math
from pathlib import Path

import numpy as np

from src.mzsgo_fa_benchmark import evaluate_mzsgo_generic
from src.reranking import metrics
from src.reranking.candidates import (
    BUDGET_LOCK_FORMAT,
    _atomic_json,
    _budget_rule,
    _cache_id,
    _cache_path,
    _exclusive,
    load_candidates,
)
from src.reranking.config import Config, load_config
from src.reranking.protocol import _digest, _read_json, _require


def _validation_inputs(cfg: Config, manifest: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k = cfg.sweep.ks[-1]
    shards = load_candidates(cfg, "validation", k=k, include_targets=True, audit_general=False)
    first = next(shards, None)
    _require(first is not None, "Validation cache has no shards")
    go_order = first.go_order
    columns = {go: index for index, go in enumerate(go_order)}
    n_proteins, n_go = manifest["identity"]["n_proteins"], len(go_order)
    raw = np.empty((n_proteins, n_go), dtype=np.float32)
    labels = np.zeros((n_proteins, n_go), dtype=bool)
    top_columns = np.empty((n_proteins, k), dtype=np.int64)

    offset = 0
    for shard in chain((first,), shards):
        _require(shard.split == "validation" and shard.go_order == go_order and shard.targets is not None,
                 "Expected validation-only scores and effective targets in the audited GO order")
        end = offset + len(shard.protein_ids)
        _require(end <= n_proteins, "Validation cache exceeds its declared protein count")
        raw[offset:end] = shard.raw_scores
        top_columns[offset:end] = [[columns[go] for go in row] for row in shard.candidates["go_ids"]]
        for index, pid in enumerate(shard.protein_ids, offset):
            labels[index, [columns[go] for go in shard.targets[pid]["effective"]]] = True
        offset = end
    _require(offset == n_proteins and bool(labels.any(axis=1).all()),
             "Validation cache has missing protein rows or empty effective references")
    return raw, labels, top_columns


def _summarize(raw: np.ndarray, labels: np.ndarray, mask: np.ndarray | None, retrieval_k: int) -> dict:
    # Only the swept threshold is used for selection. Zero is the grid's coverage endpoint.
    result = metrics.evaluate_scores(raw, labels, mask, score_kind="raw", fixed_threshold=0.0, ks=(retrieval_k,))
    retrieval = result["retrieval"][retrieval_k]
    keys = ("benchmark_protein_fmax", "benchmark_best_threshold", "benchmark_precision_at_best",
            "benchmark_recall_at_best", "benchmark_protein_pr_trapezoidal_aupr")
    return {
        **{key: result[key] for key in keys},
        "retrieval_recall": retrieval["recall_at_k"],
        "benchmark_oracle_f": retrieval["benchmark_oracle_f_at_k"],
    }


def _meets(value: float, limit: float) -> bool:
    # Allow floating-point roundoff at an exactly inclusive boundary.
    return value >= limit or math.isclose(value, limit, rel_tol=0.0, abs_tol=4 * math.ulp(1.0))


def _validation_results(cfg: Config, raw: np.ndarray, labels: np.ndarray, top_columns: np.ndarray) -> dict:
    full = _summarize(raw, labels, None, raw.shape[1])
    full_f = full["benchmark_protein_fmax"]
    mask = np.zeros_like(labels)
    rows = np.arange(len(labels))[:, None]
    previous_k = 0
    budgets = []
    for k in cfg.sweep.ks:
        mask[rows, top_columns[:, previous_k:k]] = True
        row = _summarize(raw, labels, mask, k)
        restricted_f = row["benchmark_protein_fmax"]
        gap = row["benchmark_oracle_f"] - max(full_f, restricted_f)
        recall_pass = _meets(row["retrieval_recall"], cfg.decision.minimum_validation_recall)
        gap_pass = _meets(gap, cfg.decision.minimum_oracle_fmax_gap)
        budgets.append({
            "k": k, **row, "clipping_fmax_loss": full_f - restricted_f, "oracle_fmax_gap": gap,
            "recall_pass": recall_pass, "oracle_gap_pass": gap_pass, "passed": recall_pass and gap_pass,
        })
        previous_k = k

    chosen = next((row["k"] for row in budgets if row["passed"]), None)
    return {
        "status": "selected" if chosen is not None else "stopped",
        "k": chosen,
        "reason": (f"K={chosen} is the smallest budget meeting both validation limits."
                   if chosen is not None else "No candidate budget met both validation limits."),
        "r0_full": full,
        "r0_at_k": budgets,
    }


def select_budget(cfg: Config) -> dict:
    """Evaluate the completed validation cache and atomically publish its decision."""
    directory = _cache_path(cfg, "validation")
    manifest_path, complete_path = directory / "manifest.json", directory / "complete.json"
    _require(complete_path.is_file(), f"Completed MF06 validation cache required: {complete_path}")
    manifest_sha, complete_sha = _digest(manifest_path), _digest(complete_path)
    manifest = _read_json(manifest_path)
    _require(manifest["split"] == "validation", "A budget may only be selected from the validation cache")
    raw, labels, top_columns = _validation_inputs(cfg, manifest)
    identity = manifest["identity"]
    report = {
        "format": BUDGET_LOCK_FORMAT,
        "split": "validation",
        "validation_split_sha256": cfg.split.validation_ids_sha256,
        "validation_protein_order_sha256": identity["source_protein_order_sha256"],
        "validation_go_order_sha256": identity["go_order_sha256"],
        "candidate_cache_id": _cache_id(cfg),
        "validation_manifest_sha256": manifest_sha,
        "validation_complete_sha256": complete_sha,
        "selection_source_sha256": identity["selection_source_sha256"],
        "checkpoint_sha256": identity["checkpoint_sha256"],
        "validation_bank_sha256": identity["bank_sha256"],
        "n_proteins": raw.shape[0],
        "n_go": raw.shape[1],
        "n_effective_positive_pairs": int(labels.sum()),
        "decision": _budget_rule(cfg),
        "metric_version": {
            "protocol": "mzsgo-general-raw-protein-101-thresholds",
            "reranking_metrics_sha256": _digest(Path(metrics.__file__)),
            "benchmark_metrics_sha256": _digest(Path(evaluate_mzsgo_generic.__file__)),
            "numpy": np.__version__,
        },
        **_validation_results(cfg, raw, labels, top_columns),
    }
    _require((_digest(manifest_path), _digest(complete_path)) == (manifest_sha, complete_sha),
             "Validation cache identity changed during budget selection")
    path = cfg.output.directory / cfg.output.run_id / "budget_lock.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with _exclusive(path.parent):
        if path.exists():
            _require(_read_json(path) == report, f"Existing validation budget record differs: {path}")
        else:
            _atomic_json(path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    cfg = load_config(parser.parse_args().config)
    report = select_budget(cfg)
    columns = {
        "retrieval_recall": "retrieval_recall",
        "oracle_f": "benchmark_oracle_f",
        "fmax": "benchmark_protein_fmax",
        "pr_aupr": "benchmark_protein_pr_trapezoidal_aupr",
        "threshold": "benchmark_best_threshold",
        "clipping_fmax_loss": "clipping_fmax_loss",
        "oracle_gap": "oracle_fmax_gap",
    }
    rows = [("R0-full", report["r0_full"])]
    rows.extend((f"R0@{row['k']}", row) for row in report["r0_at_k"])
    print("baseline", *columns, "passed", sep="\t")
    for name, row in rows:
        values = [f"{row[key]:.9f}" if key in row else "" for key in columns.values()]
        print(name, *values, row.get("passed", ""), sep="\t")
    print(f"[MF08 {report['status'].upper()}] {report['reason']}")
    print(f"[SAVED] {cfg.output.directory / cfg.output.run_id / 'budget_lock.json'}")
    return 0 if report["status"] == "selected" else 2


if __name__ == "__main__":
    raise SystemExit(main())
