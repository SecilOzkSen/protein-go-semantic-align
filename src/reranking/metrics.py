"""Shared MF reranking metrics on the MZSGO General RAW threshold protocol."""

from __future__ import annotations

from numbers import Integral
from typing import Literal, Sequence

import numpy as np

from src.mzsgo_fa_benchmark.evaluate_mzsgo_generic import (
    mzsgo_curve_from_counts,
    mzsgo_curve_summary,
    mzsgo_threshold_counts,
)


ScoreKind = Literal["raw", "logit", "probability"]


def _to_probability(scores: np.ndarray, score_kind: ScoreKind) -> np.ndarray:
    if score_kind == "raw":
        raw = scores.astype(np.float32, copy=False)
        return np.clip((raw + np.float32(1)) / np.float32(2), 0, 1)
    if score_kind == "logit":
        logits = scores.astype(np.float64, copy=False)
        magnitude = np.exp(-np.abs(logits))
        return np.where(logits >= 0, 1 / (1 + magnitude), magnitude / (1 + magnitude))
    if score_kind == "probability":
        if not ((scores >= 0) & (scores <= 1)).all():
            raise ValueError("Probability scores must lie in [0,1]")
        return scores
    raise ValueError(f"Unknown score kind: {score_kind}")


def benchmark_from_counts(counts: dict, protein_indices: np.ndarray | None = None) -> dict:
    """Recompute the benchmark by resampling whole protein rows with replacement."""
    rows = slice(None) if protein_indices is None else protein_indices
    thresholds = counts["thresholds"]
    eligible = counts["eligible"][rows]
    p, r, f = mzsgo_curve_from_counts(counts["true_positives"][rows], counts["predictions"][rows],
                                      counts["true_positives_total"][rows], eligible)
    result = mzsgo_curve_summary(thresholds, p, r, f)
    return {
        "benchmark_protein_fmax": result["Fmax"],
        "benchmark_best_threshold": result["threshold"],
        "benchmark_precision_at_best": result["precision"],
        "benchmark_recall_at_best": result["recall"],
        "benchmark_protein_pr_trapezoidal_aupr": result["AUPR"],
        "benchmark_max_recall": float(r.max()),
        "benchmark_eligible_proteins": int(eligible.sum()),
        "curve": {"thresholds": thresholds, "precision": p, "recall": r, "f1": f},
    }


def _retrieval(scores, labels, allowed, total, eligible, ks, thresholds) -> dict:
    hits = {k: np.zeros(len(labels), dtype=np.int64) for k in ks}
    ap = {k: np.zeros(len(labels), dtype=np.float64) for k in ks}
    for row in np.flatnonzero(eligible):
        columns = np.flatnonzero(allowed[row])
        order = columns[np.argsort(-scores[row, columns], kind="stable")[:ks[-1]]]
        ranks = np.flatnonzero(labels[row, order]) + 1
        for k in ks:
            n_hits = int(np.searchsorted(ranks, k, side="right"))
            hits[k][row] = n_hits
            ap[k][row] = np.sum(np.arange(1, n_hits + 1) / ranks[:n_hits]) / total[row]
    result = {}
    for k in ks:
        # The oracle assigns score one to retrieved positives only. Its mask
        # excludes every other label, so TP and predictions equal hits at all thresholds.
        oracle_counts = np.broadcast_to(hits[k][:, None], (len(labels), len(thresholds)))
        oracle = benchmark_from_counts({
            "thresholds": thresholds, "eligible": eligible,
            "true_positives": oracle_counts, "predictions": oracle_counts,
            "true_positives_total": total,
        })
        result[k] = {
            "recall_at_k": float(np.mean(hits[k][eligible] / total[eligible])) if eligible.any() else 0.0,
            "protein_mean_truncated_ap_at_k": float(ap[k][eligible].mean()) if eligible.any() else 0.0,
            "benchmark_oracle_f_at_k": oracle["benchmark_protein_fmax"],
        }
    return result


def evaluate_scores(
    scores: np.ndarray,
    labels: np.ndarray,
    candidate_mask: np.ndarray | None = None,
    *,
    score_kind: ScoreKind,
    fixed_threshold: float,
    ks: Sequence[int] | None = None,
) -> dict:
    """Evaluate aligned full-universe [protein, GO] arrays without propagation.

    Use raw B3-FA scores, reranker logits, or already converted probabilities.
    The mask limits predictions and ranked candidates; full labels define
    eligibility and recall. Ranking uses the supplied scores with stable GO
    order for ties. Retrieval budgets default to the largest allowed row size.
    Bootstrap TP and prediction counts are indexed by protein, then threshold.
    """
    scores, labels = np.asarray(scores), np.asarray(labels)
    if labels.ndim != 2 or scores.shape != labels.shape or min(labels.shape) < 1:
        raise ValueError("Expected matching nonempty [protein, GO] score and label arrays")
    if scores.dtype.kind not in "fiu" or not np.isfinite(scores).all() or not np.isin(labels, (0, 1)).all():
        raise ValueError("Expected finite real scores and binary labels")
    if isinstance(fixed_threshold, (bool, np.bool_)) or not 0 <= fixed_threshold <= 1:
        raise ValueError("Fixed threshold must lie in [0,1]")
    y = labels.astype(bool, copy=False)
    if candidate_mask is None:
        allowed = np.ones_like(y)
    else:
        allowed = np.asarray(candidate_mask)
        if allowed.shape != y.shape or allowed.dtype.kind != "b":
            raise ValueError("Candidate mask must be a boolean array aligned with full labels")
    if ks is None:
        maximum = int(allowed.sum(axis=1).max())
        ks = (maximum,) if maximum else ()
    else:
        ks = tuple(ks)
        if (any(isinstance(k, (bool, np.bool_)) or not isinstance(k, Integral) or not 1 <= k <= y.shape[1]
                for k in ks) or len(set(ks)) != len(ks)):
            raise ValueError("Retrieval K values must be unique integers in the GO universe")
        ks = tuple(sorted(map(int, ks)))

    scores01 = _to_probability(scores, score_kind)
    thresholds = np.linspace(0, 1, 101)
    tp, predictions, positives = mzsgo_threshold_counts(y, scores01, thresholds, allowed)
    eligible = positives > 0
    counts = {"thresholds": thresholds, "true_positives": tp, "predictions": predictions,
              "true_positives_total": positives, "eligible": eligible}
    result = benchmark_from_counts(counts)
    fixed_tp, fixed_pred, _ = mzsgo_threshold_counts(y, scores01, (np.float64(fixed_threshold),), allowed)
    p, r, f = mzsgo_curve_from_counts(fixed_tp, fixed_pred, positives, eligible)
    result.update({
        "score_kind": score_kind,
        "true_path_applied": False,
        "fixed_threshold": float(fixed_threshold),
        "benchmark_precision_at_fixed": float(p[0]),
        "benchmark_recall_at_fixed": float(r[0]),
        "benchmark_f1_at_fixed": float(f[0]),
        "candidate_coverage_recall": float(np.mean(tp[eligible, 0] / positives[eligible])) if eligible.any() else 0.0,
        "retrieval": _retrieval(scores.astype(np.float64, copy=False), y, allowed, positives,
                                eligible, ks, thresholds) if ks else {},
        "bootstrap_counts": counts,
    })
    return result
