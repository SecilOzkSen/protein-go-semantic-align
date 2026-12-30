"""Paired validation reports on the aligned matrices returned by the KG04 reader."""
from __future__ import annotations

import csv
import json
import platform
from pathlib import Path

import numpy as np

from src.evaluation.mzsgo_saved_retrieval import _order_hash, require, sha256_file
from src.reranking.metrics import benchmark_from_counts

PROTEIN_METRICS = ("protein_mAP_full", "recall_at_200", "AP_at_200", "benchmark_Fmax", "protein_PR_AUPR")
TERM = "macro_term_AP"
CONTRASTS = (("B", "A", "locality"), ("C", "B", "frequency_aware_InfoNCE"))


def frequency_masks(counts, bins):
    counts = np.asarray(counts)
    require(counts.ndim == 1 and counts.dtype.kind in "iu" and (counts > 0).all(), "Invalid train counts")
    masks = {name: (counts >= low) & (True if high is None else counts <= high)
             for name, (low, high) in bins.items()}
    require(np.all(np.sum(list(masks.values()), axis=0) == 1), "Frequency groups must partition K")
    return masks


def frequency_rows(scope, bins):
    """Assign each known term once, before reading any scores."""
    ids = np.asarray(scope["active_go_ids"])[scope["candidate_mask"]]
    counts = np.array([scope["train_counts"][go] for go in ids])
    positives = scope["labels"][:, scope["candidate_mask"]].sum(axis=0)
    names = np.empty(len(ids), dtype=object)
    for group, mask in frequency_masks(counts, bins).items():
        names[mask] = group
    meta = scope["metadata"]
    return [dict(scope=meta["scope"], branch=meta["branch"], seed=meta["seed"], go_id=f"GO:{go:07d}",
                 train_proteins=int(count), group=name, eval_positive_pairs=int(n))
            for go, count, name, n in zip(ids, counts, names, positives)]


def _validate_pairing(results):
    """KG04 already canonicalizes audited permutations. Never zip unaligned rows."""
    first = next(iter(results.values()))
    for result in results.values():
        for key in ("branch", "seed", "scope", "input_sha256", "validation_order_sha256",
                    "active_go_ids_sha256", "known_go_ids_sha256", "eval_batch_size"):
            require(result["metadata"][key] == first["metadata"][key], f"Unmatched inputs: {key}")
        for key in ("protein_ids", "go_ids", "labels", "term_ap_mask", "train_counts"):
            require(np.array_equal(result[key], first[key]), f"Unmatched validation {key}")
        for key, digest in (("protein_ids", "eligible_order_sha256"), ("go_ids", "known_go_ids_sha256")):
            ids = result[key].tolist()
            require(len(ids) == len(set(ids)) and _order_hash(ids) == result["metadata"][digest],
                    f"Invalid aligned {key}")
    return first


def _protein_draw(result, rows):
    values = {k: v[rows].mean() for k, v in result["per_protein"].items()}
    curve = benchmark_from_counts(result["bootstrap_counts"], rows)
    values.update(benchmark_Fmax=curve["benchmark_protein_fmax"],
                  protein_PR_AUPR=curve["benchmark_protein_pr_trapezoidal_aupr"])
    return [values[key] for key in PROTEIN_METRICS]


def _weighted_ap(labels, scores, weights):
    """One positive term, many protein-weight vectors. Only positive tie blocks add recall."""
    weights = np.asarray(weights, dtype=np.float64)
    order = np.argsort(-scores, kind="stable")
    positives = np.flatnonzero(labels[order])
    require(len(positives) > 0, "Term AP needs a fixed positive term")
    ranks = -scores[order]
    block_starts = np.r_[0, np.flatnonzero(np.diff(ranks[positives])) + 1]
    ends = np.searchsorted(ranks, ranks[positives[block_starts]], side="right")
    by_block = np.add.reduceat(weights[order[positives]], block_starts, axis=0)
    tp = by_block.cumsum(axis=0)
    # Sum disjoint rank intervals instead of materializing every prefix per replicate.
    predicted = np.add.reduceat(weights[order[:ends[-1]]], np.r_[0, ends[:-1]], axis=0).cumsum(axis=0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    return np.divide((by_block * precision).sum(axis=0), tp[-1],
                     out=np.full(len(tp[-1]), np.nan), where=tp[-1] > 0)


def _term_draws(result, groups, weights):
    values = {}
    for name, mask in groups.items():
        if name == "all":
            continue
        terms = np.flatnonzero(mask & result["term_ap_mask"])
        if len(terms):
            total = np.zeros(weights.shape[1])
            for j in terms:
                total += _weighted_ap(result["labels"][:, j], result["scores_raw"][:, j], weights)
            values[name] = total / len(terms)
    if values:
        n_terms = int(result["term_ap_mask"].sum())
        values["all"] = sum(v * np.count_nonzero(groups[k] & result["term_ap_mask"])
                            for k, v in values.items()) / n_terms
        require(np.isclose(values["all"][0], result["metrics"][TERM], atol=1e-12, rtol=0),
                "Unit-weight macro AP disagrees with KG04")
    return values


def _contrast(target, baseline, metric, method):
    if target is None or baseline is None:
        return dict(metric=metric, delta=None, method=method, replicates=0, ci_low=None, ci_high=None,
                    status="empty_denominator")
    delta = target - baseline
    draws = delta[1:]
    status, bounds = "ok", (None, None)
    if not len(draws):
        status = "fewer_than_two_proteins"
    elif not np.isfinite(draws).all():
        status = "invalid_replicate_no_CI"
    else:
        bounds = np.quantile(draws, [.025, .975], method="linear")
    return dict(metric=metric, delta=delta[0], method=method, replicates=len(draws),
                ci_low=bounds[0], ci_high=bounds[1], status=status)


def compare(results, bins, bootstrap):
    """Group one branch and training seed. Share every draw across all model contrasts."""
    reference = _validate_pairing(results)
    meta = reference["metadata"]
    base = dict(branch=meta["branch"], seed=meta["seed"], scope=meta["scope"])
    pairs = [(a, b, effect) for a, b, effect in CONTRASTS if a in results and b in results]
    n = len(reference["protein_ids"])
    repetitions = bootstrap["replicates"] if pairs and n >= 2 else 0

    def generator(method):
        entropy = [bootstrap["seed"], bootstrap["branch_index"][base["branch"]], method]
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))

    protein = {}
    for model, result in results.items():
        if n:
            protein[model] = np.empty((repetitions + 1, len(PROTEIN_METRICS)))
            protein[model][0] = [result["metrics"][key] for key in PROTEIN_METRICS]
    rng = generator(0)
    for i in range(1, repetitions + 1):
        indices = rng.integers(n, size=n)
        for model, result in results.items():
            protein[model][i] = _protein_draw(result, indices)

    groups = {"all": np.ones(len(reference["go_ids"]), bool), **frequency_masks(reference["train_counts"], bins)}
    weights = np.ones((n, repetitions + 1), dtype=np.float64)
    if repetitions:
        weights[:, 1:] = generator(1).exponential(size=(repetitions, n)).T
    term = {model: _term_draws(result, groups, weights) for model, result in results.items()}
    scores, frequencies, differences = [], [], []
    for group, mask in groups.items():
        labels = reference["labels"][:, mask]
        unit = dict(**base, group=group, candidate_go=int(mask.sum()), positive_go=int(labels.any(0).sum()),
                    eval_proteins=int(labels.any(1).sum()), eval_positive_pairs=int(labels.sum()),
                    eligible_proteins=n, excluded_proteins=meta["n_zero_known_positives"],
                    excluded_pairs=meta["n_val_filtered_positive_pairs"])
        for model, result in results.items():
            row = dict(**unit, model=model, checkpoint_sha256=result["metadata"]["checkpoint_sha256"])
            if group == "all":
                scores.append({**row, **{k: (result["metrics"] or {}).get(k) for k in (*PROTEIN_METRICS, TERM)}})
            else:
                estimates = term[model].get(group)
                frequencies.append({**row, TERM: estimates[0] if estimates is not None else None})
        for a, b, effect in pairs:
            pair = dict(**unit, contrast=f"{a}-{b}", effect=effect)
            if group == "all":
                for j, key in enumerate(PROTEIN_METRICS):
                    stats = _contrast(protein[a][:, j] if n else None, protein[b][:, j] if n else None,
                                      key, "paired_protein")
                    differences.append({**pair, **stats})
            differences.append({**pair, **_contrast(term[a].get(group), term[b].get(group),
                                                      TERM, "paired_Exp(1)_multiplier")})
    return scores, frequencies, differences


def write_tables(directory, tables, metadata):
    """Publish a new immutable set. A failed write leaves no completion manifest."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for filename, rows in tables.items():
        path = directory / filename
        with path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            for row in rows:
                writer.writerow({k: "NA" if v is None else v for k, v in row.items()})
        hashes[filename] = sha256_file(path)
    record = dict(**metadata, files=hashes, python=platform.python_version(), numpy=np.__version__,
                  reporting_sha256=sha256_file(Path(__file__)), complete=True)
    with (directory / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
    print(f"[SAVED] {directory} {hashes}", flush=True)
