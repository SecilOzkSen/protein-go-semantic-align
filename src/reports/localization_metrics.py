"""Exact window, protein and branch statistics for General localization."""

from collections import defaultdict
import math

import numpy as np

from src.reports.evaluate_general_region_localization import merge_intervals, window_responsibilities


THRESHOLDS = (25, 50, 75)


def reference_alternatives(records):
    """A source record defines one alternative. Keep its disjoint fragments."""
    by_record = defaultdict(list)
    for row in records:
        by_record[(row["evidence_type"], row["source"], row["record_id"])].append(row)
    unique, excluded = set(), []
    for key, items in by_record.items():
        spans = {(int(row["start"]), int(row["end"])) for row in items}
        lengths = {int(row["protein_length"]) for row in items}
        hashes = {row["sequence_sha256"] for row in items}
        types = {row["entry_type"] for row in items}
        if len(lengths) != 1 or len(hashes) != 1 or len(types) != 1:
            excluded.append((key, "conflicting_identity_in_reference_record"))
            continue
        singleton = {a == b for a, b in spans}
        if singleton == {True, False} and key[0] == "experimental_region":
            excluded.append((key, "mixed_residue_and_interval_reference_type_unspecified"))
            continue
        if singleton == {True} and types != {"domain"}:
            unique.add(("residues", tuple(sorted(spans))))
        else:
            unique.add(("interval", tuple(merge_intervals(items))))
    return sorted(unique), excluded


def overlap_fraction(window, alternative):
    start, end = window["start"], window["end"]
    kind, spans = alternative
    total = sum(b - a + 1 for a, b in spans)
    shared = sum(max(0, min(end, b) - max(start, a) + 1) for a, b in spans)
    denominator = total if kind == "residues" else min(window["valid_residue_count"], total)
    return shared / denominator


def evaluate_pair(capture, alternatives):
    windows = capture["windows"]
    if not alternatives or any(not 1 <= w["start"] <= w["end"] <= capture["protein_length"]
                               or w["valid_residue_count"] != w["end"] - w["start"] + 1
                               for w in windows):
        raise ValueError("Missing references or incompatible real-window coordinates")
    mass = window_responsibilities(capture)
    selected = choose_window(windows, mass)
    scores = [max(overlap_fraction(window, alternative) for alternative in alternatives) for window in windows]
    size = windows[selected]["valid_residue_count"]
    eligible = [score for window, score in zip(windows, scores) if window["valid_residue_count"] == size]
    result = {
        "selected_window_start": windows[selected]["start"], "selected_window_end": windows[selected]["end"],
        "selected_window_length": size, "selected_window_weight": float(mass[selected]),
        "model_overlap": scores[selected], "random_expected_overlap": math.fsum(eligible) / len(eligible),
        "n_windows": len(windows), "n_random_windows": len(eligible), "single_random_option": len(eligible) == 1,
    }
    for threshold in THRESHOLDS:
        cut = threshold / 100
        result[f"model_hit_{threshold}"] = int(scores[selected] >= cut)
        result[f"random_hit_probability_{threshold}"] = sum(value >= cut for value in eligible) / len(eligible)
    return result


def choose_window(windows, mass):
    """Resolve exact weight ties by earliest start, then earliest end."""
    return min(range(len(windows)), key=lambda i: (-mass[i], windows[i]["start"], windows[i]["end"]))


def majority_probability(probabilities):
    """Exact Poisson-binomial tail for independent draws per GO."""
    probabilities = list(probabilities)
    if not probabilities:
        raise ValueError("A majority requires at least one GO")
    distribution = np.array([1.0])
    for p in probabilities:
        if not 0 <= p <= 1:
            raise ValueError("Invalid hit probability")
        distribution = np.pad(distribution * (1 - p), (0, 1)) + np.pad(distribution * p, (1, 0))
    return float(distribution[len(probabilities) // 2 + 1:].sum().clip(0, 1))


def protein_statistics(pairs):
    by_protein = defaultdict(list)
    for row in pairs:
        by_protein[(row["branch"], row["evidence_group"], row["protein_id"])].append(row)
    results = []
    for (branch, group, protein), rows in sorted(by_protein.items()):
        n = len({row["go_id"] for row in rows})
        if n != len(rows):
            raise ValueError(f"Duplicate GO pair in group: {branch}/{group}/{protein}")
        model = math.fsum(row["model_overlap"] for row in rows) / n
        random = math.fsum(row["random_expected_overlap"] for row in rows) / n
        for threshold in THRESHOLDS:
            hits = sum(row[f"model_hit_{threshold}"] for row in rows)
            majority = int(2 * hits > n)
            probability = majority_probability(row[f"random_hit_probability_{threshold}"] for row in rows)
            results.append({
                "branch": branch, "evidence_group": group, "protein_id": protein, "threshold": threshold,
                "n_go": n, "model_mean_overlap": model, "random_mean_overlap": random,
                "overlap_difference": model - random, "model_hits": hits, "model_hit_fraction": hits / n,
                "model_majority": majority, "random_majority_probability": probability,
                "majority_difference": majority - probability,
            })
    return results


def paired_intervals(values, rng, repeats):
    if not len(values):
        return [(None, None, None)] * values.shape[1]
    samples = np.empty((repeats, values.shape[1]))
    for offset in range(0, repeats, 64):
        stop = min(offset + 64, repeats)
        indices = rng.integers(len(values), size=(stop - offset, len(values)))
        samples[offset:stop] = values[indices].mean(axis=1)
    low, high = np.quantile(samples, (0.025, 0.975), axis=0)
    return list(zip(values.mean(axis=0).tolist(), low.tolist(), high.tolist()))


def summarize(proteins, coverage, branches, groups, seed, repeats):
    observations = defaultdict(list)
    for row in proteins:
        observations[(row["branch"], row["evidence_group"], row["threshold"])].append(row)
    results = []
    for branch_index, branch in enumerate(branches):
        for group_index, group in enumerate(groups):
            for threshold in THRESHOLDS:
                rows = observations[(branch, group, threshold)]
                names = ("model_majority", "random_majority_probability", "majority_difference", "overlap_difference")
                values = np.asarray([[r[key] for key in names] for r in rows]).reshape(-1, len(names))
                # Reuse the same protein draws across thresholds in a given analysis stratum.
                rng = np.random.default_rng(np.random.SeedSequence([seed, branch_index, group_index]))
                intervals = paired_intervals(values, rng, repeats)
                _, low, high = intervals[2]
                interpretation = ("NA" if low is None else "supported_superiority" if low > 0
                                  else "worse_than_random" if high < 0 else "uncertain")
                result = {
                    "branch": branch, "evidence_group": group, "threshold": threshold, "n_proteins": len(rows),
                    "n_pairs": sum(row["n_go"] for row in rows),
                    "n_general_proteins": coverage[branch]["n_general_proteins"],
                    "n_general_positive_pairs": coverage[branch]["n_general_positive_pairs"],
                    "interpretation": interpretation,
                    "ci_limitation": ("no_eligible_proteins" if not rows else "single_protein" if len(rows) == 1
                                      else "constant_paired_success_difference" if np.ptp(values[:, 2]) == 0 else ""),
                }
                for key, (mean, lo, hi) in zip(names, intervals):
                    result[f"{key}_pct"] = None if mean is None else 100 * mean
                    result[f"{key}_low_pct"] = None if lo is None else 100 * lo
                    result[f"{key}_high_pct"] = None if hi is None else 100 * hi
                results.append(result)
    return results
