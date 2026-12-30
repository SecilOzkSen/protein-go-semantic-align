#!/usr/bin/env python3
"""Evaluate audited RAW scores or prepare explicitly requested validation exports.

The --raw-dir path ranks the original General universe. The validation API derives
train-known candidates independently and uses the General linear adapter
only for the protein benchmark. Neither path applies true-path propagation.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from numbers import Integral
from pathlib import Path
import re
import sys

import numpy as np


VERSION = "1.0.0"
MANIFEST_FORMAT = "mzsgo_fa_general_eval_v1"
DEFAULT_KS = [1, 3, 5, 10, 50, 100, 200, 500, 1000]
REQUIRED_FILES = (
    "scores_raw.npy", "evaluation_data.npz", "protein_ids.json",
    "go_ids.json", "metrics.json",
)
TRAIN_FILE = "checkpoint_train_labels.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_ks(ks):
    require(isinstance(ks, (list, tuple)) and bool(ks), "ks must be a nonempty list of positive integers")
    require(all(isinstance(k, Integral) and not isinstance(k, (bool, np.bool_)) and k > 0 for k in ks),
            "Every K must be a positive integer")
    values = [int(k) for k in ks]
    require(len(values) == len(set(values)), "K values must be distinct")
    return values


def _validate_arrays(scores, labels):
    require(isinstance(scores, np.ndarray) and scores.ndim == 2 and scores.dtype.kind == "f",
            "Scores must be a floating [N,G] NumPy array")
    require(isinstance(labels, np.ndarray) and labels.shape == scores.shape and labels.dtype.kind in "biuf",
            "Labels must be a numeric binary [N,G] array matching scores")
    require(scores.shape[1] > 0, "Candidate universe must not be empty")
    for start in range(0, scores.shape[0], 64):
        require(bool(np.isfinite(scores[start:start + 64]).all()), "Scores contain NaN or infinity")
        block = labels[start:start + 64]
        require(bool(((block == 0) | (block == 1)).all()), "Labels must contain only 0 or 1")


def _ranked_rows(scores, labels):
    """Yield stable RAW rankings. The inverse rank buffer is reused across rows."""
    inverse = np.empty(scores.shape[1], dtype=np.int64)
    positions = np.arange(1, scores.shape[1] + 1, dtype=np.int64)
    for row in range(len(scores)):
        order = np.argsort(-scores[row], kind="stable")
        inverse[order] = positions
        yield row, order, inverse, np.flatnonzero(labels[row])


def compute_retrieval_metrics(scores, labels, *, ks, seen_mask=None):
    """Average per-protein target metrics without restricting ranking candidates.

    Empty target groups have null metrics. Stable score ties follow the original
    candidate-column order. K greater than G is effectively capped at G.
    """
    ks = validate_ks(ks)
    _validate_arrays(scores, labels)
    g = scores.shape[1]
    masks = {"all": np.ones(g, dtype=bool)}
    if seen_mask is not None:
        seen_mask = np.asarray(seen_mask)
        require(seen_mask.shape == (g,) and seen_mask.dtype.kind == "b",
                "seen_mask must be a boolean vector with one entry per GO candidate")
        masks.update(seen=seen_mask, unseen=~seen_mask)
    term_totals = labels.sum(axis=0, dtype=np.int64)
    term_hits = {k: np.zeros(g, dtype=np.int64) for k in ks}
    groups = {}
    for name, mask in masks.items():
        groups[name] = {
            "n_proteins": 0,
            "n_positive_pairs": int(term_totals[mask].sum()),
            "n_terms_with_positives": int(np.count_nonzero(term_totals[mask])),
            "n_target_candidates": int(mask.sum()),
            "mAP": 0.0, "MRR": 0.0,
            **{f"R@{k}": 0.0 for k in ks},
        }
    for _, _, inverse, positives in _ranked_rows(scores, labels):
        if positives.size == 0:
            continue
        for k in ks:
            hits = positives[inverse[positives] <= k]
            term_hits[k][hits] += 1
        for name, mask in masks.items():
            relevant = positives[mask[positives]]
            if relevant.size == 0:
                continue
            ranks = np.sort(inverse[relevant])
            m = ranks.size
            result = groups[name]
            result["n_proteins"] += 1
            result["mAP"] += float(np.mean(np.arange(1, m + 1, dtype=np.float64) / ranks))
            result["MRR"] += 1.0 / float(ranks[0])
            for k in ks:
                result[f"R@{k}"] += int(np.searchsorted(ranks, k, side="right")) / m
    for name, result in groups.items():
        count = result["n_proteins"]
        for key in ["mAP", "MRR"] + [f"R@{k}" for k in ks]:
            result[key] = result[key] / count if count else None
        supported = masks[name] & (term_totals > 0)
        for k in ks:
            result[f"macro_term_recall@{k}"] = (
                float(np.mean(term_hits[k][supported] / term_totals[supported]))
                if bool(supported.any()) else None
            )
    return groups


def _json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"Duplicate JSON key {key!r} in {path.name}")
            result[key] = value
        return result
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle, object_pairs_hook=unique)


def _fingerprint(path):
    stat = Path(path).stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def sha256_file(path):
    before = _fingerprint(path)
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    require(_fingerprint(path) == before, f"Input changed while hashing: {path}")
    return h.hexdigest()


def _ids(values, label, *, go=False):
    array = np.asarray(values)
    require(array.ndim == 1 and array.dtype.kind in "US", f"{label} must be a one-dimensional string array")
    result = [str(value) for value in array.astype(str)]
    require(result and all(v and v.strip() == v for v in result), f"Empty or whitespace-padded {label}")
    require(len(set(result)) == len(result), f"Duplicate {label}")
    if go:
        require(all(re.fullmatch(r"GO:[0-9]{7,}", v) and int(v[3:]) > 0 for v in result),
                f"{label} must use canonical GO:0000000 identifiers")
        require(all(v == f"GO:{int(v[3:]):07d}" for v in result),
                f"{label} has noncanonical GO padding; identifiers must match the exported GO format")
        require(len({int(v[3:]) for v in result}) == len(result), f"Duplicate numeric GO identifiers in {label}")
    return result


def _sha_string(value, label):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value),
            f"Missing or invalid SHA256 for {label}")
    return value


def _go_number(value):
    if isinstance(value, bytes):
        value = value.decode("ascii")
    match = re.fullmatch(r"(?:GO:)?([0-9]+)", str(value).strip(), re.IGNORECASE)
    require(match and int(match[1]) > 0, f"Invalid GO ID: {value!r}")
    return int(match[1])


def _go_order(values, label):
    require(not isinstance(values, (str, bytes)), f"Invalid {label}")
    ids = [_go_number(value) for value in values]
    require(len(ids) == len(set(ids)), f"Duplicate numeric GO ID in {label}")
    return ids


def _order_hash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def load_validation_scope(run_manifest, *, manifest_sha256, checkpoint_sha256, root=None, reference_scope=None):
    """Resolve the recorded training split without importing a trainer or loading weights.

    Use the pinned run and checkpoint hashes from the audited inventory.
    The checkpoint is an expected score identity, not a file opened here.
    """
    from src.mzsgo_fa_benchmark.fa_scoring import INPUT_CONFIG_KEYS, _input_path

    path = Path(run_manifest)
    fingerprints = {path: _fingerprint(path)}
    require(sha256_file(path) == _sha_string(manifest_sha256, "run manifest"), "Run manifest SHA256 mismatch")
    run = _json(path)
    cfg, data = run["config"], run["data"]
    branch = cfg["branch"]
    roots = {"MF": 3674, "BP": 8150, "CC": 5575}
    require(branch in roots and data["branch"] == branch, "Run branch mismatch")
    recorded = data["input_sha256"]
    files = {}
    for key in ("train_ids", "val_ids", "annotations", "candidate_ids", "temporal_ids"):
        source = _input_path({"cfg": cfg}, root or cfg["root"], INPUT_CONFIG_KEYS[key])
        fingerprints[source] = _fingerprint(source)
        require(sha256_file(source) == recorded[key], f"Training input SHA256 mismatch: {key}")
        files[key] = source

    def protein_order(key):
        lines = files[key].read_text(encoding="utf-8-sig").splitlines()
        return _ids([line.strip() for line in lines if line.strip()], key)

    def go_set(key):
        values = _json(files[key])
        if isinstance(values, dict):
            values = values.get("ids", values.get("go_ids", values.get("terms", values)))
        require(isinstance(values, (list, dict)), f"Invalid GO list: {key}")
        return set(_go_order(values, key))

    train, validation = protein_order("train_ids"), protein_order("val_ids")
    require(set(train).isdisjoint(validation), "Train and validation IDs overlap")
    candidates, temporal = go_set("candidate_ids"), go_set("temporal_ids")
    require(temporal <= candidates, "Reserved GO IDs outside candidate universe")
    active = sorted(candidates - temporal)
    require(active and _order_hash(active) == data["active_go_ids_sha256"], "Active GO order mismatch")
    index = {go: i for i, go in enumerate(active)}
    annotations = _json(files["annotations"])
    assert_unchanged({"fingerprints": fingerprints})
    require(isinstance(annotations, dict), "Expected a protein-to-GO mapping")
    duplicates = Counter()

    def positives(pid, split):
        values = annotations.get(pid)
        require(isinstance(values, list) and values, f"Missing or empty source annotation: {pid}")
        ids = {_go_number(value) for value in values}
        require(ids <= index.keys(), f"Annotation outside active GO universe: {pid}")
        duplicates[split] += len(values) - len(ids)
        return ids

    counts = Counter()
    for pid in train:
        counts.update(positives(pid, "train"))
    known = np.array([go in counts for go in active], dtype=bool)
    labels = np.zeros((len(validation), len(active)), dtype=bool)
    for row, pid in enumerate(validation):
        labels[row, [index[go] for go in positives(pid, "validation")]] = True
    n_source = int(labels.sum())
    labels &= known
    eligible = labels.any(axis=1)
    n_pairs = int(labels.sum())
    known_ids = [go for go in active if go in counts]
    sizes = dict(n_train_proteins=len(train), n_val_proteins=len(validation), n_active_go=len(active),
                 n_observed_train_go=len(known_ids), n_train_positive_pairs=sum(counts.values()),
                 n_val_source_positive_pairs=n_source, n_val_evaluated_positive_pairs=n_pairs,
                 n_val_filtered_positive_pairs=n_source - n_pairs)
    for key, expected in sizes.items():
        require(data[key] == expected, f"Run manifest count mismatch: {key}")
    identity = dict(split="validation", run_manifest_sha256=manifest_sha256,
                    checkpoint_sha256=_sha_string(checkpoint_sha256, "checkpoint"),
                    annotation_sha256=recorded["annotations"],
                    bank_sha256=_sha_string(recorded["frozen_bank"], "frozen bank"))
    architecture = run.get("architecture", {})
    metadata = {
        **identity, **sizes, "scope": "validation_train_known_go", "protocol": "KG03-v1",
        "branch": branch, "ablation_id": cfg["ablation_id"], "seed": cfg["seed"],
        "eval_batch_size": cfg.get("eval_batch_size"),
        "scorer_window": {key: architecture[key] for key in
                          ("window_length", "window_stride", "mil_tau", "go_chunk_size") if key in architecture},
        "window_layout": architecture.get("window_layout"),
        "training_source_sha256": run.get("source_sha256"),
        "input_sha256": {key: _sha_string(recorded[key], key) for key in (*files, "canonical_text", "frozen_bank")},
        "active_go_ids_sha256": data["active_go_ids_sha256"], "known_go_ids_sha256": _order_hash(known_ids),
        "validation_order_sha256": _order_hash(validation), "duplicate_annotation_entries": dict(duplicates),
        "root_go_id": roots[branch], "root_active": roots[branch] in index, "root_train_count": counts[roots[branch]],
        "n_eligible_proteins": int(eligible.sum()), "n_zero_known_positives": int((~eligible).sum()),
        "n_terms_with_eval_positives": int(labels.any(axis=0).sum()),
        "zero_positive_policy": "exclude empty proteins; retain empty terms except in macro term AP",
        "ties": "stable active GO order for protein ranks; equal-score blocks for term AP",
        "retrieval_denominator": "all known positives per eligible protein, including ranks above 200",
        "label_policy": "recorded validation positives intersected with actual training positives, no propagation",
        "true_path_applied": False, "score_kind": "raw", "benchmark_transform": "linear",
    }
    if reference_scope is not None:
        for key in ("branch", "seed", "input_sha256", "validation_order_sha256",
                    "active_go_ids_sha256", "known_go_ids_sha256"):
            require(metadata[key] == reference_scope["metadata"][key], f"Unmatched validation scope: {key}")
    return dict(metadata=metadata, identity=identity, protein_ids=validation, active_go_ids=active,
                candidate_mask=known, labels=labels, eligible=eligible, train_counts=dict(counts))


def _align_validation(scope, raw_scores, protein_ids, go_ids, identity):
    """Validate the source order before converting it to the recorded evaluation order."""
    for key, expected in scope["identity"].items():
        require(identity.get(key) == expected, f"Validation score identity mismatch: {key}")
    for key in ("branch", "ablation_id", "active_go_ids_sha256", "known_go_ids_sha256",
                "scorer_window", "window_layout", "eval_batch_size"):
        if key in identity:
            require(identity[key] == scope["metadata"][key], f"Validation score identity mismatch: {key}")
    # The existing shard reader uses 'seed' for its batch sampler, not training.
    if "training_seed" in identity:
        require(identity["training_seed"] == scope["metadata"]["seed"], "Training seed mismatch")
    require(identity.get("complete", True) is True, "Incomplete validation export")
    require(identity.get("score_kind") == "raw" and identity.get("true_path_applied") is False,
            "Expected original, unpropagated RAW validation scores")
    pids = _ids(protein_ids, "score protein IDs")
    terms = _go_order(go_ids, "score GO IDs")
    require(_order_hash(pids) == identity.get("source_protein_order_sha256"), "Score protein order mismatch")
    require(_order_hash(terms) == identity.get("go_order_sha256"), "Score GO order mismatch")
    require(isinstance(raw_scores, np.ndarray) and raw_scores.dtype == np.float32
            and raw_scores.shape == (len(pids), len(terms)), "Expected float32 RAW matrix matching score IDs")
    require(np.isfinite(raw_scores).all(), "Nonfinite validation RAW scores")
    reference = scope["protein_ids"]
    active = scope["active_go_ids"]
    mask = scope["candidate_mask"]
    known = np.asarray(active)[mask]
    require(set(pids) == set(reference), "Missing or unexpected validation protein IDs")
    require(set(terms) in (set(active), set(known)), "Expected the complete active or train-known GO universe")
    row_index = {pid: i for i, pid in enumerate(pids)}
    col_index = {go: i for i, go in enumerate(terms)}
    rows = np.array([row_index[pid] for pid in reference])
    cols = np.array([col_index[go] for go in known])
    source_mask = np.zeros(len(terms), dtype=bool)
    source_mask[cols] = True
    return rows, cols, source_mask


def evaluate_saved_validation(scope, *, scores_npy, data_npz, identity, check_only=False):
    """Read the generic NPY/NPZ pair using a separately audited validation identity.

    The completed export must pin both files. Do not infer provenance from a
    filename or accept the General reader's metadata as validation evidence.
    """
    scores_path, data_path = Path(scores_npy), Path(data_npz)
    files = identity.get("files")
    require(identity.get("complete") is True and isinstance(files, dict), "Incomplete validation export")
    fingerprints = {}
    for path in (scores_path, data_path):
        fingerprints[path] = _fingerprint(path)
        require(sha256_file(path) == files.get(path.name), f"Validation input SHA256 mismatch: {path.name}")
    scores = np.load(scores_path, mmap_mode="r", allow_pickle=False)
    with np.load(data_path, allow_pickle=False) as saved:
        require({"labels", "protein_ids", "go_ids"} <= set(saved.files)
                and len(saved.files) == len(set(saved.files)), "Invalid validation NPZ fields")
        result = evaluate_known_go_validation(
            scope, scores, protein_ids=saved["protein_ids"], go_ids=saved["go_ids"], identity=identity,
            source_labels=saved["labels"], check_only=check_only,
            candidate_mask=saved["candidate_mask"] if "candidate_mask" in saved else None)
    assert_unchanged({"fingerprints": fingerprints})
    if check_only:
        return None
    result["metadata"]["score_input_sha256"] = {p.name: files[p.name] for p in fingerprints}
    return result


def evaluate_known_go_validation(scope, raw_scores, *, protein_ids, go_ids, identity,
                                 source_labels=None, candidate_mask=None, check_only=False):
    """Evaluate one audited validation matrix, never a cached list of retrieved hits.

    The caller supplies the verified RAW provenance and both original ID orders.
    All metric and bootstrap rows follow the eligible validation order. Alignment
    indices refer to the full source matrix, including excluded proteins.
    """
    from src.metrics.validated_metrics import compute_term_aupr
    from src.reranking.metrics import evaluate_scores

    rows, cols, source_mask = _align_validation(scope, raw_scores, protein_ids, go_ids, identity)
    keep, known = scope["eligible"], scope["candidate_mask"]
    if candidate_mask is not None:
        mask = np.asarray(candidate_mask)
        require(mask.dtype == bool and mask.shape in (source_mask.shape, raw_scores.shape)
                and np.all(mask == source_mask), "Known-GO candidate mask mismatch")
    if source_labels is not None:
        _validate_arrays(raw_scores, source_labels)
        require(np.array_equal(source_labels[np.ix_(rows, cols)], scope["labels"][:, known]),
                "Validation labels differ from source annotations on known GO IDs")
    if check_only:
        return None
    terms = np.asarray(scope["active_go_ids"])[known]
    pids = np.asarray(scope["protein_ids"])[keep]
    labels = scope["labels"][np.ix_(keep, known)]
    scores = raw_scores[np.ix_(rows[keep], cols)]
    metadata = {**scope["metadata"], "source_protein_order_sha256": identity["source_protein_order_sha256"],
                "go_order_sha256": identity["go_order_sha256"], "eligible_order_sha256": _order_hash(pids.tolist()),
                "n_candidates": len(terms), "n_source_columns": len(source_mask),
                "benchmark_grid": "0:0.01:1 inclusive, >=, first F maximum", "numpy": np.__version__,
                "evaluator_sha256": sha256_file(Path(__file__))}
    result = {
        "metadata": metadata, "protein_ids": pids, "go_ids": terms, "scores_raw": scores, "labels": labels,
        "source_rows": rows, "source_columns": cols, "source_candidate_mask": source_mask,
        "eligible": keep, "term_ap_mask": labels.any(axis=0),
        "train_counts": np.asarray([scope["train_counts"][g] for g in terms]),
        "metrics": None, "bootstrap_counts": None, "per_protein": None, "top_200_go_ids": None,
    }
    if not len(pids):
        return result

    # Rank all known terms, including validation-negative terms. Only these
    # two truncated metrics stop at rank 200; both retain all positives.
    top = np.empty((len(pids), min(200, len(terms))), dtype=terms.dtype)
    per_protein = {key: np.empty(len(pids)) for key in ("protein_mAP_full", "recall_at_200", "AP_at_200")}
    for i, order, inverse, positives in _ranked_rows(scores, labels):
        top[i] = terms[order[:200]]
        ranks = np.sort(inverse[positives])
        precision = np.arange(1, len(ranks) + 1) / ranks
        hits = np.searchsorted(ranks, 200, side="right")
        per_protein["protein_mAP_full"][i] = precision.mean()
        per_protein["recall_at_200"][i] = hits / len(ranks)
        per_protein["AP_at_200"][i] = precision[:hits].sum() / len(ranks)

    # Keep the benchmark mask boolean even at threshold zero. Zeroing the
    # excluded scores would turn them into predictions on the first grid point.
    allowed = np.broadcast_to(source_mask, (len(pids), len(source_mask)))
    benchmark_labels = np.zeros(allowed.shape, dtype=bool)
    benchmark_labels[:, cols] = labels
    benchmark = evaluate_scores(raw_scores[rows[keep]], benchmark_labels, allowed,
                                score_kind="raw", fixed_threshold=0.0, ks=())
    metrics = {key: float(values.mean()) for key, values in per_protein.items()}
    metrics.update(macro_term_AP=compute_term_aupr(labels, scores),
                   benchmark_Fmax=benchmark["benchmark_protein_fmax"],
                   protein_PR_AUPR=benchmark["benchmark_protein_pr_trapezoidal_aupr"],
                   benchmark_best_threshold=benchmark["benchmark_best_threshold"],
                   benchmark_precision_at_best=benchmark["benchmark_precision_at_best"],
                   benchmark_recall_at_best=benchmark["benchmark_recall_at_best"])
    result.update(metrics=metrics, per_protein=per_protein, top_200_go_ids=top,
                  bootstrap_counts=benchmark["bootstrap_counts"])
    return result


def load_artifacts(raw_dir):
    """Read only the general-test files needed for ranking and target groups."""
    raw_dir = Path(raw_dir).expanduser().resolve()
    require(raw_dir.is_dir(), f"RAW directory not found: {raw_dir}")
    manifest_path = raw_dir / "evaluation_manifest.json"
    require(manifest_path.is_file(), f"Missing evaluation_manifest.json in {raw_dir}")
    manifest_digest = sha256_file(manifest_path)
    manifest = _json(manifest_path)
    require(isinstance(manifest, dict) and manifest.get("format") == MANIFEST_FORMAT,
            "Expected a saved general-test evaluation (mzsgo_fa_general_eval_v1), not temporal or TPR output")
    recorded_files = manifest.get("files")
    require(isinstance(recorded_files, dict), "Manifest lacks its files/SHA256 mapping")
    names = list(REQUIRED_FILES)
    if TRAIN_FILE in recorded_files or (raw_dir / TRAIN_FILE).exists():
        names.append(TRAIN_FILE)
    digests = {"evaluation_manifest.json": manifest_digest}
    fingerprints = {manifest_path: _fingerprint(manifest_path)}
    for name in names:
        path = raw_dir / name
        require(path.is_file(), f"Required input missing: {path}")
        expected = _sha_string(recorded_files.get(name), name)
        actual = sha256_file(path)
        require(actual == expected, f"Input SHA256 mismatch: {name}")
        digests[name] = actual
        fingerprints[path] = _fingerprint(path)
    metadata = _json(raw_dir / "metrics.json")
    require(isinstance(metadata, dict) and metadata.get("mode") == "general",
            "metrics.json must describe mode=general")
    branch = manifest.get("branch")
    require(branch in ("MF", "BP", "CC") and metadata.get("branch") == branch,
            "Manifest/metrics ontology mismatch")
    require(isinstance(metadata.get("model"), str) and bool(metadata["model"].strip()),
            "metrics.json lacks a model name")
    checkpoint_digest = _sha_string(metadata.get("checkpoint_sha256"), "checkpoint")
    require(manifest.get("checkpoint_sha256") == checkpoint_digest,
            "Manifest/metrics checkpoint SHA256 mismatch")
    with np.load(raw_dir / "evaluation_data.npz", allow_pickle=False) as saved:
        require({"labels", "protein_ids", "go_ids"} <= set(saved.files),
                "evaluation_data.npz must contain labels, protein_ids and go_ids; temporal labels are not supported")
        labels = saved["labels"]
        protein_ids = _ids(saved["protein_ids"], "NPZ protein IDs")
        go_ids = _ids(saved["go_ids"], "NPZ GO IDs", go=True)
    require(protein_ids == _ids(_json(raw_dir / "protein_ids.json"), "sidecar protein IDs"),
            "NPZ/sidecar protein ID order mismatch")
    require(go_ids == _ids(_json(raw_dir / "go_ids.json"), "sidecar GO IDs", go=True),
            "NPZ/sidecar GO ID order mismatch")
    scores = np.load(raw_dir / "scores_raw.npy", mmap_mode="r", allow_pickle=False)
    require(isinstance(scores, np.ndarray), "scores_raw.npy must contain one NumPy matrix, not an archive")
    require(scores.dtype == np.float32, "Expected the exporter's float32 scores_raw.npy matrix")
    require(scores.shape == (len(protein_ids), len(go_ids)), "Score dimensions do not match saved identifiers")
    _validate_arrays(scores, labels)
    require(labels.dtype == np.uint8, "Expected the exporter's uint8 binary labels matrix")
    require(bool(np.all(labels.sum(axis=1) > 0)), "General test contains a protein without positive annotations")
    for document, tag in [(manifest, "manifest"), (metadata, "metrics")]:
        for key, expected in [("n_proteins", len(protein_ids)), ("n_candidates", len(go_ids))]:
            require(type(document.get(key)) is int and document[key] == expected,
                    f"{tag} {key} disagrees with the saved matrices")
    for key, expected in [("general_positive_pairs", int(labels.sum())),
                          ("general_unique_positive_terms", int(np.count_nonzero(labels.sum(axis=0))))]:
        if key in metadata:
            require(type(metadata[key]) is int and metadata[key] == expected,
                    f"metrics {key} disagrees with saved labels")
    seen_mask = None
    training_count = None
    if TRAIN_FILE in names:
        annotations = _json(raw_dir / TRAIN_FILE)
        require(isinstance(annotations, dict) and bool(annotations), "Actual training annotation mapping is empty or invalid")
        train_go = set()
        for protein, terms in annotations.items():
            require(isinstance(protein, str) and protein and protein.strip() == protein,
                    "Invalid training protein identifier")
            require(isinstance(terms, list) and bool(terms), f"Invalid or empty training annotations for {protein}")
            train_go.update(_ids(terms, f"training GO IDs for {protein}", go=True))
        require(not set(protein_ids).intersection(annotations), "General-test proteins overlap actual training proteins")
        training_count = len(annotations)
        if "actual_training_proteins" in metadata:
            require(type(metadata["actual_training_proteins"]) is int and metadata["actual_training_proteins"] == training_count,
                    "Actual training annotation count differs from metrics.json")
        seen_mask = np.asarray([term in train_go for term in go_ids], dtype=bool)
    result = {
        "raw_dir": raw_dir, "metadata": metadata, "scores": scores, "labels": labels,
        "protein_ids": protein_ids, "go_ids": go_ids, "seen_mask": seen_mask,
        "training_count": training_count, "input_sha256": digests,
        "fingerprints": fingerprints,
    }
    assert_unchanged(result)
    return result


def assert_unchanged(artifacts):
    for path, expected in artifacts["fingerprints"].items():
        require(_fingerprint(path) == expected, f"Input changed during evaluation: {path}")


def _format(value):
    return "NA" if value is None else f"{value:.8f}"


def make_report(artifacts, groups, ks):
    metadata = artifacts["metadata"]
    return {
        "format": "mzsgo_saved_general_retrieval_v1", "script_version": VERSION,
        "mode": "general", "score_variant": "RAW", "score_file": "scores_raw.npy",
        "branch": metadata["branch"], "model": metadata["model"],
        "n_proteins": len(artifacts["protein_ids"]), "n_candidates": len(artifacts["go_ids"]),
        "ks": ks, "effective_ks": {str(k): min(k, len(artifacts["go_ids"])) for k in ks},
        "checkpoint": metadata.get("checkpoint"), "checkpoint_sha256": metadata["checkpoint_sha256"],
        "selected_validation_epoch": metadata.get("selected_validation_epoch"),
        "checkpoint_selection_metric": metadata.get("checkpoint_selection_metric"),
        "full_train_refit": metadata.get("full_train_refit"),
        "actual_training_proteins": artifacts["training_count"],
        "groups_available": list(groups),
        "seen_unseen_status": "available" if artifacts["seen_mask"] is not None else "training_annotations_not_supplied",
        "definitions": {
            "candidate_ranking": "All saved GO candidates, descending original float32 scores_raw.npy; no score transform or propagation",
            "tie_breaking": "Stable: tied scores retain the original saved GO column order",
            "mAP": "Compute AP per eligible protein as mean(j / full_rank_j), j=1..number of target positives; average proteins",
            "MRR": "Average reciprocal full-universe rank of the first target positive across eligible proteins",
            "R@K": "Average fraction of target positives in the top K full-universe candidates per eligible protein",
            "macro_term_recall@K": "Average per-term recall over target GO terms with at least one test positive",
            "eligible_protein": "At least one test positive in the corresponding target group",
            "seen_unseen": "Target groups use actual checkpoint training positives only; ranking candidates stay unchanged",
            "unseen_scope": "Zero positive training count does not certify absence as a training negative or temporal novelty",
            "empty_groups": "Counts are zero and metrics are null, never zero performance",
        },
        "groups": groups,
        "provenance": {
            "source_raw_dir": str(artifacts["raw_dir"]),
            "input_sha256": artifacts["input_sha256"],
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "numpy_version": np.__version__,
            "all_consumed_files_hash_verified": True,
            "ids_and_labels_preserved": True,
            "inference_repeated": False, "ground_truth_propagated": False,
        },
    }


def serialize_reports(report):
    ks = report["ks"]
    header = ["group", "n_proteins", "n_positive_pairs", "n_terms_with_positives", "mAP", "MRR"] + [f"R@{k}" for k in ks]
    csv_buffer = io.StringIO(newline="")
    writer = csv.writer(csv_buffer)
    writer.writerow(header)
    rows = []
    for name, values in report["groups"].items():
        row = [name.upper()] + [values[k] for k in header[1:]]
        writer.writerow(["" if v is None else v for v in row])
        rows.append([name.upper()] + [str(values[k]) for k in header[1:4]] +
                    [_format(values[k]) for k in header[4:]])
    lines = [f"{report['model']} | {report['branch']} | general test | original RAW ranking",
             "| " + " | ".join(header) + " |",
             "| " + " | ".join(["---"] + ["---:"] * (len(header) - 1)) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    lines.extend(["", "R@K is protein-averaged target recall, not hit rate or micro recall.",
                  "SEEN/UNSEEN use full-universe ranks and actual checkpoint training positives.",
                  "NA indicates a target group with no eligible positives."])
    return {
        "metrics_retrieval.json": json.dumps(report, indent=2, allow_nan=False) + "\n",
        "retrieval_table.csv": csv_buffer.getvalue(),
        "retrieval_table.txt": "\n".join(lines) + "\n",
    }


def execute(args):
    ks = validate_ks(args.ks)
    raw_dir = Path(args.raw_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else raw_dir / "retrieval_raw"
    require(out_dir != raw_dir, "Output directory must differ from the saved RAW input directory")
    if not args.check_only:
        require(not out_dir.exists() or (out_dir.is_dir() and not any(out_dir.iterdir())),
                f"Output directory must be new or empty: {out_dir}")
    artifacts = load_artifacts(raw_dir)
    metadata = artifacts["metadata"]
    print(f"[INPUT] model={metadata['model']} branch={metadata['branch']} proteins={len(artifacts['protein_ids'])} candidates={len(artifacts['go_ids'])} scores=scores_raw.npy", flush=True)
    if artifacts["seen_mask"] is None:
        print("[GROUPS] ALL only; checkpoint_train_labels.json was not supplied or declared", flush=True)
    if args.check_only:
        print("[CHECK] Input hashes, ordering, dimensions and label membership verified; no outputs written", flush=True)
        return None
    groups = compute_retrieval_metrics(artifacts["scores"], artifacts["labels"], ks=ks, seen_mask=artifacts["seen_mask"])
    assert_unchanged(artifacts)
    report = make_report(artifacts, groups, ks)
    payloads = serialize_reports(report)
    require(not out_dir.exists() or (out_dir.is_dir() and not any(out_dir.iterdir())),
            f"Output directory became nonempty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Exclusive creation preserves any existing reports even in a concurrent run.
    created = []
    try:
        for name, text in payloads.items():
            path = out_dir / name
            with path.open("x", encoding="utf-8", newline="") as handle:
                created.append(path)
                handle.write(text)
    except Exception:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    for name, values in groups.items():
        parts = [f"n={values['n_proteins']}", f"mAP={_format(values['mAP'])}", f"MRR={_format(values['MRR'])}"]
        parts.extend(f"R@{k}={_format(values[f'R@{k}'])}" for k in ks)
        print(f"[{name.upper()}] " + " | ".join(parts), flush=True)
    print(f"[SAVED] {out_dir / 'metrics_retrieval.json'}", flush=True)
    print(f"[SAVED] {out_dir / 'retrieval_table.csv'}", flush=True)
    print(f"[SAVED] {out_dir / 'retrieval_table.txt'}", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--raw-dir", help="Saved general-test RAW evaluation folder")
    source.add_argument("--config", help="Known-GO validation config (JSON-compatible YAML)")
    parser.add_argument("--stage", choices=("frequencies", "smoke", "score", "analyze"),
                        help="Validation only. Explicit smoke/score may run the frozen scorer")
    parser.add_argument("--root", help="Validation dataset root")
    parser.add_argument("--run-id", help="One audited run ID for smoke or score")

    parser.add_argument("--device", help="Device for validation smoke or missing-score export")
    parser.add_argument("--out-dir", help="New or empty output folder; default: RAW_DIR/retrieval_raw")
    parser.add_argument("--ks", type=int, nargs="+", help="Distinct positive retrieval budgets (General only)")
    parser.add_argument("--check-only", action="store_true",
                        help="Check General inputs or the validation plan. With frequencies, verify actual split inputs")
    args = parser.parse_args(argv)
    try:
        if args.config:
            from src.evaluation.validation_exports import execute_validation
            require(args.ks is None, "Known-GO retrieval has a fixed budget")
            execute_validation(args)
        else:
            require(not (args.stage or args.root or args.device or args.run_id), "Validation options require --config")
            args.ks = args.ks or DEFAULT_KS
            execute(args)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
