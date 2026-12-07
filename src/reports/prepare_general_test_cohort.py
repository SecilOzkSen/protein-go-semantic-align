"""Export one B3-FA MZSGO General test cohort and audit its split membership.

Run once per branch with the RAW evaluation directory and the corresponding
training run_manifest.json. Use --train-ids and --validation-ids if the recorded
split files were copied to this machine. The script checks the copied files
against the recorded hashes and uses the saved evaluation labels directly.

Protein IDs are matched as case-sensitive strings. As in training, split-file
lines are stripped and blank lines are skipped. Archived IDs are kept verbatim.
No accession, FASTA-header or isoform conversion is applied.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from src.evaluation.mzsgo_saved_retrieval import MANIFEST_FORMAT, sha256_file
from src.mzsgo_fa_case_study.select_cases import canonical_go


def read_object(path):
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def load_general_archive(directory, branch):
    manifest_path = directory / "evaluation_manifest.json"
    manifest = read_object(manifest_path)
    if manifest.get("format") != MANIFEST_FORMAT or manifest.get("branch") != branch:
        raise ValueError(f"Expected a {branch} B3-FA General RAW manifest in {directory}")

    hashes = {"evaluation_manifest.json": sha256_file(manifest_path)}
    files = (
        "metrics.json", "evaluation_data.npz", "protein_ids.json", "go_ids.json",
        "checkpoint_train_labels.json", "benchmark_train_labels.json",
    )
    for filename in files:
        hashes[filename] = sha256_file(directory / filename)
        if hashes[filename] != manifest["files"].get(filename):
            raise ValueError(f"RAW manifest SHA256 mismatch for {filename}")

    metrics = read_object(directory / "metrics.json")
    checkpoint_hash = metrics.get("checkpoint_sha256")
    if (metrics.get("branch") != branch or metrics.get("mode") != "general"
            or metrics.get("model") != "B3-FA" or metrics.get("full_train_refit") is not False
            or not isinstance(checkpoint_hash, str) or len(checkpoint_hash) != 64
            or checkpoint_hash != manifest.get("checkpoint_sha256")):
        raise ValueError("RAW metrics disagree with the General evaluation manifest")

    with np.load(directory / "evaluation_data.npz", allow_pickle=False) as archive:
        ids = {}
        for name in ("protein_ids", "go_ids"):
            array = archive[name]
            if array.ndim != 1 or array.dtype.kind != "U":
                raise ValueError(f"Invalid {name} array in evaluation_data.npz")
            values = array.tolist()
            sidecar = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
            if (not values or values != sidecar or len(values) != len(set(values))
                    or any(not value or value != value.strip() for value in values)):
                raise ValueError(f"Invalid or inconsistent archived {name}")
            ids[name] = values
        labels = archive["labels"]

    proteins, candidates = ids["protein_ids"], ids["go_ids"]
    if any(go != canonical_go(go) for go in candidates):
        raise ValueError("Expected canonical GO IDs in the archived candidate list")
    shape = (len(proteins), len(candidates))
    for document in (manifest, metrics):
        if (document.get("n_proteins"), document.get("n_candidates")) != shape:
            raise ValueError("General archive dimensions disagree with its metadata")
    if labels.shape != shape or labels.dtype != np.uint8:
        raise ValueError("Expected a uint8 label matrix aligned with archived protein and GO IDs")

    positives = {}
    for protein, row in zip(proteins, labels):
        columns = np.flatnonzero(row)
        if not len(columns) or row.max() > 1:
            raise ValueError(f"Expected nonempty binary General labels for {protein}")
        positives[protein] = [candidates[column] for column in columns]
    if sum(map(len, positives.values())) != metrics.get("general_positive_pairs"):
        raise ValueError("Positive pair count differs from RAW evaluation metrics")

    actual_train = set(read_object(directory / "checkpoint_train_labels.json"))
    benchmark_pool = set(read_object(directory / "benchmark_train_labels.json"))
    return positives, metrics, hashes, actual_train, benchmark_pool


def audit_split(config, identity, key, override, issues):
    config_key = {"train_ids": "train_ids_path", "val_ids": "val_ids_path"}[key]
    recorded_path = config.get(config_key)
    expected_hash = identity.get("input_sha256", {}).get(key)
    source = {"recorded_path": recorded_path, "expected_sha256": expected_hash}
    if not isinstance(recorded_path, str) or not Path(recorded_path).is_absolute():
        issues.append(f"{key}: resolved absolute path missing from run manifest")
        recorded_path = None
    path = override if override is not None else recorded_path
    if path is None:
        return None, source

    path = Path(path).expanduser().resolve()
    source["path_read"] = str(path)
    try:
        content = path.read_bytes()
        source["sha256"] = hashlib.sha256(content).hexdigest()
        lines = content.decode("utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        issues.append(f"{key}: {exc}")
        return None, source

    source["sha256_matches_manifest"] = source["sha256"] == expected_hash
    if not source["sha256_matches_manifest"]:
        issues.append(f"{key}: split file SHA256 differs from or is missing in run manifest")
    values = [line.strip() for line in lines if line.strip()]
    ids = set(values)
    source["n_proteins"] = len(ids)
    if not ids or len(values) != len(ids):
        issues.append(f"{key}: split is empty or contains duplicate IDs")
    return ids, source


def audit_run(path, metrics, actual_train, pool, train_override, val_override):
    issues = []
    manifest_source = {"path": str(path)}
    try:
        manifest = read_object(path)
        manifest_source["sha256"] = sha256_file(path)
    except (OSError, ValueError) as exc:
        issues.append(f"Run manifest: {exc}")
        manifest = {}

    config, identity = manifest.get("config"), manifest.get("data")
    if not isinstance(config, dict) or not isinstance(identity, dict):
        issues.append("Run manifest lacks resolved config or data identity")
        config, identity = {}, {}
    if not isinstance(identity.get("input_sha256"), dict):
        issues.append("Run manifest lacks training input hashes")
        identity = {**identity, "input_sha256": {}}
    if (config.get("branch") != metrics["branch"] or identity.get("branch") != metrics["branch"]
            or config.get("ablation_id") != metrics["model"]):
        issues.append("Run manifest branch or model differs from RAW evaluation")

    source_audit = metrics.get("source_audit", {})
    recorded_sources = manifest.get("source_sha256")
    source_files = source_audit.get("files", {})
    files_to_match = ("aligner.py", "inference.py", "config.py", "checkpoints.py", "data.py")
    if (source_audit.get("status") != "training_source_sha256_matched"
            or not isinstance(recorded_sources, dict)
            or any(not recorded_sources.get(name)
                   or recorded_sources[name] != source_files.get(name, {}).get("expected_sha256")
                   for name in files_to_match)):
        issues.append("Training source hashes cannot be matched to RAW evaluation")

    train, train_source = audit_split(config, identity, "train_ids", train_override, issues)
    val, val_source = audit_split(config, identity, "val_ids", val_override, issues)
    if train is not None and (train != actual_train
                              or len(train) != identity.get("n_train_proteins")
                              or len(train) != metrics.get("actual_training_proteins")):
        issues.append("Train membership or count differs from the RAW archive or run manifest")
    if val is not None and (val != pool - actual_train
                            or len(val) != identity.get("n_val_proteins")
                            or len(val) != metrics.get("validation_proteins")):
        issues.append("Validation membership or count differs from the RAW archive or run manifest")
    if not actual_train <= pool or len(pool) != metrics.get("training_pool_proteins"):
        issues.append("Archived train membership is inconsistent with the benchmark pool")

    return train, val, {
        "status": "matched_to_archive" if not issues else "unverified",
        "run_manifest": manifest_source,
        "train_ids": train_source,
        "validation_ids": val_source,
        "basis": "Split SHA256, archived TRAIN and TRAIN+VAL membership, branch/model and training source hashes",
        "checkpoint_file_read": False,
        "issues": issues,
    }


def check_intersections(positives, train, val):
    test = set(positives)
    results = {}
    for name, left, right in (
        ("general_test_and_train", test, train),
        ("general_test_and_validation", test, val),
        ("train_and_validation", train, val),
    ):
        if left is None or right is None:
            results[name] = {"count": None, "protein_ids": None}
            continue
        shared = sorted(left & right)
        results[name] = {
            "count": len(shared),
            "protein_ids": shared,
            "general_test_positive_go_ids": {
                protein: positives[protein] for protein in shared if protein in positives
            },
        }
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", required=True, choices=("MF", "BP", "CC"))
    parser.add_argument("--raw-dir", required=True, type=Path, help="Reported B3-FA General RAW directory")
    parser.add_argument("--run-manifest", required=True, type=Path, help="Manifest from the training run")
    parser.add_argument("--train-ids", type=Path, help="Path to an exact copy of the recorded train split")
    parser.add_argument("--validation-ids", type=Path, help="Path to an exact copy of the recorded validation split")
    parser.add_argument("--out-dir", required=True, type=Path, help="New directory for the cohort and audit")
    args = parser.parse_args(argv)

    raw_dir = args.raw_dir.expanduser().resolve()
    positives, metrics, hashes, actual_train, pool = load_general_archive(raw_dir, args.branch)
    train, val, run_audit = audit_run(args.run_manifest.expanduser().resolve(), metrics,
                                     actual_train, pool, args.train_ids, args.validation_ids)
    intersections = check_intersections(positives, train, val)
    counts = [item["count"] for item in intersections.values()]
    has_overlap = any(count for count in counts if count is not None)
    verified = run_audit["status"] == "matched_to_archive"
    report = {
        "branch": args.branch,
        "n_general_test_proteins": len(positives),
        "n_unique_positive_pairs": sum(map(len, positives.values())),
        "raw_dir": str(raw_dir),
        "raw_files_sha256": hashes,
        "recorded_checkpoint": metrics.get("checkpoint"),
        "recorded_checkpoint_sha256": metrics["checkpoint_sha256"],
        "general_annotation_path": metrics.get("annotation_path"),
        "general_annotation_sha256": metrics.get("annotation_sha256"),
        "protein_id_matching": {
            "comparison": "case-sensitive exact string equality",
            "test_ids": "verbatim IDs in the RAW archive",
            "split_ids": "strip surrounding whitespace and skip blank lines, as in training",
            "accession_or_isoform_conversion": "none",
        },
        "run_audit": run_audit,
        "intersections": intersections,
        "overlap_detected_in_readable_inputs": has_overlap,
        "verified_disjoint": verified and counts == [0, 0, 0],
        "test_cohort_modified": False,
    }

    out = args.out_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    with (out / "general_test_proteins.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("protein_id",))
        writer.writerows((protein,) for protein in positives)
    with (out / "general_test_positive_pairs.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("protein_id", "go_id"))
        writer.writerows((protein, go) for protein, terms in positives.items() for go in terms)
    audit_path = out / "split_audit.json"
    audit_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{args.branch} General split audit saved to {audit_path}")
    if not report["verified_disjoint"]:
        print("Split disjointness not verified. See the audit for intersections and source checks.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
