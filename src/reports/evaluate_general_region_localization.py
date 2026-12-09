"""Evaluate B3-FA General window localization for every referenced positive pair.

Run once per branch with its original RAW archive and the full
reference_regions.tsv from prepare_general_reference_regions. Replay complete
original batches on the original device type/precision. Results are published
only after the replay matches the stored full-candidate RAW scores.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.mzsgo_fa_case_study.extract import capture_replay, go_name, replay_indices, require, sha256
from src.mzsgo_fa_case_study.select_cases import load_evaluation
from src.reports.prepare_general_reference_regions import GROUPS, REFERENCE_COLUMNS
from src.reports.summarize_general_test_cohorts import BRANCHES


PARITY_TOLERANCE = 1e-5
METRICS = ("weighted_reference_fraction", "uniform_reference_fraction",
           "reference_fraction_gain", "top_window_reference_fraction",
           "top_window_hit", "uniform_window_hit")


def read_references(path, branch, evaluation):
    protein_rows = {pid: row for row, pid in enumerate(evaluation["protein_ids"])}
    go_columns = {go: col for col, go in enumerate(evaluation["go_ids"])}
    grouped = defaultdict(lambda: defaultdict(list))
    case_positions = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        require(reader.fieldnames == list(REFERENCE_COLUMNS),
                "Supply the full reference_regions.tsv with evidence type and provenance")
        for row in reader:
            if row["branch"] != branch:
                continue
            pid, go, evidence = row["protein_id"], row["go_id"], row["evidence_type"]
            require(evidence in GROUPS and pid in protein_rows and go in go_columns,
                    f"Invalid {branch} reference identity or evidence: {pid}, {go}, {evidence}")
            position = protein_rows[pid], go_columns[go]
            require(evaluation["labels"][position], f"Reference is not a General positive: {pid}, {go}")
            require(1 <= int(row["start"]) <= int(row["end"]) <= int(row["protein_length"]),
                    f"Invalid reference coordinates: {pid}, {go}")
            grouped[(pid, go)][evidence].append(row)
            case_positions[(pid, go)] = position
    cases = []
    for case_id, ((pid, go), (row, col)) in enumerate(sorted(case_positions.items(), key=lambda item: item[1])):
        cases.append({"case_id": case_id, "protein_id": pid, "go_id": go, "protein_row": row, "go_column": col})
    return cases, grouped


def merge_intervals(records):
    merged = []
    for start, end in sorted({(int(row["start"]), int(row["end"])) for row in records}):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = merged[-1][0], max(end, merged[-1][1])
        else:
            merged.append((start, end))
    return merged


def window_responsibilities(captured):
    weights = np.asarray(captured["segment_weights"], dtype=np.float64)
    segment_mass = np.asarray([window["mil_responsibility"] for window in captured["windows"]], dtype=np.float64)
    present = np.asarray(captured["segment_present"], dtype=bool)
    require(weights.shape == present.shape == (2,) and bool(present[0])
            and not bool(weights[~present].any())
            and segment_mass.ndim == 2 and segment_mass.shape[1] == 2,
            "Invalid name/definition window evidence or presence mask")
    mass = segment_mass @ weights
    require(mass.size > 0 and np.isfinite(mass).all() and (mass >= 0).all()
            and np.isclose(mass.sum(), 1.0, atol=PARITY_TOLERANCE),
            "Invalid mixed SmoothMIL window responsibilities")
    return mass / mass.sum()


def compare_windows(captured, records, mass):
    length = captured["protein_length"]
    require({int(row["protein_length"]) for row in records} == {length}
            and len({row["sequence_sha256"] for row in records}) == 1,
            "Reference sequences disagree with each other or with the replay length")
    intervals = merge_intervals(records)
    windows = captured["windows"]
    overlap = np.asarray([
        sum(max(0, min(window["end"], end) - max(window["start"], start) + 1)
            for start, end in intervals) / window["valid_residue_count"]
        for window in windows
    ])
    top = mass == mass.max()
    weighted, uniform = float(mass @ overlap), float(overlap.mean())
    return {
        "protein_length": length,
        "n_reference_residues": sum(end - start + 1 for start, end in intervals),
        "n_windows": len(windows),
        "n_tied_top_windows": int(top.sum()),
        "top_window_intervals": ",".join(f"{window['start']}-{window['end']}"
                                         for window, selected in zip(windows, top) if selected),
        "window_overlap_varies": bool(np.ptp(overlap) > 0),
        "model_input_overlap": "shared_mapping" if any(row["model_input_overlap"] == "shared_mapping"
                                                       for row in records) else "unknown",
        "general_label_overlap": "shared_mapping" if any(row["general_label_overlap"] == "shared_mapping"
                                                        for row in records) else "unknown",
        "weighted_reference_fraction": weighted,
        "uniform_reference_fraction": uniform,
        "reference_fraction_gain": weighted - uniform,
        "top_window_reference_fraction": float(overlap[top].mean()),
        "top_window_hit": float((overlap[top] > 0).mean()),
        "uniform_window_hit": float((overlap > 0).mean()),
    }


def replay(args, data, cases, on_batch):
    config_source = getattr(args, "config_source", None)
    if config_source:
        from src.mzsgo_fa_benchmark.fa_scoring import isolated_b3_imports

        with isolated_b3_imports():
            return replay_original_batches(args, data, cases, on_batch, config_source=config_source)
    return replay_original_batches(args, data, cases, on_batch)


def replay_original_batches(args, data, cases, on_batch, *, config_source=None):
    from src.mzsgo_fa_benchmark.evaluate_test import prepare_cohort
    from src.mzsgo_fa_benchmark.fa_scoring import inspect_checkpoint, prepare_base_resources, score_test

    metrics = data["metrics"]
    checkpoint = args.checkpoint or metrics["checkpoint"]
    require(sha256(checkpoint) == metrics["checkpoint_sha256"], "Checkpoint differs from the original RAW evaluation")
    bundle = inspect_checkpoint(checkpoint, args.repo_root, args.branch, config_source=config_source)
    resources = prepare_base_resources(bundle, args.root)
    cfg, meta = bundle["cfg"], bundle["meta"]
    selection = meta.get("selection", {})
    monitor = cfg.get("monitor_metric", "protein_wise_map")
    metric = meta.get("validation_metrics", {}).get(monitor)
    require(meta["epoch"] == metrics["selected_validation_epoch"] == selection.get("best_primary_epoch")
            and metric is not None and selection.get("best_primary") is not None
            and abs(float(metric) - float(selection["best_primary"])) <= 1e-10,
            "Checkpoint differs from the recorded validation-selected model")
    branch = args.branch.lower()
    annotation = args.root / "processed" / branch / f"pid_to_go_general_test_{branch}.json"
    bank_path = args.root / "go_cache" / branch / "frozen_segment_parent_bank_general_test.pt"
    require(sha256(annotation) == metrics["annotation_sha256"], "General annotations differ from RAW evaluation")
    pids, gids, labels, bank, _, _, bank_audit = prepare_cohort(bundle, resources, bank_path, annotation)
    require(bank_audit["sha256"] == metrics["bank_sha256"], "GO bank differs from RAW evaluation")
    require(pids == data["protein_ids"] and list(map(go_name, gids)) == data["go_ids"]
            and np.array_equal(labels, data["labels"]), "General protein/GO order or gold labels changed")

    runtime = metrics["scoring_runtime"]
    device_type = args.device.split(":")[0]
    expected_autocast = "bfloat16" if cfg["fp16"] and device_type == "cuda" else "disabled"
    batch_size = cfg["eval_batch_size"]
    require(runtime.get("eval_batch_size") == batch_size and runtime.get("autocast") == expected_autocast
            and runtime.get("device", "").split(":")[0] == device_type,
            "Replay must use the original batch size, device type and precision")
    indices = replay_indices(len(pids), batch_size, [case["protein_row"] for case in cases])
    print(f"[REPLAY] {len(cases)} positive pairs in {len(indices)} original-batch protein rows", flush=True)
    max_difference = 0.0

    def verify_batch(offset, scores, captured):
        nonlocal max_difference
        rows = indices[offset:offset + len(scores)]
        expected = data["scores"][rows]
        difference = float(np.max(np.abs(scores - expected)))
        require(np.isfinite(difference) and difference <= PARITY_TOLERANCE,
                f"Original batch {rows[0] // batch_size + 1}: RAW score parity failed ({difference:.8g})")
        max_difference = max(max_difference, difference)
        on_batch(captured)

    capture_replay(bundle, resources, [pids[row] for row in indices], bank, gids,
                   cases, args.device, score_test, on_batch=verify_batch)
    return {"n_replayed_proteins": len(indices), "max_absolute_raw_score_difference": max_difference,
            "tolerance": PARITY_TOLERANCE, "scoring_runtime": bundle["scoring_runtime"],
            "window_length": cfg["window_length"], "window_stride": cfg["window_stride"],
            "mil_tau": cfg["mil_tau"], "parent_strength": bundle["architecture"]["parent_strength"],
            "annotation_sha256": metrics["annotation_sha256"], "go_bank_sha256": metrics["bank_sha256"],
            "embedding_store": str(resources["embed_dir"]), "source_audit": bundle["source_audit"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", required=True, choices=BRANCHES)
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--references", required=True, type=Path, help="Full reference_regions.tsv")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=Path("/workspace/MZSGO_temporal"))
    parser.add_argument("--repo-root", type=Path, default=Path("/workspace/protein-go-semantic-align"))
    parser.add_argument("--checkpoint", type=Path, help="Optional relocated copy of the evaluated checkpoint")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)

    out = args.out_dir.expanduser().resolve()
    require(not out.exists(), f"Output directory already exists: {out}")
    data = load_evaluation(args.raw_dir)
    require(data["metrics"]["mode"] == "general" and data["metrics"]["branch"] == args.branch,
            "RAW archive must be the requested General branch")
    reference_hash = sha256(args.references)
    cases, grouped = read_references(args.references, args.branch, data)
    lookup = {case["case_id"]: case for case in cases}
    summaries = {group: defaultdict(list) for group in (*GROUPS, "union")}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".region-eval-", dir=out.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        with (stage / "pair_localization.tsv").open("w", encoding="utf-8", newline="") as handle:
            fields = ("protein_id", "go_id", "evidence_group", "raw_go_score", "protein_length",
                      "n_reference_residues", "n_windows", "n_tied_top_windows", "top_window_intervals",
                      "window_overlap_varies", "model_input_overlap", "general_label_overlap", *METRICS)
            writer = csv.DictWriter(handle, fields, delimiter="\t", lineterminator="\n")
            writer.writeheader()

            def record_batch(captures):
                for case_id, captured in captures.items():
                    case = lookup[case_id]
                    pid, go = case["protein_id"], case["go_id"]
                    groups = grouped[(pid, go)]
                    all_records = [row for items in groups.values() for row in items]
                    mass = window_responsibilities(captured)
                    for group, records in (*groups.items(), ("union", all_records)):
                        values = compare_windows(captured, records, mass)
                        writer.writerow({"protein_id": pid, "go_id": go, "evidence_group": group,
                                         "raw_go_score": captured["score_replayed"], **values})
                        buckets = summaries[group]
                        for metric in METRICS:
                            buckets[metric].append(values[metric])
                        buckets["informative"].append(values["window_overlap_varies"])
                        buckets["shared"].append("shared_mapping" in (
                            values["model_input_overlap"], values["general_label_overlap"]))

            parity = replay(args, data, cases, record_batch) if cases else None
        require(sha256(args.references) == reference_hash, "Reference file changed during replay")
        group_report = {}
        for group, values in summaries.items():
            varying = np.asarray(values["informative"], dtype=bool)
            group_report[group] = {
                "n_pairs": len(varying),
                "n_pairs_with_varying_window_overlap": int(varying.sum()),
                "n_pairs_flagged_shared_mapping": sum(values["shared"]),
                "pair_means": {key: float(np.mean(values[key])) if len(varying) else None for key in METRICS},
                "pair_means_where_window_overlap_varies": {
                    key: float(np.mean(np.asarray(values[key])[varying])) if varying.any() else None
                    for key in METRICS
                },
            }
        n_positives = int(data["labels"].sum())
        report = {
            "branch": args.branch,
            "checkpoint_sha256": data["metrics"]["checkpoint_sha256"],
            "raw_archive": str(data["eval_dir"]),
            "raw_manifest_sha256": data["source_manifest_sha256"],
            "reference_sha256": reference_hash,
            "n_general_positive_pairs": n_positives,
            "n_reference_pairs": len(cases),
            "n_general_positive_pairs_without_reference": n_positives - len(cases),
            "groups": group_report,
            "raw_score_parity": parity,
            "method": "Window evidence is the GO-gate-weighted sum of per-segment SmoothMIL responsibilities. "
                      "Overlap is the fraction of valid window residues in the reference interval union. "
                      "The baseline gives every valid window equal weight within each pair. Top ties are averaged. "
                      "Shared-mapping pairs are flagged and included in the reported groups. "
                      "The window metric measures score sensitivity.",
        }
        (stage / "localization_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        require(not out.exists(), f"Output directory appeared during replay: {out}")
        stage.rename(out)
    print(f"[SAVED] {out / 'localization_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
