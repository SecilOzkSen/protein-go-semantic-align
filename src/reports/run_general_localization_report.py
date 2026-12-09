"""Run the General localization audit, replay, analysis and report from one JSON config."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from src.mzsgo_fa_case_study import extract
from src.mzsgo_fa_case_study.select_cases import load_evaluation
from src.mzsgo_fa_benchmark import fa_scoring
from src.reports import evaluate_general_region_localization as localization
from src.reports.localization_metrics import (
    THRESHOLDS, choose_window, evaluate_pair, protein_statistics, reference_alternatives, summarize,
)
from src.reports.prepare_general_reference_regions import GROUPS
from src.reports.summarize_general_test_cohorts import BRANCHES, load_cohort, read_tsv


ANALYSIS_GROUPS = (*GROUPS, "union")
SOURCE_STATUSES = {"source_access_error", "ambiguous_match", "no_reference_found", "source_coverage_unknown"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_rows(path, rows, fields=None):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        fields = fields or (list(rows[0]) if rows else [])
        if fields:
            writer = csv.DictWriter(handle, fields, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def signature(data, cases, args):
    metrics = data["metrics"]
    return {
        "protocol": "b3-fa-general-original-batches-v2",
        "raw_manifest_sha256": data["source_manifest_sha256"],
        "checkpoint_sha256": metrics["checkpoint_sha256"],
        "go_bank_sha256": metrics["bank_sha256"],
        "annotations_sha256": metrics["annotation_sha256"],
        "raw_scoring_runtime": metrics["scoring_runtime"],
        "capture_source_sha256": {module.__name__: extract.sha256(module.__file__)
                                  for module in (extract, localization, fa_scoring)},
        "historical_config_sha256": extract.sha256(args.config_source) if args.config_source else None,
        "replay_device_type": args.device.split(":")[0],
        "targets": [[case["case_id"], case["protein_row"], case["go_column"]] for case in cases],
    }


def cache_windows(directory, data, cases, args, preflight_batches):
    directory.mkdir(parents=True, exist_ok=True)
    key = signature(data, cases, args)
    import hashlib
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    destination = directory / digest
    path = destination / "windows.jsonl.gz"
    if destination.is_dir():
        manifest = read_json(destination / "window_manifest.json")
        extract.require(manifest["signature"] == key and manifest["window_sha256"] == extract.sha256(path)
                        and manifest["n_pairs"] == len(cases) and (not cases or manifest["preflight"]),
                        f"Window cache failed validation: {destination}")
        print(f"[CACHE] {args.branch} {path}", flush=True)
        return path, manifest

    with TemporaryDirectory(prefix=".replay-", dir=directory) as temporary:
        stage = Path(temporary) / "capture"
        stage.mkdir()
        preflight, full = None, None
        if cases:
            size = data["metrics"]["scoring_runtime"]["eval_batch_size"]
            chosen = sorted({case["protein_row"] // size for case in cases})[:preflight_batches]
            probes = [next(case for case in cases if case["protein_row"] // size == batch) for batch in chosen]
            probe_ids = [entry["case_id"] for entry in probes]
            preflight_path = directory / f"{digest}.preflight-{preflight_batches}.json"
            if preflight_path.is_file():
                preflight = read_json(preflight_path)
                extract.require(preflight["checked_pair_ids"] == probe_ids
                                and preflight["max_absolute_raw_score_difference"] <= localization.PARITY_TOLERANCE,
                                f"Invalid preflight cache: {preflight_path}")
            else:
                print(f"[PREFLIGHT] {args.branch}: {len(probes)} deterministic pairs", flush=True)
                preflight = {"n_checked_pairs": len(probes), "checked_pair_ids": probe_ids,
                             **localization.replay(args, data, probes, lambda _: None)}
                saved_preflight = stage / "preflight.json"
                write_json(saved_preflight, preflight)
                saved_preflight.rename(preflight_path)
        with gzip.open(stage / path.name, "wt", encoding="utf-8") as handle:
            def save_batch(captures):
                for case_id, capture in captures.items():
                    mass = localization.window_responsibilities(capture)
                    selection = choose_window(capture["windows"], mass)
                    handle.write(json.dumps({"case_id": case_id, **capture, "combined_window_weights": mass.tolist(),
                                             "selected_window_index": selection}, allow_nan=False) + "\n")

            if cases:
                print(f"[FULL REPLAY] {args.branch}", flush=True)
                full = localization.replay(args, data, cases, save_batch)
        manifest = {"signature": key, "n_pairs": len(cases), "preflight": preflight, "full_replay": full,
                    "window_sha256": extract.sha256(stage / path.name)}
        write_json(stage / "window_manifest.json", manifest)
        stage.rename(destination)
    return path, manifest


def check_cohort(branch, directory, data):
    pairs, counts = load_cohort(directory, branch)
    audit = read_json(counts["split_audit"])
    expected = data["metrics"]["checkpoint_sha256"]
    extract.require(audit["recorded_checkpoint_sha256"] == expected
                    and audit["raw_files_sha256"]["evaluation_manifest.json"] == data["source_manifest_sha256"],
                    f"{branch}: cohort/split audit belongs to another RAW run")
    rows, cols = np.nonzero(data["labels"])
    archived = {(data["protein_ids"][row], data["go_ids"][col]) for row, col in zip(rows, cols)}
    extract.require(pairs == archived, f"{branch}: cohort positives differ from archived positives")
    return pairs, counts, audit


def build_reference_groups(cases, references):
    kept, exclusions = {}, []
    for case in cases:
        pid, go = case["protein_id"], case["go_id"]
        groups = {}
        for group, records in references[(pid, go)].items():
            alternatives, excluded = reference_alternatives(records)
            exclusions.extend((pid, go, group, source, record, reason)
                              for (_, source, record), reason in excluded)
            rejected = {key for key, _ in excluded}
            accepted = [row for row in records if (group, row["source"], row["record_id"]) not in rejected]
            if alternatives:
                groups[group] = alternatives, accepted
        if groups:
            combined = set().union(*(set(alts) for alts, _ in groups.values()))
            groups["union"] = sorted(combined), [row for _, records in groups.values() for row in records]
            kept[case["case_id"]] = groups
    return kept, exclusions


def coverage_rows(branch, positives, counts, cases, reference_groups, exclusion_keys, status,
                  sequence_rows, interpro_status):
    key_by_group = defaultdict(set)
    for case in cases:
        for group in reference_groups.get(case["case_id"], {}):
            key_by_group[group].add((case["protein_id"], case["go_id"]))
    group_counts, missing_rows = {}, []
    for group in ANALYSIS_GROUPS:
        matched = key_by_group[group]
        tally = Counter()
        for protein, go in sorted(positives - matched):
            if sequence_rows.get(protein, {}).get("status") != "matched_shard_source_and_length":
                reason = "benchmark_sequence_unverified"
            elif group == "union":
                candidates = {missing_reason(branch, kind, protein, go, status, exclusion_keys, interpro_status)
                              for kind in GROUPS}
                reason = next(key for key in ("source_access_error", "ambiguous_match",
                                              "source_coverage_unknown", "no_reference_found") if key in candidates)
            else:
                reason = missing_reason(branch, group, protein, go, status, exclusion_keys, interpro_status)
            tally[reason] += 1
            missing_rows.append({"branch": branch, "evidence_group": group, "protein_id": protein,
                                 "go_id": go, "reason": reason})
        group_counts[group] = {
            "n_proteins_with_reference": len({pid for pid, _ in matched}),
            "n_go_terms_with_reference": len({go for _, go in matched}), "n_pairs_with_reference": len(matched),
            **{key: tally[key] for key in sorted(SOURCE_STATUSES | {"benchmark_sequence_unverified"})},
        }
    return {
        "n_general_proteins": counts["n_general_test_proteins"],
        "n_general_positive_pairs": len(positives),
        "n_general_positive_go_terms": counts["n_unique_positive_go_terms"],
        "n_pairs_in_both_evidence_groups": len(key_by_group[GROUPS[0]] & key_by_group[GROUPS[1]]),
        **group_counts,
    }, missing_rows


def missing_reason(branch, group, pid, go, status, exclusions, interpro_status):
    explicit = status.get((branch, group, pid, go))
    if explicit == "source_access_error":
        return explicit
    if (pid, go, group) in exclusions:
        return "ambiguous_match"
    if explicit is None and group == GROUPS[1]:
        scan = interpro_status.get((branch, pid))
        if scan == "verified_scan":
            return "no_reference_found"
        if scan == "sequence_mismatch":
            return "ambiguous_match"
    return explicit or "source_coverage_unknown"


def read_status_table(path):
    statuses = {}
    if path:
        for branch, group, protein, go, status in read_tsv(
                Path(path), ("branch", "evidence_group", "protein_id", "go_id", "status")):
            key = branch, group, protein, go
            extract.require(branch in BRANCHES and group in GROUPS and status in SOURCE_STATUSES
                            and key not in statuses, f"Invalid/duplicate reference source status: {key}")
            statuses[key] = status
    return statuses


def extract_pair_rows(branch, window_path, cases, groups):
    by_id = {case["case_id"]: case for case in cases}
    observed, rows = set(), []
    examples = {}
    example_candidates = defaultdict(list)
    for case in cases:
        for group, (alternatives, _) in groups[case["case_id"]].items():
            if group in GROUPS:
                example_candidates[(group, case["protein_id"])].append((case["case_id"], alternatives))
    wanted = {}
    for group in GROUPS:
        candidates = [(protein, sorted(items)) for (kind, protein), items in example_candidates.items() if kind == group]
        for protein, items in sorted(candidates):
            distinct = next(((first[0], second[0]) for index, first in enumerate(items)
                             for second in items[index + 1:] if set(first[1]).isdisjoint(second[1])
                             and not any(max(a, c) <= min(b, d) for _, left in first[1] for _, right in second[1]
                                         for a, b in left for c, d in right)), None)
            if distinct:
                wanted[group] = (protein, set(distinct), "two_positive_GOs_with_nonoverlapping_reference_coordinates")
                break
        if group not in wanted and candidates:
            protein, items = min(candidates)
            wanted[group] = (protein, {items[0][0]}, "no_two_GO_example_meets_rule; first_eligible_protein_GO")
    with gzip.open(window_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            capture = json.loads(line)
            case_id = capture["case_id"]
            extract.require(case_id in by_id and case_id not in observed, "Unexpected or duplicate cached window pair")
            observed.add(case_id)
            case = by_id[case_id]
            pid, go = case["protein_id"], case["go_id"]
            mass = localization.window_responsibilities(capture)
            extract.require(np.array_equal(mass, capture["combined_window_weights"])
                            and choose_window(capture["windows"], mass) == capture["selected_window_index"],
                            "Cached window weight or selection differs from the scorer evidence")
            for group, (alternatives, records) in groups[case_id].items():
                extract.require({int(row["protein_length"]) for row in records} == {capture["protein_length"]}
                                and len({row["sequence_sha256"] for row in records}) == 1,
                                f"Reference sequence identity failed for {branch}/{pid}/{go}")
                result = evaluate_pair(capture, alternatives)
                rows.append({
                    "branch": branch, "protein_id": pid, "go_id": go, "evidence_group": group,
                    "reference_alternatives": json.dumps(alternatives, separators=(",", ":")),
                    "reference_sources": json.dumps(sorted({(row["source"], row["record_id"]) for row in records})),
                    "protein_length": capture["protein_length"], "raw_go_score": capture["score_replayed"],
                    "model_input_shared_mapping": any(row["model_input_overlap"] == "shared_mapping" for row in records),
                    "general_label_shared_mapping": any(row["general_label_overlap"] == "shared_mapping" for row in records),
                    **result,
                })
                if group in wanted and case_id in wanted[group][1]:
                    example = examples.setdefault(group, {"branch": branch, "protein_id": pid,
                                                          "selection_rule": wanted[group][2], "rows": []})
                    example["rows"].append({
                        "go_id": go, "protein_length": capture["protein_length"], "references": alternatives,
                        "windows": [[row["start"], row["end"]] for row in capture["windows"]],
                        "weights": capture["combined_window_weights"],
                        "selected": [result["selected_window_start"], result["selected_window_end"]],
                    })
    extract.require(observed == set(by_id), "Missing cached window pairs")
    return rows, examples


def verify_aggregation(pairs, proteins, summary):
    pair_index = defaultdict(list)
    for row in pairs:
        pair_index[row["branch"], row["evidence_group"], row["protein_id"]].append(row)
    protein_index = defaultdict(list)
    for row in proteins:
        key = row["branch"], row["evidence_group"], row["protein_id"]
        source = pair_index[key]
        threshold = row["threshold"]
        hits = sum(item["model_overlap"] >= threshold / 100 for item in source)
        extract.require(len(source) == row["n_go"] and hits == row["model_hits"]
                        and int(hits > len(source) / 2) == row["model_majority"], "Protein aggregation check failed")
        protein_index[row["branch"], row["evidence_group"], threshold].append(row)
    for row in summary:
        values = protein_index[row["branch"], row["evidence_group"], row["threshold"]]
        extract.require(len(values) == row["n_proteins"] and sum(item["n_go"] for item in values) == row["n_pairs"],
                        "Branch aggregation check failed")
        if values:
            keys = ("model_majority", "random_majority_probability", "majority_difference", "overlap_difference")
            for key in keys:
                mean = 100 * sum(item[key] for item in values) / len(values)
                extract.require(abs(mean - row[f"{key}_pct"]) <= 1e-8, "Summary mean verification failed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parsed = parser.parse_args(argv)
    config = read_json(parsed.config)
    import importlib.util
    extract.require(importlib.util.find_spec("matplotlib") is not None, "Install Matplotlib in the reporting Python environment")
    extract.require(config["reference_grouping_policy"] == "source_record_max_overlap_v1",
                    "Unsupported reference grouping policy")
    out = Path(config["output_dir"]).expanduser().resolve()
    cache = Path(config["window_cache_dir"]).expanduser().resolve()
    extract.require(not out.exists() and not cache.is_relative_to(out),
                    "Use a new report directory and a separate reusable cache directory")
    repeats = config["bootstrap_repeats"]
    seed = config["seed"]
    preflight_batches = config["preflight_batches"]
    extract.require(type(repeats) is int and repeats >= 2 and type(seed) is int and seed >= 0
                    and type(preflight_batches) is int and preflight_batches >= 1, "Invalid bootstrap or preflight config")
    references = Path(config["references"])
    source_audit_path = Path(config["reference_audit"])
    sequence_audit = Path(config["sequence_audit"])
    excluded_path = Path(config["reference_exclusions"])
    source_status_path = config.get("reference_search_status")
    scan_status_path = Path(config["interpro_scan_status"]) if config.get("interpro_scan_status") else None
    paths = [references, source_audit_path, sequence_audit, excluded_path]
    if source_status_path:
        paths.append(Path(source_status_path))
    if scan_status_path and scan_status_path.is_file():
        paths.append(scan_status_path)
    required = list(paths)
    for branch in BRANCHES:
        info = config["branches"][branch]
        required.extend(Path(info["raw_dir"]) / name for name in (
            "evaluation_manifest.json", "evaluation_data.npz", "metrics.json", "scores_raw.npy",
            "protein_ids.json", "go_ids.json",
        ))
        required.extend(Path(info["cohort_dir"]) / name for name in (
            "split_audit.json", "general_test_proteins.tsv", "general_test_positive_pairs.tsv",
        ))
        if info.get("config_source"):
            required.append(Path(info["config_source"]))
    missing_inputs = [str(path) for path in required if not path.is_file()]
    if missing_inputs:
        raise SystemExit("Missing report inputs:\n" + "\n".join(missing_inputs))
    input_hashes = {str(path.resolve()): extract.sha256(path) for path in paths}
    seq_rows = read_json(sequence_audit)["branches"]
    reference_audit = read_json(source_audit_path)
    sequence_hash = input_hashes[str(sequence_audit.resolve())]
    extract.require(reference_audit["input_sha256"].get(str(sequence_audit.resolve())) == sequence_hash
                    or sequence_hash in reference_audit["input_sha256"].values(),
                    "Sequence audit does not match the reference preparation inputs")
    statuses = read_status_table(source_status_path)
    interpro_status = {}
    if scan_status_path and scan_status_path.is_file():
        for branch, protein, status in read_tsv(scan_status_path, ("branch", "protein_id", "status")):
            extract.require(branch in BRANCHES and (branch, protein) not in interpro_status
                            and status in {"verified_scan", "sequence_mismatch", "scan_unverified"},
                            f"Invalid InterPro scan status: {branch}/{protein}")
            interpro_status[branch, protein] = status
    upstream_exclusions = list(read_tsv_allow_blank(excluded_path))

    coverage, audits, cache_info, examples = {}, {}, {}, {}
    pair_rows, missing, exclusions = [], [], []
    for branch in BRANCHES:
        info = config["branches"][branch]
        raw = load_evaluation(info["raw_dir"])
        extract.require(raw["metrics"]["branch"] == branch and raw["metrics"]["mode"] == "general",
                        f"{branch}: wrong RAW evaluation")
        positives, counts, split = check_cohort(branch, Path(info["cohort_dir"]), raw)
        cases, references_by_pair = localization.read_references(references, branch, raw)
        groups, rejected = build_reference_groups(cases, references_by_pair)
        for pid, go, group, source, record, reason in rejected:
            exclusions.append({"branch": branch, "protein_id": pid, "go_id": go,
                               "evidence_type": group, "source": source, "record_id": record, "reason": reason, "detail": ""})
        applicable = {(pid, go, group) for pid, go, group, *_ in rejected}
        applicable.update((row["protein_id"], row["go_id"], row["evidence_type"])
                          for row in upstream_exclusions if row["branch"] == branch and row["go_id"]
                          and row["reason"] != "entry_type_outside_domain_or_site")
        coverage[branch], gaps = coverage_rows(branch, positives, counts, cases, groups, applicable,
                                              statuses, seq_rows[branch], interpro_status)
        observed_pairs = len(cases)
        extract.require(reference_audit["branches"][branch]["union"]["n_positive_pairs"] == observed_pairs
                        and reference_audit["branches"][branch]["n_general_positive_pairs"] == len(positives),
                        f"{branch}: reference table differs from the preparation audit")
        missing.extend(gaps)
        cases = [case for case in cases if case["case_id"] in groups]
        args = SimpleNamespace(branch=branch, root=Path(config["data_root"]),
                               repo_root=Path(config["repo_root"]), device=info.get("device", "cuda:0"),
                               checkpoint=info.get("checkpoint"), config_source=info.get("config_source"))
        window_file, manifest = cache_windows(cache / branch.lower(), raw, cases, args, preflight_batches)
        rows, examples[branch] = extract_pair_rows(branch, window_file, cases, groups)
        pair_rows.extend(rows)
        cache_info[branch] = {"path": str(window_file), **{key: value for key, value in manifest.items() if key != "signature"}}
        audits[branch] = {
            "raw_dir": str(raw["eval_dir"]), "cohort_dir": counts["cohort_dir"],
            "raw_manifest_sha256": raw["source_manifest_sha256"], "raw_files_sha256": raw["source_files_sha256"],
            "checkpoint_sha256": raw["metrics"]["checkpoint_sha256"], "go_bank_sha256": raw["metrics"]["bank_sha256"],
            "split_audit": str(counts["split_audit"]), "split_audit_sha256": extract.sha256(counts["split_audit"]),
            "split_verified_disjoint": split["verified_disjoint"], "split_issues": split["run_audit"]["issues"],
            "split_intersections": {key: value["count"] for key, value in split["intersections"].items()},
            "window_capture": cache_info[branch],
        }
    for path, digest in input_hashes.items():
        extract.require(extract.sha256(path) == digest, f"Input changed during the report run: {path}")
    proteins = protein_statistics(pair_rows)
    summary = summarize(proteins, coverage, BRANCHES, ANALYSIS_GROUPS, seed, repeats)
    for row in summary:
        pairs = [item for item in pair_rows if item["branch"] == row["branch"] and item["evidence_group"] == row["evidence_group"]]
        extract.require(len(pairs) == row["n_pairs"] == coverage[row["branch"]][row["evidence_group"]]["n_pairs_with_reference"],
                        "Localization and coverage pair counts differ")
        row["n_single_random_option_pairs"] = sum(item["single_random_option"] for item in pairs)
        row["n_shared_mapping_pairs"] = sum(item["model_input_shared_mapping"] or item["general_label_shared_mapping"] for item in pairs)
    verify_aggregation(pair_rows, proteins, summary)

    from src.reports.localization_report_artifacts import make_artifacts

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".report-", dir=out.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        write_json(stage / "analysis_config.json", config)
        write_json(stage / "analysis_manifest.json", {
            "config_sha256": extract.sha256(parsed.config), "inputs_sha256": input_hashes, "branches": audits,
            "reference_preparation_inputs_sha256": reference_audit["input_sha256"],
            "bootstrap": {"seed": seed, "repeats": repeats, "confidence": 0.95, "unit": "protein"},
            "reference_policy": "Group fragments only by source record. Deduplicate geometrically identical alternatives. "
                                "Use maximum overlap across alternatives for model and random windows. "
                                "All-singleton experimental and non-domain site records use distinct residues. "
                                "Mixed experimental records are excluded as ambiguous.",
            "score_policy": "Strictly original RAW scorer. Mix valid-window segment softmax weights with recorded gate. "
                            "Pick the earliest start on exact ties. Parent correction is zero for B3-FA.",
            "thresholds_percent": THRESHOLDS,
            "source_search_audit_supplied": bool(source_status_path),
            "interpro_scan_status_available": bool(interpro_status),
        })
        write_rows(stage / "pair_results.tsv", pair_rows, PAIR_FIELDS)
        write_rows(stage / "protein_results.tsv", proteins, PROTEIN_FIELDS)
        write_rows(stage / "branch_summary.tsv", summary)
        write_rows(stage / "coverage.tsv", [
            {"branch": branch, "evidence_group": group, "n_general_proteins": totals["n_general_proteins"],
             "n_general_positive_pairs": totals["n_general_positive_pairs"],
             "n_general_positive_go_terms": totals["n_general_positive_go_terms"],
             "n_pairs_in_both_evidence_groups": totals["n_pairs_in_both_evidence_groups"], **totals[group]}
            for branch, totals in coverage.items() for group in ANALYSIS_GROUPS])
        write_rows(stage / "missing_reference_pairs.tsv", missing, ("branch", "evidence_group", "protein_id", "go_id", "reason"))
        write_rows(stage / "excluded_reference_candidates.tsv", [*upstream_exclusions, *exclusions], EXCLUSION_FIELDS)
        write_json(stage / "heatmap_examples.json", examples)
        make_artifacts(stage, summary, proteins, examples, audits, config)
        stage.rename(out)
    print(f"[SAVED] {out}", flush=True)


EXCLUSION_FIELDS = ("branch", "protein_id", "go_id", "evidence_type", "source", "record_id", "reason", "detail")
PAIR_FIELDS = ("branch", "protein_id", "go_id", "evidence_group", "reference_alternatives", "reference_sources",
               "protein_length", "raw_go_score", "model_input_shared_mapping", "general_label_shared_mapping",
               "selected_window_start", "selected_window_end", "selected_window_length", "selected_window_weight",
               "model_overlap", "random_expected_overlap", "n_windows", "n_random_windows", "single_random_option",
               *(field for t in THRESHOLDS for field in (f"model_hit_{t}", f"random_hit_probability_{t}")))
PROTEIN_FIELDS = ("branch", "evidence_group", "protein_id", "threshold", "n_go", "model_mean_overlap",
                  "random_mean_overlap", "overlap_difference", "model_hits", "model_hit_fraction",
                  "model_majority", "random_majority_probability", "majority_difference")


def read_tsv_allow_blank(path):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        extract.require(reader.fieldnames == list(EXCLUSION_FIELDS), f"Unexpected reference exclusion schema: {path}")
        yield from reader


if __name__ == "__main__":
    main()
