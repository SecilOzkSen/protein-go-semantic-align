"""Match independently documented GO-specific regions to General positives.

Supply a UTF-8 reference TSV with the header
protein_id, go_id, start, end, source, record_id (tab-separated in that order).
Each record must already link the GO function to the stated region using
independent evidence, with inclusive 1-based coordinates on the benchmark
sequence. Use benchmark protein IDs and record the external source and record
identifier. The script matches those supplied assertions and retains their
provenance. A feature with no independently established GO link is insufficient.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import NamedTuple

from src.evaluation.mzsgo_saved_retrieval import sha256_file
from src.mzsgo_fa_case_study.select_cases import canonical_go
from src.reports.summarize_general_test_cohorts import (
    BRANCHES,
    add_cohort_arguments,
    load_cohort,
    read_tsv,
)


class ReferenceRegion(NamedTuple):
    protein_id: str
    go_id: str
    start: int
    end: int
    source: str
    record_id: str


def load_reference_regions(path):
    regions = set()
    n_rows = 0
    for protein, go, start, end, source, record_id in read_tsv(path, ReferenceRegion._fields):
        first, last = int(start), int(end)
        if not 1 <= first <= last:
            raise ValueError(f"{path}: invalid coordinates for {protein}, {go}, {record_id}")
        regions.add(ReferenceRegion(protein, canonical_go(go), first, last, source, record_id))
        n_rows += 1
    return regions, n_rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_cohort_arguments(parser)
    parser.add_argument("--references", required=True, type=Path, help="Independent GO-specific region TSV")
    parser.add_argument("--out-dir", required=True, type=Path, help="New directory for matches and coverage")
    args = parser.parse_args(argv)

    reference_path = args.references.expanduser().resolve()
    reference_hash = sha256_file(reference_path)
    regions, n_rows = load_reference_regions(reference_path)
    if sha256_file(reference_path) != reference_hash:
        raise ValueError(f"Reference TSV changed while it was being read: {reference_path}")

    counts = {}
    matched_by_branch = {}
    matched_anywhere = set()
    for branch in BRANCHES:
        pairs, summary = load_cohort(getattr(args, f"{branch.lower()}_dir"), branch)
        matched = {region for region in regions if (region.protein_id, region.go_id) in pairs}
        matched_pairs = {(region.protein_id, region.go_id) for region in matched}
        counts[branch] = {
            **summary,
            "n_proteins_with_reference": len({protein for protein, _ in matched_pairs}),
            "n_positive_go_terms_with_reference": len({go for _, go in matched_pairs}),
            "n_positive_pairs_with_reference": len(matched_pairs),
            "n_matched_reference_records": len(matched),
        }
        matched_by_branch[branch] = sorted(matched)
        matched_anywhere.update(matched)

    report = {
        "references_path": str(reference_path),
        "references_sha256": reference_hash,
        "n_reference_input_rows": n_rows,
        "n_unique_reference_records": len(regions),
        "n_reference_records_outside_all_general_positive_pairs": len(regions - matched_anywhere),
        "protein_id_matching": "Exact, case-sensitive benchmark protein ID; no accession or isoform conversion",
        "go_id_matching": "Exact General positive GO ID after numeric formatting; no ontology propagation",
        "reference_coordinates": "1-based inclusive on the benchmark sequence as supplied",
        "branches": counts,
    }

    out = args.out_dir.expanduser()
    out.mkdir(parents=True, exist_ok=False)
    with (out / "matched_reference_regions.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("branch", *ReferenceRegion._fields))
        for branch, matched in matched_by_branch.items():
            writer.writerows((branch, *record) for record in matched)
    (out / "reference_coverage.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
