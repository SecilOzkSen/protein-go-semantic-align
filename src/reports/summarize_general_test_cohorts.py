"""Report protein, positive GO and positive pair counts for MF, BP and CC.

Pass the three output directories from prepare_general_test_cohort. Counts use
the complete exported General cohorts, including any IDs flagged by the split
audit. The JSON report carries the audit's disjointness verdict for each branch.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from src.mzsgo_fa_case_study.select_cases import canonical_go


BRANCHES = ("MF", "BP", "CC")


def add_cohort_arguments(parser):
    for branch in BRANCHES:
        parser.add_argument(f"--{branch.lower()}-dir", required=True, type=Path,
                            help=f"{branch} output directory from prepare_general_test_cohort")


def read_tsv(path, columns):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        if next(reader, None) != list(columns):
            raise ValueError(f"{path}: expected TSV columns {', '.join(columns)}")
        for row in reader:
            if len(row) != len(columns) or any(not value or value != value.strip() for value in row):
                raise ValueError(f"{path}:{reader.line_num}: invalid TSV row")
            yield tuple(row)


def load_cohort(directory, branch):
    directory = directory.expanduser().resolve()
    audit_path = directory / "split_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if not isinstance(audit, dict) or audit.get("branch") != branch:
        raise ValueError(f"{audit_path}: expected an audit for {branch}")

    proteins = [protein for (protein,) in read_tsv(
        directory / "general_test_proteins.tsv", ("protein_id",))]
    protein_ids = set(proteins)
    if not proteins or len(proteins) != len(protein_ids):
        raise ValueError(f"{directory}: expected a nonempty list of unique test proteins")

    pairs = set()
    for protein, go in read_tsv(directory / "general_test_positive_pairs.tsv", ("protein_id", "go_id")):
        if (protein, go) in pairs:
            raise ValueError(f"{directory}: duplicate positive pair {protein}, {go}")
        if canonical_go(go) != go:
            raise ValueError(f"{directory}: expected canonical GO ID, got {go}")
        pairs.add((protein, go))
    if {protein for protein, _ in pairs} != protein_ids:
        raise ValueError(f"{directory}: positive pair proteins differ from the test protein list")
    if (audit.get("n_general_test_proteins") != len(protein_ids)
            or audit.get("n_unique_positive_pairs") != len(pairs)):
        raise ValueError(f"{directory}: cohort counts differ from {audit_path.name}")

    return pairs, {
        "cohort_dir": str(directory),
        "split_audit": str(audit_path),
        "split_verified_disjoint": audit.get("verified_disjoint"),
        "n_general_test_proteins": len(protein_ids),
        "n_unique_positive_go_terms": len({go for _, go in pairs}),
        "n_unique_positive_pairs": len(pairs),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_cohort_arguments(parser)
    parser.add_argument("--out", required=True, type=Path, help="New JSON report file")
    args = parser.parse_args(argv)

    report = {}
    for branch in BRANCHES:
        _, report[branch] = load_cohort(getattr(args, f"{branch.lower()}_dir"), branch)

    out = args.out.expanduser()
    with out.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
