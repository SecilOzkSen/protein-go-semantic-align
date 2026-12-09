"""Prepare traceable General reference regions and report coverage by branch.

Inputs are the benchmark sequence export, InterProScan 5 XML (with integrated
InterPro entries), a versioned InterPro2GO file and curated experimental TSV.
See --help for the TSV schema. Coordinates are 1-based and inclusive.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from src.evaluation.mzsgo_saved_retrieval import sha256_file
from src.mzsgo_fa_case_study.select_cases import canonical_go
from src.reports.extract_general_benchmark_sequences import read_source_sequences
from src.reports.summarize_general_test_cohorts import BRANCHES, add_cohort_arguments, load_cohort, read_tsv


EXPERIMENTAL = "experimental_region"
INTERPRO = "interpro2go_derived"
GROUPS = (EXPERIMENTAL, INTERPRO)
MATCH_COLUMNS = ("protein_id", "go_id", "start", "end", "source", "record_id")
EXPERIMENT_COLUMNS = (
    "protein_id", "accession", "go_id", "start", "end", "sequence_sha256",
    "source", "record_id", "publication", "go_region_link", "assessment",
)
REFERENCE_COLUMNS = (*MATCH_COLUMNS, "branch", "evidence_type", "go_region_link",
                     "publication", "accession", "sequence_sha256", "protein_length",
                     "interpro_id", "entry_type", "matched_residues", "matched_protein_fraction",
                     "model_input_overlap", "general_label_overlap",
                     "model_overlap_provenance", "label_overlap_provenance")


def text_input(path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open(encoding="utf-8")


def sequence_hash(sequence):
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


def accession(protein):
    parts = protein.split("|")
    return parts[1] if len(parts) == 3 and parts[0] in {"sp", "tr"} else protein


def load_interpro2go(path):
    mapping = defaultdict(set)
    with text_input(path) as handle:
        for lineno, line in enumerate(handle, 1):
            line = line.strip()
            if not line or line.startswith("!"):
                continue
            hit = re.fullmatch(r"InterPro:(IPR[0-9]+)\s+.+\s+;\s+(GO:[0-9]{7})", line)
            if hit is None:
                raise ValueError(f"{path}:{lineno}: invalid InterPro2GO line")
            entry, go = hit.groups()
            mapping[entry].add(go)
    if not mapping:
        raise ValueError(f"No InterPro2GO mappings in {path}")
    return mapping


def load_label_links(path, pairs):
    """Extract exact InterPro2GO assertions from an actual upstream GAF."""
    links = defaultdict(set)
    with text_input(path) as handle:
        for lineno, line in enumerate(handle, 1):
            if line.startswith("!") or not line.strip():
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) < 15:
                raise ValueError(f"{path}:{lineno}: invalid GAF row")
            db, object_id, _, qualifier, go, references, _, with_from = fields[:8]
            form_id = fields[16] if len(fields) > 16 else ""
            protein = form_id.removeprefix("UniProtKB:") if form_id else object_id
            if (db != "UniProtKB" or "NOT" in qualifier.split("|")
                    or (protein, go) not in pairs or "GO_REF:0000002" not in references.split("|")):
                continue
            for entry in re.findall(r"(?:^|[|,])InterPro:(IPR[0-9]+)(?=$|[|,])", with_from):
                links[(protein, go, entry)].add(f"{path}:{lineno}")
    return links


def interpro_matches(path, sequences, verified_scans):
    """Yield integrated InterProScan 5 entries and their exact match fragments."""
    iterator = ET.iterparse(path, events=("start", "end"))
    _, root = next(iterator)
    namespace, _, tag = root.tag.rpartition("}")
    prefix = namespace + "}" if namespace else ""
    if tag != "protein-matches":
        raise ValueError(f"{path}: expected InterProScan 5 protein-matches XML")
    for event, protein in iterator:
        if event != "end" or protein.tag != prefix + "protein":
            continue
        ids = sorted({node.get("id") for node in protein.findall(prefix + "xref")} & sequences.keys())
        sequence = "".join((protein.findtext(prefix + "sequence") or "").split())
        for pid in ids:
            if sequence != sequences[pid]:
                yield pid, "", "", "", (), "interproscan_sequence_mismatch"
                continue
            verified_scans.add(pid)
            matches = protein.find(prefix + "matches")
            for match in matches if matches is not None else ():
                signature = match.find(prefix + "signature")
                entry = signature.find(prefix + "entry") if signature is not None else None
                if entry is None:
                    continue
                entry_id, kind = entry.get("ac", ""), entry.get("type", "").lower().replace("-", "_")
                locations = match.find(prefix + "locations")
                if locations is None or not len(locations):
                    yield pid, entry_id, kind, signature.get("ac", ""), (), "missing_interproscan_coordinates"
                    continue
                for location in locations:
                    fragments = location.find(prefix + "location-fragments")
                    parts = list(fragments) if fragments is not None and len(fragments) else [location]
                    try:
                        spans = tuple(sorted({(int(part.attrib["start"]), int(part.attrib["end"])) for part in parts}))
                        valid = all(1 <= start <= end <= len(sequence) for start, end in spans)
                    except (KeyError, ValueError):
                        spans, valid = (), False
                    yield (pid, entry_id, kind, signature.get("ac", ""), spans,
                           "" if valid else "interproscan_invalid_coordinates")
        root.remove(protein)


def coverage(pairs, records):
    result = {
        "n_general_test_proteins": len({pid for pid, _ in pairs}),
        "n_general_positive_go_terms": len({go for _, go in pairs}),
        "n_general_positive_pairs": len(pairs),
    }
    by_group = {group: {(row["protein_id"], row["go_id"]) for row in records
                        if row["evidence_type"] == group} for group in GROUPS}
    by_group["union"] = set.union(*by_group.values())
    for group, matched in by_group.items():
        result[group] = {
            "n_proteins": len({pid for pid, _ in matched}),
            "n_positive_go_terms": len({go for _, go in matched}),
            "n_positive_pairs": len(matched),
            "fraction_of_general_positive_pairs": len(matched) / len(pairs),
        }
    result["n_pairs_in_both_groups"] = len(by_group[EXPERIMENTAL] & by_group[INTERPRO])
    result["n_pairs_without_reference"] = len(pairs - by_group["union"])
    return result


def write_tsv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_cohort_arguments(parser)
    parser.add_argument("--benchmark-fasta", required=True, type=Path,
                        help="Verified general_benchmark.fasta from the sequence recovery script")
    parser.add_argument("--sequence-audit", type=Path,
                        help="Recovery audit (default: sequence_audit.json next to the export)")
    parser.add_argument("--interproscan-xml", required=True, type=Path, nargs="+")
    parser.add_argument("--interpro2go", required=True, type=Path)
    experimental = parser.add_mutually_exclusive_group(required=True)
    experimental.add_argument("--experimental-tsv", type=Path,
                              help=f"Curated TSV with columns {', '.join(EXPERIMENT_COLUMNS)}. "
                                   "Assessment is supported or ambiguous. Hash the source coordinate sequence as uppercase residues.")
    experimental.add_argument("--interpro-only", action="store_true",
                              help="Prepare preliminary InterPro references. Experimental coverage is not assessed.")
    parser.add_argument("--label-gaf", action="append", nargs=2, metavar=("BRANCH", "PATH"), default=[],
                        help="Use only a verified upstream source of that branch's General gold labels. Repeat for multiple inputs.")
    parser.add_argument("--model-links", type=Path,
                        help="Optional audited TSV of mappings used in model inputs: branch, interpro_id, go_id, provenance")
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args(argv)

    pairs, by_protein = {}, defaultdict(lambda: defaultdict(set))
    for branch in BRANCHES:
        pairs[branch], _ = load_cohort(getattr(args, f"{branch.lower()}_dir"), branch)
        for pid, go in pairs[branch]:
            by_protein[pid][branch].add(go)
    sequence_audit_path = args.sequence_audit or args.benchmark_fasta.with_name("sequence_audit.json")
    sequence_audit = json.loads(sequence_audit_path.read_text())
    if sequence_audit.get("exported_fasta_sha256") != sha256_file(args.benchmark_fasta):
        raise ValueError("Benchmark FASTA does not match the sequence recovery audit")
    sequences = {pid: seq for pid, seq in read_source_sequences(args.benchmark_fasta).items() if pid in by_protein}
    for pid, seq in sequences.items():
        for branch in by_protein[pid]:
            evidence = sequence_audit["branches"][branch].get(pid, {})
            if (evidence.get("status") != "matched_shard_source_and_length"
                    or evidence.get("embedding_length") != len(seq)):
                raise ValueError(f"{branch}/{pid}: lacks matching ESM-2 shard sequence provenance")
    hashes = {pid: sequence_hash(seq) for pid, seq in sequences.items()}
    interpro2go = load_interpro2go(args.interpro2go)

    label_links = defaultdict(set)
    for branch, filename in args.label_gaf:
        if branch not in pairs:
            raise ValueError(f"Unknown GAF branch: {branch}")
        source_pairs = {(accession(pid), go) for pid, go in pairs[branch]}
        for key, origins in load_label_links(Path(filename), source_pairs).items():
            label_links[(branch, *key)].update(origins)
    model_links = defaultdict(set)
    if args.model_links:
        for branch, entry, go, origin in read_tsv(args.model_links, ("branch", "interpro_id", "go_id", "provenance")):
            if branch not in pairs or not re.fullmatch(r"IPR[0-9]+", entry):
                raise ValueError(f"Invalid audited model input mapping: {branch}, {entry}")
            model_links[(branch, entry, canonical_go(go))].add(origin)

    references, ambiguous = {}, set()

    def accept(branch, pid, go, start, end, source, record_id, evidence_type, link,
               *, publication="", entry="", kind="", match_length=None):
        model = model_links.get((branch, entry, go), set())
        label = label_links.get((branch, accession(pid), go, entry), set())
        length = len(sequences[pid])
        row = {
            "protein_id": pid, "go_id": go, "start": start, "end": end, "source": source,
            "record_id": record_id, "branch": branch, "evidence_type": evidence_type,
            "go_region_link": link, "publication": publication, "accession": accession(pid),
            "sequence_sha256": hashes[pid], "protein_length": length, "interpro_id": entry,
            "entry_type": kind, "matched_residues": match_length,
            "matched_protein_fraction": match_length / length if match_length is not None else None,
            "model_input_overlap": "shared_mapping" if model else "unknown",
            "general_label_overlap": "shared_mapping" if label else "unknown",
            "model_overlap_provenance": " | ".join(sorted(model)),
            "label_overlap_provenance": " | ".join(sorted(label)),
        }
        references[tuple(row[column] for column in REFERENCE_COLUMNS)] = row

    experiments = () if args.interpro_only else read_tsv(args.experimental_tsv, EXPERIMENT_COLUMNS)
    for pid, external_id, go, start, end, digest, source, record, publication, link, assessment in experiments:
        go = canonical_go(go)
        if pid not in by_protein:
            continue
        branches = [branch for branch in by_protein[pid] if go in by_protein[pid][branch]]
        if not branches:
            ambiguous.add(("", pid, go, EXPERIMENTAL, source, record, "not_a_general_positive_pair", link))
            continue
        start, end = int(start), int(end)
        reason = ""
        if assessment != "supported":
            reason = "experimental_go_region_link_not_supported"
        elif external_id != accession(pid):
            reason = "accession_or_isoform_mismatch"
        elif pid not in hashes or digest.lower() != hashes[pid]:
            reason = "source_sequence_not_identical_to_benchmark"
        elif not 1 <= start <= end <= len(sequences[pid]):
            reason = "invalid_coordinates"
        for branch in branches:
            if reason:
                ambiguous.add((branch, pid, go, EXPERIMENTAL, source, record, reason, link))
            else:
                accept(branch, pid, go, start, end, source, record, EXPERIMENTAL, link,
                       publication=publication)

    verified_scans, scan_mismatches = set(), set()
    for path in args.interproscan_xml:
        source = f"InterProScan:{path.resolve()}"
        for pid, entry, kind, signature, spans, reason in interpro_matches(path, sequences, verified_scans):
            if reason == "interproscan_sequence_mismatch":
                scan_mismatches.add(pid)
            record = ":".join((entry, signature, ",".join(f"{start}-{end}" for start, end in spans)))
            for branch, positive in by_protein[pid].items():
                matching = positive & interpro2go.get(entry, set())
                if reason or not matching or not (kind == "domain" or kind == "site" or kind.endswith("_site")):
                    exclusion = reason or ("no_exact_positive_interpro2go_link" if not matching else "entry_type_outside_domain_or_site")
                    for go in sorted(matching) or [""]:
                        ambiguous.add((branch, pid, go, INTERPRO, source, record, exclusion, kind))
                    continue
                length = len({position for start, end in spans for position in range(start, end + 1)})
                for go in matching:
                    link = f"Sequence-identical InterProScan match {entry} ({signature}); explicit InterPro2GO link to {go}"
                    for start, end in spans:
                        accept(branch, pid, go, start, end, source, record, INTERPRO, link,
                               entry=entry, kind=kind, match_length=length)

    rows = sorted(references.values(), key=lambda row: tuple(str(row[key]) for key in REFERENCE_COLUMNS))
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=False)
    write_tsv(out / "reference_regions.tsv", REFERENCE_COLUMNS, rows)
    basic = sorted({tuple(row[column] for column in MATCH_COLUMNS) for row in rows})
    write_tsv(out / "reference_regions_for_matching.tsv", MATCH_COLUMNS,
              (dict(zip(MATCH_COLUMNS, row)) for row in basic))
    audit_columns = ("branch", "protein_id", "go_id", "evidence_type", "source", "record_id", "reason", "detail")
    write_tsv(out / "excluded_reference_candidates.tsv", audit_columns,
              (dict(zip(audit_columns, row)) for row in sorted(ambiguous)))
    write_tsv(out / "interpro_scan_status.tsv", ("branch", "protein_id", "status"), (
        {"branch": branch, "protein_id": pid,
         "status": ("verified_scan" if pid in verified_scans else "sequence_mismatch" if pid in scan_mismatches
                    else "scan_unverified")}
        for pid in sorted(by_protein) for branch in sorted(by_protein[pid])
    ))
    input_paths = [args.benchmark_fasta, sequence_audit_path, args.interpro2go, *args.interproscan_xml,
                   *(Path(path) for _, path in args.label_gaf)]
    if args.experimental_tsv:
        input_paths.append(args.experimental_tsv)
    if args.model_links:
        input_paths.append(args.model_links)
    report = {
        "input_sha256": {str(path.resolve()): sha256_file(path) for path in input_paths},
        "source_independence_policy": "Positive traceable matches are flagged as shared_mapping; other relationships are unknown.",
        "experimental_evidence_status": "not_assessed" if args.interpro_only else "curated_input_assessed",
        "union_includes": [INTERPRO] if args.interpro_only else list(GROUPS),
        "scope": "Complete General positives are the coverage denominators. Only accepted references enter region validation.",
        "sequence_source": "Use the recovered sequence export and its accompanying shard provenance audit.",
        "branches": {},
    }
    for branch in BRANCHES:
        branch_rows = [row for row in rows if row["branch"] == branch]
        test_proteins = {pid for pid, _ in pairs[branch]}
        report["branches"][branch] = {
            **coverage(pairs[branch], branch_rows),
            "n_general_test_proteins_without_verified_sequence": len(test_proteins - sequences.keys()),
            "n_general_test_proteins_with_verified_interproscan_input": len(test_proteins & verified_scans),
            "n_reference_records": len(branch_rows),
            "n_records_with_shared_model_mapping": sum(row["model_input_overlap"] == "shared_mapping" for row in branch_rows),
            "n_records_with_shared_general_label_mapping": sum(row["general_label_overlap"] == "shared_mapping" for row in branch_rows),
        }
        if args.interpro_only:
            summary = report["branches"][branch]
            summary[EXPERIMENTAL] = dict.fromkeys(summary[EXPERIMENTAL])
            summary["n_pairs_in_both_groups"] = None
    (out / "reference_coverage_by_evidence.json").write_text(json.dumps(report, indent=2) + "\n")
    coverage_columns = ("branch", "evidence_group", "n_general_positive_pairs", "n_proteins",
                        "n_positive_go_terms", "n_positive_pairs", "fraction_of_general_positive_pairs")
    write_tsv(out / "reference_coverage_by_evidence.tsv", coverage_columns, (
        {"branch": branch, "evidence_group": group,
         "n_general_positive_pairs": summary["n_general_positive_pairs"], **summary[group]}
        for branch, summary in report["branches"].items() for group in (*GROUPS, "union")
    ))


if __name__ == "__main__":
    main()
