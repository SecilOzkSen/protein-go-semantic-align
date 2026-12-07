"""Recover General sequences from the ESM-2 shards used by each RAW run.

Use the original RunPod paths. When a shard's source was moved, pass
--source-copy ORIGINAL_PATH LOCAL_PATH. The audit records whether the length
matches the stored residue span; the shard format does not contain a per-protein
sequence hash from embedding time.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re

from src.evaluation.mzsgo_saved_retrieval import sha256_file
from src.reports.summarize_general_test_cohorts import BRANCHES, add_cohort_arguments, load_cohort


def read_source_sequences(path):
    """Read FASTA-like records or a protein_id/sequence TSV by exact ID."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        first = handle.readline()
        if first.rstrip("\r\n") == "protein_id\tsequence":
            records = [line.rstrip("\r\n").split("\t") for line in handle if line.strip()]
        elif first.startswith(">"):
            pid, parts, records = first[1:].split()[0], [], []
            for line in handle:
                if line.startswith(">"):
                    records.append((pid, "".join(parts)))
                    pid, parts = line[1:].split()[0], []
                else:
                    parts.append(line)
            records.append((pid, "".join(parts)))
        else:
            raise ValueError(f"{path}: expected FASTA-like records or a protein_id/sequence TSV")
    sequences = {}
    for pid, raw in records:
        # Apply the same residue cleaning used by extract_mzsgo_esm2_overlap.
        sequence = re.sub(r"\s+|\d+", "", raw).upper().replace("-", "").replace(".", "").replace("_", "")
        sequence = sequence.removesuffix("*")
        sequence = re.sub(r"[^ACDEFGHIKLMNPQRSTVWYBXZOU]", "X", sequence)
        if not sequence or pid in sequences:
            raise ValueError(f"{path}: duplicate protein ID or empty sequence for {pid}")
        sequences[pid] = sequence
    return sequences


def recover_branch(proteins, store, source_copies, sequences_by_source):
    sequences, audit = {}, {}
    indices = sorted(store.glob("res_esm2_*.index.tsv")) or sorted(store.glob("res_esm2_*.index"))
    spans = defaultdict(list)
    for index in indices:
        stem = index.name.split(".")[0]
        metadata = index.with_name(stem + ".meta.json")
        data = index.with_name(stem + ".data.npy")
        with index.open() as handle:
            for line in handle:
                protein, start, end = line.strip().split("\t")
                if protein in proteins:
                    spans[protein].append((index, metadata, data, int(start), int(end)))
    for protein in sorted(proteins):
        entries = spans[protein]
        if len(entries) != 1:
            audit[protein] = {"status": "missing_embedding_span" if not entries else "ambiguous_embedding_span"}
            continue
        index, metadata_path, data, start, end = entries[0]
        info = {"embedding_index": str(index), "embedding_metadata": str(metadata_path),
                "embedding_length": end - start}
        audit[protein] = info
        try:
            metadata = json.loads(metadata_path.read_text())
            if not data.is_file() or not 0 <= start < end <= metadata["used_rows"]:
                raise ValueError("embedding data or valid residue span unavailable")
            original_source = metadata["source_fasta"]
            source = Path(source_copies.get(original_source, original_source)).expanduser().resolve()
            info.update(recorded_source=original_source, source_read=str(source))
            if source not in sequences_by_source:
                sequences_by_source[source] = (read_source_sequences(source), sha256_file(source))
            source_sequences, source_hash = sequences_by_source[source]
            sequence = source_sequences[protein]
            if len(sequence) != end - start:
                raise ValueError("sequence length differs from stored residue span")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            info.update(status="sequence_unverified", reason=str(exc))
            continue
        info.update(status="matched_shard_source_and_length", source_sha256=source_hash)
        sequences[protein] = sequence
    return sequences, audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_cohort_arguments(parser)
    parser.add_argument("--source-copy", nargs=2, action="append", default=[])
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args(argv)

    combined, audits, sources, stores = defaultdict(set), {}, {}, {}
    for branch in BRANCHES:
        directory = getattr(args, f"{branch.lower()}_dir").expanduser().resolve()
        pairs, _ = load_cohort(directory, branch)
        split_audit = json.loads((directory / "split_audit.json").read_text())
        run_info = split_audit["run_audit"]
        manifest_path = Path(run_info["run_manifest"]["path"])
        if run_info["status"] != "matched_to_archive" or sha256_file(manifest_path) != run_info["run_manifest"]["sha256"]:
            raise ValueError(f"{branch}: the recorded training run manifest could not be verified")
        config = json.loads(manifest_path.read_text())["config"]
        annotation_path = Path(split_audit["general_annotation_path"])
        expected_tail = ("processed", branch.lower(), f"pid_to_go_general_test_{branch.lower()}.json")
        if not annotation_path.is_absolute() or annotation_path.parts[-3:] != expected_tail:
            raise ValueError(f"{branch}: evaluation root could not be recovered from {annotation_path}")
        scoring_root = annotation_path.parents[2]
        recorded_root = Path(config["root"]).expanduser().resolve()
        store = Path(config["embed_dir_res"]).expanduser()
        if not store.is_absolute():
            store = scoring_root / store
        elif store.is_relative_to(recorded_root):
            store = scoring_root / store.relative_to(recorded_root)
        stores[branch] = str(store)
        sequences, audits[branch] = recover_branch(
            {protein for protein, _ in pairs}, store, dict(args.source_copy), sources)
        for protein, sequence in sequences.items():
            combined[protein].add(sequence)

    # A single sequence can be exported only if all scored occurrences agree.
    for protein in list(combined):
        observations = [audit[protein] for audit in audits.values() if protein in audit]
        if len(combined[protein]) != 1 or any(row["status"] != "matched_shard_source_and_length" for row in observations):
            del combined[protein]
            for row in observations:
                if row["status"] == "matched_shard_source_and_length":
                    row["status"] = "cross_branch_sequence_not_confirmed"

    args.out_dir.mkdir(parents=True, exist_ok=False)
    fasta = args.out_dir / "general_benchmark.fasta"
    with fasta.open("w") as handle:
        for protein, sequences in sorted(combined.items()):
            handle.write(f">{protein}\n{next(iter(sequences))}\n")
    (args.out_dir / "sequence_audit.json").write_text(json.dumps({
        "verification": "Exact benchmark ID in the recorded shard source, cleaned as for embedding, plus residue-span length",
        "embedding_time_sequence_hash_available": False,
        "exported_fasta_sha256": sha256_file(fasta),
        "residue_embedding_stores": stores,
        "branches": audits,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
