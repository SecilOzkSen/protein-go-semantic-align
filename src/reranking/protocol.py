"""Audited MF split identities, GO order and references for reranking."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Mapping

from src.reranking.config import Config


SplitName = Literal["train", "validation", "general"]


@dataclass(frozen=True)
class Protocol:
    split: SplitName
    protein_ids: tuple[str, ...]
    go_ids: tuple[int, ...]
    bank_rows: tuple[int, ...]
    source_references: Mapping[str, frozenset[int]]
    references: Mapping[str, frozenset[int]]
    manifest: dict[str, Any]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _read_json(path: Path) -> Any:
    def unique(items):
        result = {}
        for key, value in items:
            _require(key not in result, f"Duplicate JSON key in {path}: {key}")
            result[key] = value
        return result

    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)


def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _order_digest(ids: tuple[int, ...] | tuple[str, ...]) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def _disjoint(train: tuple[str, ...], validation: tuple[str, ...],
              general: tuple[str, ...] | None) -> dict[str, int]:
    splits = {"train": train, "validation": validation}
    if general is not None:
        splits["general"] = general
    for name, ids in splits.items():
        _require(bool(ids) and len(ids) == len(set(ids))
                 and all(isinstance(pid, str) and pid and pid == pid.strip() for pid in ids),
                 f"Invalid, empty or duplicate protein IDs in {name}")
    counts = {}
    for left, right in combinations(splits, 2):
        common = set(splits[left]).intersection(splits[right])
        counts[f"{left}_and_{right}"] = len(common)
        _require(not common, f"Protein overlap {left}/{right}: {len(common)}, examples={sorted(common)[:10]}")
    return counts


def _bank_rows(go_ids: tuple[int, ...], bank_ids: tuple[int, ...]) -> tuple[int, ...]:
    _require(len(go_ids) == len(set(go_ids)), "Duplicate candidate GO ID")
    lookup = {go: row for row, go in enumerate(bank_ids)}
    _require(len(lookup) == len(bank_ids), "Duplicate GO ID in bank")
    missing = set(go_ids) - lookup.keys()
    _require(not missing, f"Candidate GO IDs missing from bank: {sorted(missing)[:10]}")
    return tuple(lookup[go] for go in go_ids)


def _verify_order(ids: tuple[int, ...], count: int, digest: str, name: str) -> None:
    _require(len(ids) == count and _order_digest(ids) == digest, f"{name} GO count or order differs from recorded identity")


def _development_references(labels, train, validation, active, go_int):
    raw, duplicates = {}, {}
    for pid in (*train, *validation):
        values = labels.get(pid)
        _require(isinstance(values, list) and bool(values), f"Missing or empty positive list: {pid}")
        normalized = frozenset(go_int(value) for value in values)
        _require(normalized <= active, f"Positive outside the active GO universe: {pid}")
        raw[pid] = normalized
        duplicates[pid] = len(values) - len(normalized)
    observed = frozenset().union(*(raw[pid] for pid in train))
    effective = {pid: raw[pid] & observed for pid in validation}
    _require(all(effective.values()), "Validation filtering left a protein without positives")
    return raw, effective, duplicates


def build_protocol(cfg: Config, split: SplitName, *, audit_general: bool = True) -> Protocol:
    """Audit a split, optionally omitting General sidecars for budget selection."""
    _require(split in ("train", "validation", "general"), f"Unsupported protocol split: {split}")
    _require(audit_general or split == "validation", "Only validation may omit the General identity audit")

    import torch
    from src.ablations.b3_frequency_infonce.data import go_int, read_go_ids, read_protein_ids

    sources: dict[str, dict[str, str]] = {}

    def verify(name: str, path: Path, expected: str) -> Path:
        actual = _digest(path)
        _require(actual == expected, f"SHA256 mismatch for {name}: {path}")
        sources[name] = {"path": str(path), "sha256": actual}
        return path

    run = _read_json(verify("run_manifest", cfg.checkpoint.run_manifest, cfg.checkpoint.run_manifest_sha256))
    config, data = run["config"], run["data"]
    _require(config["ablation_id"] == "B3-FA" and config["branch"] == data["branch"] == "MF",
             "Expected the MF B3-FA run manifest")
    recorded = data["input_sha256"]

    def training_input(name: str, path: Path, expected: str) -> Path:
        _require(recorded[name] == expected, f"{name} differs from the training manifest")
        return verify(name, path, expected)

    def relocated(key: str) -> Path:
        path = Path(config[key])
        if not path.is_absolute():
            return cfg.paths.data_root / path
        root = Path(config["root"])
        return cfg.paths.data_root / path.relative_to(root) if path.is_relative_to(root) else path

    train = tuple(read_protein_ids(training_input("train_ids", cfg.split.train_ids, cfg.split.train_ids_sha256)))
    validation = tuple(read_protein_ids(training_input(
        "val_ids", cfg.split.validation_ids, cfg.split.validation_ids_sha256)))
    _require((len(train), len(validation)) == (data["n_train_proteins"], data["n_val_proteins"]),
             "Train or validation protein count differs from the run manifest")

    raw_dir = cfg.paths.general_raw_dir
    general, general_go = None, ()
    if audit_general:
        archive = _read_json(verify("general_raw_manifest", raw_dir / "evaluation_manifest.json",
                                    cfg.retrieval.general_raw_manifest_sha256))
        _require(archive["format"] == "mzsgo_fa_general_eval_v1" and archive["branch"] == "MF"
                 and archive["checkpoint_sha256"] == cfg.checkpoint.sha256,
                 "General archive is not bound to the configured checkpoint")
        files = archive["files"]
        metrics = _read_json(verify("general_metrics", raw_dir / "metrics.json", files["metrics.json"]))
        _require(metrics["branch"] == "MF" and metrics["mode"] == "general" and metrics["model"] == "B3-FA"
                 and metrics["checkpoint_sha256"] == cfg.checkpoint.sha256
                 and metrics["bank_sha256"] == cfg.retrieval.general_bank_sha256,
                 "General metrics disagree with the configured checkpoint or bank")
        general = tuple(_read_json(verify("general_protein_ids", raw_dir / "protein_ids.json", files["protein_ids.json"])))
        _require(len(general) == archive["n_proteins"] == metrics["n_proteins"], "General protein count mismatch")
        general_go = tuple(map(go_int, _read_json(verify("general_go_ids", raw_dir / "go_ids.json", files["go_ids.json"]))))
        _verify_order(general_go, cfg.retrieval.general_go_count, cfg.retrieval.general_go_ids_sha256, "General")
        _require(len(general_go) == archive["n_candidates"] == metrics["n_candidates"],
                 "General candidate count differs from the archive")
    intersections = _disjoint(train, validation, general)

    canonical = relocated("go_text_path")
    verify("canonical_text", canonical, recorded["canonical_text"])
    if audit_general and cfg.tokens:
        verify("pilot_token_text", cfg.tokens.go_text, cfg.tokens.go_text_sha256)
    candidates = set(read_go_ids(verify("candidate_ids", relocated("branch_go_ids_path"), recorded["candidate_ids"])))
    temporal = set(read_go_ids(verify("temporal_ids", relocated("temporal_go_ids_path"), recorded["temporal_ids"])))
    _require(temporal <= candidates and temporal.isdisjoint(general_go), "Unexpected reserved GO term membership")
    active = tuple(sorted(candidates - temporal))
    _verify_order(active, cfg.retrieval.active_go_count, cfg.retrieval.active_go_ids_sha256, "Active")
    _verify_order(active, data["n_active_go"], data["active_go_ids_sha256"], "Training manifest active")
    base_path = training_input("frozen_bank", cfg.retrieval.train_bank, cfg.retrieval.train_bank_sha256)
    package = cfg.paths.repo_root / "src/ablations/b3_frequency_infonce"
    for filename in ("aligner.py", "config.py", "inference.py", "checkpoints.py", "data.py"):
        path = cfg.checkpoint.config_source if filename == "config.py" and cfg.checkpoint.config_source else package / filename
        verify(f"training_source/{filename}", path, run["source_sha256"][filename])
    sources["protocol_source"] = {"path": __file__, "sha256": _digest(Path(__file__))}

    annotations = verify("train_validation_annotations", cfg.split.train_validation_labels, recorded["annotations"])
    raw_refs, effective_val, duplicates = _development_references(
        _read_json(annotations), train, validation, set(active), go_int)
    val_before = sum(len(raw_refs[pid]) for pid in validation)
    val_after = sum(map(len, effective_val.values()))
    _require(data["validation_label_policy"] == "legacy_exclude_train_unobserved_positives"
             and (val_before, val_after) == (data["n_val_source_positive_pairs"], data["n_val_evaluated_positive_pairs"]),
             "Validation filter counts differ from the training manifest")
    _require(sum(len(raw_refs[pid]) for pid in train) == data["n_train_positive_pairs"],
             "Training positive count differs from the training manifest")

    if split == "general":
        from src.evaluation.mzsgo_saved_retrieval import load_artifacts

        saved = load_artifacts(raw_dir)
        _require(tuple(saved["protein_ids"]) == general and tuple(map(go_int, saved["go_ids"])) == general_go,
                 "General archive order changed while loading labels")
        sources["general_label_archive"] = {"path": str(raw_dir / "evaluation_data.npz"),
                                            "sha256": saved["input_sha256"]["evaluation_data.npz"]}
        go_ids, pids = general_go, general
        refs = {pid: frozenset(go for go, positive in zip(go_ids, row) if positive)
                for pid, row in zip(pids, saved["labels"])}
        annotation_path = Path(metrics["annotation_path"])
        scoring_root = annotation_path.parents[2]
        current_annotation = cfg.paths.data_root / annotation_path.relative_to(scoring_root)
        source = _read_json(verify("general_annotations", current_annotation, metrics["annotation_sha256"]))
        _require(set(source) == set(pids)
                 and all(isinstance(source[pid], list) and frozenset(map(go_int, source[pid])) == refs[pid]
                         for pid in pids),
                 "General annotation file disagrees with archived positive references")
        source_refs = refs
        n_duplicates = sum(len(source[pid]) - len(refs[pid]) for pid in pids)
        bank_path = verify("general_bank", cfg.retrieval.general_bank, cfg.retrieval.general_bank_sha256)
    else:
        go_ids, pids, bank_path = active, train if split == "train" else validation, base_path
        source_refs = {pid: raw_refs[pid] for pid in pids}
        refs = source_refs if split == "train" else effective_val
        n_duplicates = sum(duplicates[pid] for pid in pids)
    bank = torch.load(bank_path, map_location="cpu", weights_only=True)
    _require(bank["format"] == "mzsgo_frozen_segment_parent_v1", "Unexpected frozen GO bank format")
    bank_ids = tuple(map(go_int, bank["go_ids"]))
    expected = set(go_ids) | temporal
    _require(set(bank_ids) == expected, "Bank GO membership differs from the verified evaluation universe")
    if split == "general":
        _require(bank["metadata"]["base_bank_sha256"] == cfg.retrieval.train_bank_sha256,
                 "General bank refers to another base bank")
    rows = _bank_rows(go_ids, bank_ids)
    manifest = {
        "split": split, "checkpoint_sha256": cfg.checkpoint.sha256, "sources": sources,
        "n_proteins": len(pids), "n_go": len(go_ids), "go_order_sha256": _order_digest(go_ids),
        "protein_order_sha256": _order_digest(pids),
        "bank_go_order_sha256": _order_digest(bank_ids), "bank_rows_sha256": _order_digest(rows),
        "protein_intersections": intersections, "n_temporal_go_excluded": len(temporal),
        "n_source_positive_pairs": sum(map(len, source_refs.values())),
        "n_evaluated_positive_pairs": sum(map(len, refs.values())),
        "n_duplicate_annotation_go_entries_deduplicated": n_duplicates,
        "validation": {"label_policy": data["validation_label_policy"], "source_positive_pairs": val_before,
                       "evaluated_positive_pairs": val_after, "filtered_positive_pairs": val_before - val_after},
        "general_labels_opened": split == "general",
        "policies": {"duplicate_protein_or_candidate_id": "reject", "duplicate_go_annotations": "deduplicate",
                     "missing_or_empty_positive_reference": "reject", "reference_use": "separate_from_candidates"},
    }
    return Protocol(split, pids, go_ids, rows, MappingProxyType(source_refs), MappingProxyType(refs), manifest)
