"""Export and verify resumable MF Top-K caches on original scorer batches."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Iterator, Mapping

import numpy as np

from src.reranking.config import Config, resolve_variant
from src.reranking.protocol import Protocol, SplitName, _digest, _order_digest, _read_json, _require, build_protocol


_FORMAT = "mf-natural-topk-window-shards-v1"
BUDGET_LOCK_FORMAT = "mf-validation-k-lock-v2"
_LOCK_FIELDS = {"format", "split", "candidate_cache_id", "validation_complete_sha256", "k"}
_PAYLOADS = ("candidates.npz", "raw_scores.npy", "targets.json")
_CANDIDATE_FIELDS = ("go_ids", "ranks", "raw_scores", "starts", "ends", "valid_lengths", "weights", "padded_ends")


@dataclass(frozen=True)
class CandidateShard:
    split: SplitName
    protein_ids: tuple[str, ...]
    go_order: tuple[int, ...]
    padded_batch_length: int
    candidates: Mapping[str, np.ndarray]
    raw_scores: np.ndarray
    targets: Mapping | None


def _top_columns(scores: np.ndarray, k: int) -> np.ndarray:
    _require(scores.ndim == 2 and 0 < k <= scores.shape[1] and bool(np.isfinite(scores).all()),
             "Invalid full RAW score matrix or candidate budget")
    return np.argsort(-scores, axis=1, kind="stable")[:, :k]


def _json_bytes(data) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _write_json(path: Path, data) -> None:
    with path.open("wb") as handle:
        handle.write(_json_bytes(data) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def _atomic_json(path: Path, data) -> None:
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=path.parent) as directory:
        staged = Path(directory) / path.name
        _write_json(staged, data)
        staged.replace(path)


@contextmanager
def _exclusive(directory: Path):
    with (directory / ".writer.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _cache_id(cfg: Config) -> str:
    return resolve_variant(cfg, cfg.variant).candidate_cache_id


def _cache_path(cfg: Config, split: SplitName) -> Path:
    _require(split in ("train", "validation", "general"), f"Unsupported split: {split}")
    return cfg.paths.candidate_cache_dir / _cache_id(cfg) / split


def _locked_k(cfg: Config, split: SplitName, lock_path: Path | None) -> tuple[int, str | None]:
    if split != "general":
        _require(lock_path is None, "A validation K lock is only used for General")
        return max(cfg.sweep.ks), None
    _require(lock_path is not None, "General requires a validation K lock before opening test inputs")
    return load_budget_lock(cfg, lock_path)


def load_budget_lock(cfg: Config, lock_path: Path) -> tuple[int, str]:
    """Verify the common budget against the completed validation cache."""
    lock = _read_json(lock_path)
    version = lock.get("format")
    if version == BUDGET_LOCK_FORMAT:
        _require(lock.get("status") == "selected", "Validation stopped without locking a K")
        _require(lock.get("validation_split_sha256") == cfg.split.validation_ids_sha256
                 and lock.get("decision") == _budget_rule(cfg),
                 "Validation budget lock refers to another split or decision rule")
    _require(_LOCK_FIELDS <= set(lock) and lock["split"] == "validation"
             and (version == BUDGET_LOCK_FORMAT or (version == "mf-validation-k-lock-v1" and set(lock) == _LOCK_FIELDS))
             and lock["candidate_cache_id"] == _cache_id(cfg)
             and type(lock["k"]) is int and lock["k"] in cfg.sweep.ks, "Invalid validation K lock")
    validation_dir = _cache_path(cfg, "validation")
    complete = validation_dir / "complete.json"
    _require(_digest(complete) == lock["validation_complete_sha256"],
             "K lock does not refer to the completed validation cache")
    validation_path = validation_dir / "manifest.json"
    if version == BUDGET_LOCK_FORMAT:
        _require(lock.get("validation_manifest_sha256") == _digest(validation_path),
                 "Validation cache manifest differs from the K lock")
    validation_manifest = _read_json(validation_path)
    _require(validation_manifest["split"] == "validation"
             and validation_manifest["candidate_cache_id"] == _cache_id(cfg)
             and validation_manifest["k"] == max(cfg.sweep.ks)
             and validation_manifest["identity"]["selection_source_sha256"] == _selection_fingerprint()
             and validation_manifest["identity"]["raw_atol"] == cfg.checks.raw_atol,
             "Invalid or stale validation cache for K lock")
    _complete_parts(validation_dir, validation_manifest)
    return lock["k"], _digest(lock_path)


def _budget_rule(cfg: Config) -> dict:
    return {
        "ks": list(cfg.sweep.ks),
        "minimum_validation_recall": cfg.decision.minimum_validation_recall,
        "minimum_oracle_fmax_gap": cfg.decision.minimum_oracle_fmax_gap,
    }


def _batch_plan(protocol: Protocol, saved: dict) -> tuple[list[tuple[str, ...]], dict]:
    ids = protocol.protein_ids
    if protocol.split == "train":
        import torch
        from torch.utils.data import DataLoader

        # Match the training loader's sampler and dedicated generator at its first epoch.
        size, seed = saved["batch_size"], saved["seed"]
        loader = DataLoader(range(len(ids)), batch_size=size, shuffle=True, num_workers=0,
                            drop_last=False, generator=torch.Generator().manual_seed(seed))
        rows = [tuple(ids[int(index)] for index in batch) for batch in loader]
        policy = "first_epoch_train_sampler"
    else:
        size, seed = saved["eval_batch_size"], None
        rows = [ids[offset:offset + size] for offset in range(0, len(ids), size)]
        policy = "ordered_original_evaluation_batches"
    flattened = [pid for batch in rows for pid in batch]
    _require(len(flattened) == len(ids) and set(flattened) == set(ids), "Batch plan lost or duplicated proteins")
    return rows, {"policy": policy, "batch_size": size, "seed": seed,
                  "batch_plan_sha256": hashlib.sha256(_json_bytes(rows)).hexdigest()}


def _store_inventory(cfg: Config) -> tuple[list[Path], list[list]]:
    root = cfg.paths.residue_store
    indices = sorted(root.glob("res_esm2_*.index.tsv")) or sorted(root.glob("res_esm2_*.index"))
    _require(bool(indices), f"No ESM-2 shard indices in {root}")
    paths = []
    for index in indices:
        stem = index.name.split(".", 1)[0]
        paths.extend((index, root / f"{stem}.meta.json", root / f"{stem}.data.npy"))
    stamps = []
    for path in paths:
        stat = path.stat()
        stamps.append([path.name, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino, stat.st_dev])
    return paths, stamps


def _verify_store(cfg: Config, recorded_stamp: list | None) -> list:
    paths, stamps = _store_inventory(cfg)
    if stamps != recorded_stamp:
        # Same ordered fingerprint recipe as the MF02 RunPod inventory.
        inventory = [(path.name, _digest(path)) for path in paths]
        digest = hashlib.sha256(json.dumps(inventory, separators=(",", ":")).encode()).hexdigest()
        _require(digest == cfg.retrieval.residue_store_sha256, "ESM residue shard content differs from configured identity")
        _require(_store_inventory(cfg)[1] == stamps, "ESM residue shards changed during audit")
    return stamps


def _selection_fingerprint() -> str:
    from src.mzsgo_fa_case_study.extract import LocalEvidenceCapture, window_starts
    from src.reports.evaluate_general_region_localization import window_responsibilities
    from src.reports.localization_metrics import choose_window
    from src.reranking.retriever import _score_batch, score_batch
    from src.reranking.windows import _select_capture, select_windows
    from src.training.collate import ContrastiveEmbCollator

    hooks = (_top_columns, _batch_plan, _score_batch, score_batch, ContrastiveEmbCollator, LocalEvidenceCapture,
             window_starts, window_responsibilities, choose_window, _select_capture, select_windows)
    return hashlib.sha256("\n".join(inspect.getsource(hook) for hook in hooks).encode()).hexdigest()


def _identity(cfg, protocol, saved, batching, n_shards, k, lock_sha):
    sources = protocol.manifest["sources"]
    annotation = "general_annotations" if protocol.split == "general" else "train_validation_annotations"
    bank = "general_bank" if protocol.split == "general" else "frozen_bank"
    return {
        "format": _FORMAT, "candidate_cache_id": _cache_id(cfg), "split": protocol.split, "k": k,
        "k_lock_sha256": lock_sha, "checkpoint_sha256": cfg.checkpoint.sha256,
        "run_manifest_sha256": cfg.checkpoint.run_manifest_sha256, "bank_sha256": sources[bank]["sha256"],
        "annotation_sha256": sources[annotation]["sha256"],
        "source_protein_order_sha256": protocol.manifest["protein_order_sha256"],
        "go_order_sha256": protocol.manifest["go_order_sha256"],
        "bank_rows_sha256": protocol.manifest["bank_rows_sha256"],
        "residue_store_sha256": cfg.retrieval.residue_store_sha256,
        "runtime": {"torch": cfg.runtime.scorer_torch_version, "autocast": cfg.runtime.scorer_autocast,
                    "device_type": cfg.runtime.device.split(":")[0]},
        "scorer_window": {name: saved[name] for name in ("window_length", "window_stride", "mil_tau", "go_chunk_size")},
        "training_sources": {name: source["sha256"] for name, source in sources.items() if name.startswith("training_source/")},
        "selection_source_sha256": _selection_fingerprint(), "raw_atol": cfg.checks.raw_atol,
        "tie_rule": "descending RAW score; equal values retain audited GO column order",
        "window_tie_rule": "highest mixed responsibility; earliest start then earliest end",
        "n_shards": n_shards, "n_proteins": len(protocol.protein_ids), **batching,
    }


def _part_paths(directory: Path, n_shards: int) -> list[Path]:
    parts = [directory / f"part-{index:06d}" for index in range(n_shards)]
    unexpected = set(directory.glob("part-*")) - set(parts)
    _require(not unexpected, f"Unexpected cache shard names: {sorted(map(str, unexpected))}")
    return parts


def _complete_parts(directory: Path, manifest: dict) -> list[Path]:
    done = _read_json(directory / "complete.json")
    paths = _part_paths(directory, manifest["n_shards"])
    _require(done["manifest_sha256"] == _digest(directory / "manifest.json")
             and done["preflight_sha256"] == _digest(directory / "preflight.json")
             and list(done["parts"]) == [path.name for path in paths], "Invalid completion marker or missing shard")
    _require(_read_json(directory / "preflight.json")["passed"] is True,
             "Cache is missing a successful validation preflight")
    for path in paths:
        _require(_digest(path / "shard.json") == done["parts"][path.name], f"Shard descriptor changed: {path}")
        _part_hashes(path)
    return paths


def _part_hashes(path: Path) -> dict:
    descriptor = _read_json(path / "shard.json")
    _require(set(descriptor["files"]) == set(_PAYLOADS), f"Invalid cache shard files: {path}")
    for name, digest in descriptor["files"].items():
        _require(_digest(path / name) == digest, f"Cache shard SHA256 mismatch: {path / name}")
    return descriptor


def _targets(protocol: Protocol, pids: tuple[str, ...]) -> dict:
    return {pid: {"source": sorted(protocol.source_references[pid]),
                  "effective": sorted(protocol.references[pid])} for pid in pids}


def _read_part(path: Path, protocol: Protocol, pids: tuple[str, ...], stored_k: int,
               requested_k: int, include_targets: bool, *, verify_hashes: bool = True) -> CandidateShard:
    info = _part_hashes(path) if verify_hashes else _read_json(path / "shard.json")
    _require(info["split"] == protocol.split and info["part"] == path.name and info["n_proteins"] == len(pids),
             f"Cache shard identity mismatch: {path}")
    with np.load(path / "candidates.npz", allow_pickle=False) as archive:
        _require(set(archive.files) == {"protein_ids", *_CANDIDATE_FIELDS}, f"Invalid candidate fields: {path}")
        _require(tuple(archive["protein_ids"]) == pids, f"Cache shard protein rows differ from plan: {path}")
        arrays = {name: archive[name] for name in _CANDIDATE_FIELDS}
    raw = np.load(path / "raw_scores.npy", mmap_mode="r", allow_pickle=False)
    _require(raw.shape == (len(pids), len(protocol.go_ids)) and raw.dtype == np.float32
             and all(a.shape == (len(pids), stored_k) for a in arrays.values()), f"Unexpected shard array shape: {path}")
    columns = _top_columns(raw, stored_k)
    _require(np.array_equal(arrays["go_ids"], np.asarray(protocol.go_ids)[columns])
             and np.array_equal(arrays["raw_scores"], np.take_along_axis(raw, columns, axis=1))
             and np.all(arrays["ranks"] == np.arange(1, stored_k + 1)), f"Stored Top-K differs from full RAW rows: {path}")
    starts, ends, lengths, weights, padded = (arrays[name] for name in (
        "starts", "ends", "valid_lengths", "weights", "padded_ends"))
    _require(bool(((starts >= 0) & (lengths > 0) & (ends - starts == lengths)
                   & (ends <= padded) & (padded <= info["padded_batch_length"])).all())
             and bool((np.isfinite(weights) & (weights > 0) & (weights <= 1)).all()), f"Invalid window data: {path}")
    targets = _read_json(path / "targets.json") if include_targets else None
    if include_targets:
        _require(targets == _targets(protocol, pids), f"Targets differ from audited annotations: {path}")
    return CandidateShard(protocol.split, pids, protocol.go_ids, info["padded_batch_length"],
                          {name: a[:, :requested_k] for name, a in arrays.items()}, raw, targets)


def _publish_part(path: Path, protocol: Protocol, pids: tuple[str, ...], raw: np.ndarray,
                  arrays: dict, padded_length: int) -> None:
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=path.parent) as temporary:
        stage = Path(temporary) / "shard"
        stage.mkdir()
        for filename, save in (
            ("candidates.npz", lambda handle: np.savez(handle, protein_ids=np.asarray(pids), **arrays)),
            ("raw_scores.npy", lambda handle: np.save(handle, raw, allow_pickle=False)),
        ):
            with (stage / filename).open("wb") as handle:
                save(handle)
                handle.flush()
                os.fsync(handle.fileno())
        _write_json(stage / "targets.json", _targets(protocol, pids))
        _write_json(stage / "shard.json", {
            "split": protocol.split, "part": path.name, "n_proteins": len(pids), "padded_batch_length": padded_length,
            "files": {name: _digest(stage / name) for name in _PAYLOADS},
        })
        _require(not path.exists(), f"Shard already published: {path}")
        stage.rename(path)


def export_candidates(
    cfg: Config, split: SplitName, *, k_lock: Path | None = None, max_new_shards: int | None = None,
) -> Path:
    """Resume or export original-batch shards. Targets never participate in ranking."""
    from src.datasets.residue_store import ESMResidueStore
    from src.reranking.retriever import load_frozen, score_batch
    from src.reranking.windows import select_windows
    from src.training.collate import ContrastiveEmbCollator

    _require(max_new_shards is None or type(max_new_shards) is int and max_new_shards > 0,
             "max_new_shards must be positive")
    k, lock_sha = _locked_k(cfg, split, k_lock)
    directory = _cache_path(cfg, split)
    protocol = build_protocol(cfg, split)
    saved = _read_json(cfg.checkpoint.run_manifest)["config"]
    plan, batching = _batch_plan(protocol, saved)
    identity = _identity(cfg, protocol, saved, batching, len(plan), k, lock_sha)
    directory.mkdir(parents=True, exist_ok=True)
    with _exclusive(directory):
        manifest_path = directory / "manifest.json"
        if manifest_path.exists():
            manifest = _read_json(manifest_path)
            _require(manifest["identity"] == identity, f"Incompatible existing cache: {directory}")
            stamp = _verify_store(cfg, manifest["residue_store_stamp"])
        else:
            _require(not list(directory.glob("part-*")), "Shard files without a cache manifest")
            stamp = _verify_store(cfg, None)
            manifest = {"identity": identity, "residue_store_stamp": stamp,
                        "split": split, "candidate_cache_id": _cache_id(cfg), "k": k, "n_shards": len(plan)}
            _atomic_json(manifest_path, manifest)
        if (directory / "complete.json").exists():
            _complete_parts(directory, manifest)
            return directory
        paths = _part_paths(directory, len(plan))
        pending = []
        for path, pids in zip(paths, plan):
            if path.exists():
                _read_part(path, protocol, pids, k, k, True)
            else:
                pending.append((path, pids))

        if pending:
            retriever = load_frozen(cfg, split)
            _require(retriever.protocol.manifest == protocol.manifest, "Protocol changed between audit and scoring")
            _atomic_json(directory / "preflight.json", retriever.parity)
            store = ESMResidueStore(str(cfg.paths.residue_store), max_len=saved["max_len"],
                                    overlap=saved["overlap"], prefer_fp16=saved["fp16"])
            collate = ContrastiveEmbCollator()
            general_raw = None
            if split == "general":
                general_raw = np.load(cfg.paths.general_raw_dir / "scores_raw.npy", mmap_mode="r", allow_pickle=False)
                general_rows = {pid: row for row, pid in enumerate(protocol.protein_ids)}
            for path, pids in pending[:max_new_shards]:
                # The collator requires positives, but the frozen scorer consumes only embeddings and masks.
                batch = collate([{"protein_id": pid, "prot_emb": store.get(pid),
                                  "pos_go_ids": sorted(protocol.references[pid])} for pid in pids])
                _require(tuple(batch["protein_ids"]) == pids, "Original batch order changed in the collator")
                scores = score_batch(retriever, batch)
                raw = scores.detach().float().cpu().numpy()
                columns = _top_columns(raw, k)
                if general_raw is not None:
                    archived = general_raw[[general_rows[pid] for pid in pids]]
                    _require(np.allclose(raw, archived, atol=cfg.checks.raw_atol, rtol=0)
                             and np.array_equal(columns, _top_columns(archived, k)),
                             f"General RAW score or locked Top-K parity failed at {path.name}")
                go_ids = np.asarray(protocol.go_ids, dtype=np.int64)[columns]
                selected = select_windows(retriever, batch, go_ids, raw_scores=scores)
                _require([[window.go_id for window in row] for row in selected] == go_ids.tolist(),
                         "Selected windows changed natural candidate order")
                arrays = {"go_ids": go_ids, "ranks": np.broadcast_to(np.arange(1, k + 1), go_ids.shape),
                          "raw_scores": np.take_along_axis(raw, columns, axis=1)}
                for field, attribute in (("starts", "start"), ("ends", "end"), ("valid_lengths", "valid_length"),
                                         ("weights", "weight"), ("padded_ends", "padded_end")):
                    arrays[field] = np.asarray([[getattr(window, attribute) for window in row] for row in selected])
                _require(_store_inventory(cfg)[1] == stamp, "ESM residue store changed during export")
                _publish_part(path, protocol, pids, raw, arrays, int(batch["prot_emb_pad"].shape[1]))
                print(f"[MF06] {split} {path.name}: {len(pids)} proteins, K={k}", flush=True)
        if all(path.exists() for path in paths):
            _atomic_json(directory / "complete.json", {"manifest_sha256": _digest(manifest_path),
                         "preflight_sha256": _digest(directory / "preflight.json"),
                         "parts": {path.name: _digest(path / "shard.json") for path in paths}})
        return directory


def load_candidates(
    cfg: Config, split: SplitName, *, k: int | None = None, k_lock: Path | None = None,
    include_targets: bool = False, audit_general: bool = True,
) -> Iterator[CandidateShard]:
    """Read only a completed cache; smaller development budgets are exact prefixes."""
    stored_k, lock_sha = _locked_k(cfg, split, k_lock)
    requested = stored_k if k is None else k
    _require(type(requested) is int and requested in cfg.sweep.ks and requested <= stored_k
             and (split != "general" or requested == stored_k), "Requested K violates the shared or locked budget")
    directory = _cache_path(cfg, split)
    manifest = _read_json(directory / "manifest.json")
    protocol = build_protocol(cfg, split, audit_general=audit_general)
    saved = _read_json(cfg.checkpoint.run_manifest)["config"]
    plan, batching = _batch_plan(protocol, saved)
    _require(manifest["identity"] == _identity(cfg, protocol, saved, batching, len(plan), stored_k, lock_sha),
             f"Incompatible cache: {directory}")
    _verify_store(cfg, manifest["residue_store_stamp"])
    paths = _complete_parts(directory, manifest)
    for path, pids in zip(paths, plan):
        yield _read_part(path, protocol, pids, stored_k, requested, include_targets, verify_hashes=False)
