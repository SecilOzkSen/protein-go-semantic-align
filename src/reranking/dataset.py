"""Join locked MF candidates with frozen ESM windows and shared GO tokens."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
import hashlib
import json
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from src.datasets.residue_store import ESMResidueStore
from src.reranking.candidates import _json_bytes, _read_window_part, load_budget_lock, load_candidates, window_cache_record
from src.reranking.config import LEARNED_VARIANTS, WINDOW_VARIANTS, Config, load_config, window_policy
from src.reranking.go_tokens import GoTokenBank, _FORMAT as TOKEN_BANK_FORMAT, _open_bank
from src.reranking.protocol import SplitName, _digest, _order_digest, _read_json, _require


_COORDINATES = ("starts", "ends", "padded_ends", "valid_lengths")
_COLUMNS = ("go_ids", "ranks", "raw_scores", *_COORDINATES)


@dataclass(frozen=True)
class ProteinCandidates:
    protein_id: str
    token_bank_path: Path
    go_ids: torch.Tensor
    ranks: torch.Tensor
    raw_scores: torch.Tensor
    labels: torch.Tensor
    references: frozenset[int]
    source_references: frozenset[int]
    windows: torch.Tensor
    window_masks: torch.Tensor
    window_indices: torch.Tensor


@dataclass(frozen=True)
class ModelInputs:
    """Frozen inputs for N candidate pairs, independent of the reranker variant."""

    residue: torch.Tensor           # [N, W, Dp] or [N, S, W, Dp]
    residue_mask: torch.Tensor      # [N, W] or [N, S, W]
    go_tokens: torch.Tensor         # [N, 2, L, Dg]
    go_token_mask: torch.Tensor     # [N, 2, L]
    segment_present: torch.Tensor   # [N, 2]
    raw_scores: torch.Tensor        # [N]


@dataclass(frozen=True)
class PairMetadata:
    protein_indices: torch.Tensor
    go_ids: torch.Tensor
    ranks: torch.Tensor
    labels: torch.Tensor


@dataclass(frozen=True)
class CandidateChunk:
    inputs: ModelInputs
    pairs: PairMetadata


@dataclass(frozen=True)
class CandidateBatch:
    protein_ids: tuple[str, ...]
    references: tuple[frozenset[int], ...]
    source_references: tuple[frozenset[int], ...]
    pairs: PairMetadata
    window_bank: torch.Tensor
    window_masks: torch.Tensor
    window_indices: torch.Tensor
    raw_scores: torch.Tensor
    token_bank_path: Path
    chunk_size: int

    def iter_chunks(self, token_bank: GoTokenBank) -> Iterator[CandidateChunk]:
        """Gather dense model inputs for one contiguous candidate slice at a time."""
        _require(token_bank.directory == self.token_bank_path, "Batch and GO token bank identities differ")
        for start in range(0, self.raw_scores.numel(), self.chunk_size):
            rows = slice(start, start + self.chunk_size)
            windows = self.window_indices[rows]
            go_ids = self.pairs.go_ids[rows]
            tokens = token_bank.lookup(go_ids.numpy())
            residue, mask = gather_windows(self.window_bank, self.window_masks, windows)
            yield CandidateChunk(
                ModelInputs(residue, mask, tokens.embeddings,
                            tokens.token_mask, tokens.segment_present, self.raw_scores[rows]),
                PairMetadata(self.pairs.protein_indices[rows], go_ids, self.pairs.ranks[rows], self.pairs.labels[rows]),
            )


def gather_windows(bank: torch.Tensor, masks: torch.Tensor, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather packed windows and mask absent slots in a multi-window chunk."""
    if indices.ndim == 1:
        return bank.index_select(0, indices), masks.index_select(0, indices)
    rows = indices.clamp_min(0).flatten()
    return (bank.index_select(0, rows).unflatten(0, indices.shape),
            masks.index_select(0, rows).unflatten(0, indices.shape) & (indices >= 0).unsqueeze(-1))


def _token_compatible(cfg: Config, token_bank: GoTokenBank, saved: dict, width: int) -> None:
    identity = token_bank.manifest["identity"]
    source = identity["source_sha256"]
    tokens = cfg.tokens
    audit = token_bank.manifest["audit"]
    _require(tokens is not None and (identity["encoder_id"], identity["encoder_revision"], identity["tokenizer_revision"])
             == (tokens.encoder_id, tokens.encoder_revision, tokens.tokenizer_revision)
             and identity["format"] == TOKEN_BANK_FORMAT
             and source["pilot_token_text"] == tokens.go_text_sha256
             and source["checkpoint"] == cfg.checkpoint.sha256
             and source["run_manifest"] == cfg.checkpoint.run_manifest_sha256
             and source["frozen_bank"] == cfg.retrieval.train_bank_sha256
             and source["general_bank"] == cfg.retrieval.general_bank_sha256
             and identity["active_go_order_sha256"] == cfg.retrieval.active_go_ids_sha256
             and identity["go_order_sha256"] == cfg.retrieval.general_go_ids_sha256
             and identity["segment_names"] == ["name", "definition"]
             and identity["segment_max_length"] == saved["go_segment_max_len"]
             and audit["shape"][-1] == width and audit["snapshot_contextual_state_exact"] is True
             and audit["checkpoint_encoder_state_exact"] is True,
             f"GO token bank does not match the audited MF run: {token_bank.directory}")


def _window_bank(pid: str, residue: torch.Tensor, coordinates: np.ndarray, padded_length: int,
                 width: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    start, end, padded_end, valid = coordinates.T
    length = len(residue)
    good = ((start >= 0) & (start < end) & (end == np.minimum(start + width, length))
            & (padded_end == np.minimum(start + width, padded_length)) & (valid == end - start))
    invalid = np.flatnonzero(~good)
    _require(length <= padded_length and not len(invalid),
             f"Invalid cached window for protein {pid}: ranks {(invalid[:10] + 1).tolist()}, "
             f"residue length {length}, scorer padded length {padded_length}")
    unique, inverse = np.unique(coordinates, axis=0, return_inverse=True)
    windows = residue.new_zeros((len(unique), width, residue.shape[1]))
    mask = torch.zeros((len(unique), width), dtype=torch.bool)
    for row, (begin, stop, _, effective) in enumerate(unique):
        windows[row, :effective] = residue[begin:stop]
        mask[row, :effective] = True
    return windows, mask, torch.from_numpy(inverse)


class CandidateDataset(Dataset):
    """Index verified MF06 rows by protein and read its ESM sequence on access."""

    def __init__(self, cfg: Config, split: SplitName, token_bank: GoTokenBank) -> None:
        _require(split in ("train", "validation", "general"), f"Unsupported dataset split: {split}")
        _require(cfg.variant in LEARNED_VARIANTS, "Expected a learned candidate dataset")
        self.split = split
        lock_path = cfg.output.directory / cfg.output.run_id / "budget_lock.json"
        self.k, self.budget_sha256 = load_budget_lock(cfg, lock_path)
        run = _read_json(cfg.checkpoint.run_manifest)
        saved, architecture = run["config"], run["architecture"]
        _token_compatible(cfg, token_bank, saved, architecture["d_g"])
        self.token_bank_path = token_bank.directory
        self._window_width = architecture["window_length"]
        self._residue_dim = architecture["d_h"]
        self._store_path = cfg.paths.residue_store
        self._store_options = {"max_len": saved["max_len"], "overlap": saved["overlap"], "prefer_fp16": saved["fp16"]}
        self._store = None
        self._rows = []
        self.window_selection = None
        if cfg.variant in WINDOW_VARIANTS:
            window_dir, receipt = window_cache_record(cfg, split, self.k)
            self.window_selection = {"cache_id": window_dir.name, "complete_sha256": _digest(window_dir / "complete.json"),
                                     "coverage": receipt["coverage"]}
        bank_ids = set(token_bank.go_ids)
        observed = set()
        shards = load_candidates(cfg, split, k=self.k, k_lock=lock_path if split == "general" else None,
                                 include_targets=True, audit_general=split == "general")
        for i, shard in enumerate(shards):
            missing = set(shard.go_order) - bank_ids
            _require(not missing, f"{split} GO IDs missing from the shared token bank: {sorted(missing)[:10]}")
            _require(shard.split == split and shard.targets is not None, f"Missing audited {split} targets")
            arrays = {name: np.ascontiguousarray(shard.candidates[name]) for name in _COLUMNS}
            _require(all(array.shape == (len(shard.protein_ids), self.k) for array in arrays.values())
                     and arrays["raw_scores"].dtype == np.float32
                     and all(arrays[name].dtype.kind in "iu" for name in _COLUMNS if name != "raw_scores"),
                     f"Invalid locked candidate columns in {split} shard starting {shard.protein_ids[:1]}")
            derived = lengths = None
            if self.window_selection is not None:
                part = window_dir / f"part-{i:06d}"
                derived, lengths, record = _read_window_part(part)
                expected = (len(shard.protein_ids), self.k, window_policy(cfg)["windows_per_candidate"])
                _require(derived.shape == expected and derived.dtype == np.int32
                         and lengths.shape == (len(shard.protein_ids),) and lengths.dtype == np.int32
                         and record["part"] == i and record["protein_order_sha256"] == _order_digest(shard.protein_ids)
                         and receipt["parts"][part.name] == _digest(part / "shard.json"), "Window shard identity changed")
                if derived.shape[-1] == 1:
                    derived = derived[..., 0]
            for row, pid in enumerate(shard.protein_ids):
                _require(pid not in observed, f"Duplicate protein in {split} candidate cache: {pid}")
                observed.add(pid)
                target = shard.targets[pid]
                self._rows.append((pid, shard.padded_batch_length, {key: arr[row] for key, arr in arrays.items()},
                                   frozenset(target["effective"]), frozenset(target["source"]),
                                   None if derived is None else (derived[row], int(lengths[row]))))
        _require(bool(self._rows), f"No protein rows in the completed {split} cache")

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int) -> ProteinCandidates:
        try:
            pid, padded_length, row, refs, source_refs, selection = self._rows[index]
        except IndexError as error:
            raise IndexError(f"Protein row {index} is outside the {self.split} dataset ({len(self)} rows)") from error
        if self._store is None:
            self._store = ESMResidueStore(str(self._store_path), **self._store_options)
        try:
            residue = self._store.get(pid)
        except KeyError as error:
            raise KeyError(f"Protein {pid!r} from the {self.split} cache is missing from the ESM residue store") from error
        _require(residue.ndim == 2 and residue.shape[1] == self._residue_dim
                 and residue.shape[0] > 0 and residue.dtype == torch.float32,
                 f"Invalid frozen ESM residue tensor for protein {pid}")
        if selection is None:
            bounds = np.column_stack([row[name] for name in _COORDINATES]).astype(np.int64, copy=False)
            windows, mask, inverse = _window_bank(pid, residue, bounds, padded_length, self._window_width)
        else:
            starts, length = selection
            _require(len(residue) == length, f"Derived window mask length differs from ESM for {pid}")
            valid = starts >= 0
            _require(valid.reshape(self.k, -1).any(axis=1).all(), f"No valid window for a candidate of {pid}")
            start = starts[valid].astype(np.int64)
            end = np.minimum(start + self._window_width, length)
            bounds = np.column_stack((start, end, np.minimum(start + self._window_width, padded_length), end - start))
            windows, mask, packed = _window_bank(pid, residue, bounds, padded_length, self._window_width)
            inverse = torch.full(starts.shape, -1, dtype=torch.long)
            inverse[torch.from_numpy(valid)] = packed
        return ProteinCandidates(
            pid, self.token_bank_path, torch.from_numpy(row["go_ids"]), torch.from_numpy(row["ranks"]),
            torch.from_numpy(row["raw_scores"]), torch.from_numpy(np.isin(row["go_ids"], list(refs))),
            refs, source_refs, windows, mask, inverse,
        )


def collate(proteins: Sequence[ProteinCandidates], *, chunk_size: int) -> CandidateBatch:
    """Keep protein order and candidate rank order while packing unique window banks."""
    _require(bool(proteins) and type(chunk_size) is int and chunk_size > 0, "Expected proteins and a positive chunk size")
    token_path = proteins[0].token_bank_path
    k = proteins[0].go_ids.numel()
    _require(k > 0 and all(item.token_bank_path == token_path and item.go_ids.numel() == k for item in proteins),
             "All proteins in a batch must share the token bank and locked budget")
    offsets = np.cumsum([0, *(len(item.windows) for item in proteins[:-1])])
    return CandidateBatch(
        tuple(item.protein_id for item in proteins), tuple(item.references for item in proteins),
        tuple(item.source_references for item in proteins),
        PairMetadata(torch.arange(len(proteins)).repeat_interleave(k),
                     torch.cat([item.go_ids for item in proteins]), torch.cat([item.ranks for item in proteins]),
                     torch.cat([item.labels for item in proteins])),
        torch.cat([item.windows for item in proteins]), torch.cat([item.window_masks for item in proteins]),
        torch.cat([torch.where(item.window_indices >= 0, item.window_indices + int(offset), item.window_indices)
                   for item, offset in zip(proteins, offsets)]),
        torch.cat([item.raw_scores for item in proteins]), token_path, chunk_size,
    )


def _check_chunks(batch: CandidateBatch, token_bank: GoTokenBank) -> tuple[int, dict[str, str]]:
    digests = {field.name: hashlib.sha256() for cls in (ModelInputs, PairMetadata) for field in fields(cls)}
    n_pairs = 0
    for chunk in batch.iter_chunks(token_bank):
        n_pairs += len(chunk.pairs.go_ids)
        for part in (chunk.inputs, chunk.pairs):
            for field in fields(part):
                digests[field.name].update(getattr(part, field.name).numpy().tobytes())
    return n_pairs, {name: digest.hexdigest() for name, digest in digests.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--token-bank", type=Path, required=True, help="Completed MF09 cache directory")
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    args = parser.parse_args()
    cfg = load_config(args.config)
    directory = args.token_bank.resolve()
    _require(cfg.tokens is not None and directory.parent == cfg.tokens.cache_dir.resolve(),
             "Use a completed token bank under the shared YAML cache directory")
    manifest = _read_json(directory / "manifest.json")
    identity = manifest["identity"]
    _require(directory.name == hashlib.sha256(_json_bytes(identity)).hexdigest(),
             "MF09 token bank path does not match its manifest identity")
    token_bank = _open_bank(directory, identity, tuple(manifest["go_ids"]), verify=True)
    dataset = CandidateDataset(cfg, args.split, token_bank)
    proteins = [dataset[index] for index in range(min(cfg.checks.replay_pairs, len(dataset)))]
    size = cfg.runtime.candidate_chunk_size
    other_size = size + 1
    first = _check_chunks(collate(proteins, chunk_size=size), token_bank)
    second = _check_chunks(collate(proteins, chunk_size=other_size), token_bank)
    _require(first == second and first[0] == len(proteins) * dataset.k, "Chunk size changed candidate coverage or tensors")
    print("[MF10 PASS]", json.dumps({
        "split": args.split, "n_split_proteins": len(dataset), "sample_proteins": [item.protein_id for item in proteins],
        "k": dataset.k, "pairs_checked": first[0], "unique_windows": sum(len(item.windows) for item in proteins),
        "zero_hit_proteins": sum(not bool(item.labels.any()) for item in proteins), "chunk_sizes": [size, other_size],
        "candidate_go_order_sha256": first[1]["go_ids"], "budget_sha256": dataset.budget_sha256,
        "token_bank": str(token_bank.directory), "torch": str(torch.__version__),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
