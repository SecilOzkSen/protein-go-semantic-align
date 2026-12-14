"""Build and reuse the frozen MF BioMedBERT token bank shared by RA and RB."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import tempfile
from typing import TYPE_CHECKING

import numpy as np

from src.reranking.candidates import _exclusive, _json_bytes, _write_json
from src.reranking.config import Config, load_config
from src.reranking.protocol import _digest, _order_digest, _read_json, _require, build_protocol

if TYPE_CHECKING:
    import torch


_FORMAT = "mf-biomedbert-contextual-go-tokens-v1"
_SEGMENTS = ("name", "definition")
_ARRAYS = ("input_ids", "attention_mask", "special_tokens_mask", "segment_present")
_FILES = ("embeddings.npy", "tokens.npz")
# The General bank builder uses these float32 tolerances for live re-encoding.
_ATOL, _RTOL = 1e-4, 1e-4


@dataclass(frozen=True)
class TokenBatch:
    embeddings: torch.Tensor
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    special_tokens_mask: torch.Tensor
    segment_present: torch.Tensor

    @property
    def token_mask(self) -> torch.Tensor:
        """Allow only non-special, attended tokens of present segments."""
        return self.attention_mask & ~self.special_tokens_mask & self.segment_present.unsqueeze(-1)


@dataclass(frozen=True)
class GoTokenBank:
    directory: Path
    go_ids: tuple[int, ...]
    manifest: dict
    cache_hit: bool
    _rows: dict[int, int]
    _embeddings: np.ndarray
    _tokens: dict[str, np.ndarray]

    def lookup(self, go_ids) -> TokenBatch:
        """Gather CPU tensors in caller order, preserving repeated IDs and input shape."""
        import torch
        from src.ablations.b3_frequency_infonce.data import go_int

        ids = np.asarray(go_ids)
        try:
            rows = np.array([self._rows[go_int(value)] for value in ids.flat], dtype=np.intp).reshape(ids.shape)
        except KeyError as error:
            raise KeyError(f"GO:{error.args[0]:07d} is absent from the token bank") from error
        return TokenBatch(torch.from_numpy(self._embeddings[rows]),
                          **{key: torch.from_numpy(self._tokens[key][rows]) for key in _ARRAYS})


def _snapshot(repo: str, revision: str) -> Path:
    from huggingface_hub import snapshot_download

    _require(re.fullmatch(r"[0-9a-f]{40}", revision) is not None,
             f"Use a pinned Hugging Face commit SHA for {repo}, got {revision!r}")
    path = Path(snapshot_download(repo_id=repo, revision=revision, local_files_only=True))
    _require(path.name == revision and path.is_dir(), f"Cached Hugging Face snapshot differs from {revision}")
    return path


def _source_identity(cfg: Config, protocol, run: dict, ids: tuple[int, ...], model: Path, tokenizer: Path) -> dict:
    from src.datasets import go_text_store
    from src.encoders import go_encoder
    from src.script.mzsgo import prepare_mzsgo_go_embeddings, prepare_mzsgo_go_test_embeddings
    from src.utils import helpers

    tokens = cfg.tokens
    saved = run["config"]
    sources = protocol.manifest["sources"]
    _require(_digest(cfg.checkpoint.path) == cfg.checkpoint.sha256, "Checkpoint SHA256 mismatch")
    general_sha = _digest(cfg.retrieval.general_bank)
    _require(general_sha == cfg.retrieval.general_bank_sha256, "Expanded General bank SHA256 mismatch")
    tokenizer_files = ("config.json", "tokenizer_config.json", "tokenizer.json", "vocab.txt",
                       "special_tokens_map.json", "added_tokens.json")
    _require(any((tokenizer / name).is_file() for name in ("vocab.txt", "tokenizer.json")),
             f"Missing BioMedBERT tokenizer vocabulary in {tokenizer}")
    return {
        "format": _FORMAT,
        "encoder_id": tokens.encoder_id,
        "encoder_revision": tokens.encoder_revision,
        "tokenizer_revision": tokens.tokenizer_revision,
        "encoder_files": {name: _digest(model / name) for name in ("config.json", "pytorch_model.bin")},
        "tokenizer_files": {name: _digest(tokenizer / name) for name in tokenizer_files
                            if (tokenizer / name).is_file()},
        "source_sha256": {
            **{key: sources[key]["sha256"] for key in ("canonical_text", "pilot_token_text", "frozen_bank",
                                                      "general_go_ids", "run_manifest")},
            "checkpoint": cfg.checkpoint.sha256, "general_bank": general_sha,
        },
        "code_sha256": {module.__name__: _digest(Path(module.__file__)) for module in (
            go_text_store, go_encoder, helpers, prepare_mzsgo_go_embeddings, prepare_mzsgo_go_test_embeddings,
        )} | {"mf_go_tokens": _digest(Path(__file__))},
        "go_order_sha256": _order_digest(ids),
        "active_go_order_sha256": protocol.manifest["go_order_sha256"],
        "segment_names": list(_SEGMENTS),
        "segment_max_length": saved["go_segment_max_len"],
        "text_max_length": saved["go_text_store_max_len"],
        "encoder_batch_size": cfg.runtime.scorer_batch_size,
        "encoder_layer": "last_hidden_state",
        "storage_dtype": "float32",
        "device_type": cfg.runtime.device.split(":")[0],
        "libraries": {name: importlib.metadata.version(name)
                      for name in ("torch", "transformers", "tokenizers", "numpy")},
    }


def _reference_segments(cfg, protocol, run, ids):
    import torch
    from src.mzsgo_fa_benchmark.evaluate_test import load_general_bank

    base_path = cfg.retrieval.train_bank
    base = torch.load(base_path, map_location="cpu", weights_only=True)
    sources = protocol.manifest["sources"]
    temporal = set(base["go_ids"]) - set(protocol.go_ids)
    resources = {
        "base_bank_path": base_path,
        "base_bank": base,
        "input_sha256": {key: sources[key]["sha256"] for key in ("canonical_text", "candidate_ids", "temporal_ids")},
        "temporal_go_ids": temporal,
    }
    bundle = {"cfg": run["config"], "identity": run["data"], "architecture": run["architecture"]}
    bank, ordered, _ = load_general_bank(bundle, resources, cfg.retrieval.general_bank)
    _require(tuple(ordered) == ids, "General GO order differs from the audited bank")
    meta = bank["metadata"]
    for source in (base["metadata"], meta):
        _require(source["pooling"] == run["config"]["go_encoder_inner_pooling"] == "mean"
                 and source["normalized"] is False
                 and source["text_max_len"] == run["config"]["go_text_store_max_len"]
                 and source["segment_max_len"] == run["config"]["go_segment_max_len"],
                 "Frozen bank and run disagree on pooling or token lengths")
    missing_path = Path(sources["candidate_ids"]["path"]).with_name("general_test_missing_go_mf.json")
    from src.ablations.b3_frequency_infonce.data import go_int

    added = set(ids).difference(protocol.go_ids)
    listed = tuple(map(go_int, _read_json(missing_path)["missing_go_ids"]))
    _require(_digest(missing_path) == meta["missing_ids_sha256"]
             and len(listed) == len(added) == meta["added_unseen_go"] and set(listed) == added,
             "General expansion differs from the bank's audited missing-GO list")
    positions = {go: row for row, go in enumerate(bank["go_ids"])}
    rows = torch.tensor([positions[go] for go in ids], dtype=torch.long)
    segments = [bank["segment_names"].index(name) for name in _SEGMENTS]
    ref = bank["segment_embs"][rows][:, segments]
    _require(ref.dtype == torch.float32, "Expected float32 pre-projection reference segment vectors")
    return ref, bank["segment_present"][rows][:, segments].bool(), added, {
        "missing_ids_sha256": meta["missing_ids_sha256"],
        "reference_obo_sha256": meta["2023_obo_sha256"],
    }


def _load_encoder(cfg, run, model_path, tokenizer_path):
    import torch
    from src.ablations.b3_frequency_infonce.checkpoints import read_checkpoint
    from src.encoders import BioMedBERTEncoder

    encoder = BioMedBERTEncoder(model_name=str(model_path), tokenizer_name=str(tokenizer_path),
                                device=torch.device("cpu"), max_length=run["config"]["go_segment_max_len"],
                                attention_pooling_strategy=run["config"]["go_encoder_inner_pooling"])
    checkpoint = read_checkpoint(cfg.checkpoint.path)
    meta = checkpoint["meta"]
    _require(meta["data_identity"] == run["data"] and meta["architecture"] == run["architecture"]
             and all(meta["config"][key] == run["config"][key] for key in
                     ("encoder_name", "go_encoder_inner_pooling", "go_segment_max_len", "go_text_store_max_len")),
             "Checkpoint differs from the audited encoder or run contract")
    prefix = "go_encoder."
    reference = {name[len(prefix):]: value for name, value in checkpoint["model"].items()
                 if name.startswith(prefix)}
    loaded = encoder.state_dict()
    _require(loaded.keys() == reference.keys() and bool(loaded),
             "Snapshot and checkpoint do not contain the same frozen encoder tensors")
    # BertModel's pooler may be initialized by Transformers when loading a
    # masked-language-model snapshot. It runs after last_hidden_state and is
    # separate from BioMedBERTEncoder._pool. Restore it from the checkpoint.
    pooler = {name for name in loaded if name.startswith("model.pooler.") and encoder.model.config.model_type == "bert"}
    for name, tensor in loaded.items():
        _require(tensor.dtype == reference[name].dtype and tensor.shape == reference[name].shape
                 and (name in pooler or torch.equal(tensor, reference[name])),
                 f"Pinned snapshot differs from the checkpoint's frozen encoder tensor: {name}")
    encoder.load_state_dict(reference, strict=True)
    return encoder


def _token_inputs(cfg, protocol, ids, encoder, reference_present, seg_len, text_len):
    import torch
    from src.script.mzsgo.prepare_mzsgo_go_test_embeddings import make_store

    canonical_path = protocol.manifest["sources"]["canonical_text"]["path"]
    threads = torch.get_num_threads()
    env = {name: os.environ.get(name) for name in ("TOKENIZERS_PARALLELISM", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    try:
        pilot = make_store(cfg.tokens.go_text, encoder, seg_len, text_len)
        canonical = make_store(canonical_path, encoder, seg_len, text_len)
    finally:
        torch.set_num_threads(threads)
        for name, value in env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    _require(set(pilot.id2segments) == set(ids), "Pilot canonical GO text must cover the exact audited GO universe")
    base_ids = protocol.go_ids
    for go in base_ids:
        _require(all(pilot.id2segments[go][name] == canonical.id2segments[go][name] for name in _SEGMENTS),
                 f"Pilot text changes the original name or definition for GO:{go:07d}")
    indices = [pilot.segment_names.index(name) for name in _SEGMENTS]
    canonical_indices = [canonical.segment_names.index(name) for name in _SEGMENTS]
    tokens = pilot.batch(ids)
    original = canonical.batch(base_ids)
    pilot_rows = {go: index for index, go in enumerate(ids)}
    base_rows = [pilot_rows[go] for go in base_ids]
    for key in ("seg_input_ids", "seg_attention_mask", "seg_present"):
        _require(torch.equal(tokens[key][base_rows][:, indices], original[key][:, canonical_indices]),
                 f"Pilot tokenization differs from the original canonical GO text: {key}")
    input_ids = tokens["seg_input_ids"][:, indices].numpy()
    attention = tokens["seg_attention_mask"][:, indices].numpy().astype(bool)
    present = tokens["seg_present"][:, indices].bool()
    _require(torch.equal(present, reference_present) and bool(present[:, 0].all()),
             "Token segment presence differs from the reference bank")
    special_ids = sorted(encoder.tokenizer.all_special_ids)
    _require(bool((input_ids[~attention] == encoder.tokenizer.pad_token_id).all())
             and bool(attention.any(axis=-1)[present.numpy()].all()), "Invalid tokenizer padding or attention mask")
    return {
        "input_ids": input_ids, "attention_mask": attention, "segment_present": present.numpy(),
        "special_tokens_mask": np.isin(input_ids, special_ids),
    }


def _encode(stage, cfg, encoder, ids, arrays, reference, added):
    import torch

    device = torch.device(cfg.runtime.device)
    encoder.to(device).requires_grad_(False).eval()
    groups = [[row for row, go in enumerate(ids) if (go in added) == is_added] for is_added in (False, True)]
    probe_rows = ({rows[len(rows) * part // 4] for rows in groups if rows for part in range(4)}
                  | {rows[-1] for rows in groups if rows})
    remaining = [row for row in range(len(ids)) if row not in probe_rows]
    size = max(1, cfg.runtime.scorer_batch_size // len(_SEGMENTS))
    probes = sorted(probe_rows)
    preflight_batches = [probes[offset:offset + size] for offset in range(0, len(probes), size)]
    batches = preflight_batches + [remaining[offset:offset + size] for offset in range(0, len(remaining), size)]
    present = arrays["segment_present"]
    prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    max_diff = 0.0
    try:
        with torch.inference_mode(), torch.autocast(device.type, enabled=False):
            for index, rows in enumerate(batches):
                active = present[rows]
                inputs = torch.from_numpy(arrays["input_ids"][rows][active]).to(device)
                mask = torch.from_numpy(arrays["attention_mask"][rows][active]).to(device, dtype=torch.long)
                hidden = encoder(inputs, mask, output_mode="tokens")
                _require(hidden.dtype == torch.float32 and hidden.ndim == 3
                         and tuple(hidden.shape[:2]) == tuple(inputs.shape)
                         and hidden.shape[-1] == reference.shape[-1], "Unexpected frozen encoder token output")
                if index == 0:
                    shape = (*arrays["input_ids"].shape, hidden.shape[-1])
                    embedding = np.lib.format.open_memmap(stage / _FILES[0], mode="w+", dtype=np.float32, shape=shape)
                block = np.zeros((len(rows), *embedding.shape[1:]), dtype=np.float32)
                block[active] = hidden.cpu().numpy()
                embedding[rows] = block
                reloaded = torch.from_numpy(embedding[rows][active]).to(device)
                pooled = torch.zeros_like(reference[rows])
                pooled[active] = encoder._pool(reloaded, mask, input_ids=inputs).cpu()
                close = torch.isclose(pooled, reference[rows], atol=_ATOL, rtol=_RTOL)
                if not bool(close.all()):
                    row, segment, _ = (~close).nonzero()[0].tolist()
                    raise ValueError(f"Token repooling differs from the reference at GO:{ids[rows[row]]:07d} "
                                     f"{_SEGMENTS[segment]}")
                difference = float((pooled - reference[rows]).abs().max())
                max_diff = max(max_diff, difference)
                if index + 1 == len(preflight_batches):
                    print(f"[MF09 PREFLIGHT] {len(probes)} GO terms, max_abs_diff={max_diff:.7g}", flush=True)
        embedding.flush()
        with (stage / _FILES[0]).open("rb") as handle:
            os.fsync(handle.fileno())
    finally:
        torch.set_float32_matmul_precision(prec)
    return {
        "shape": list(shape), "n_present_segments": int(present.sum()), "encoder_output_dtype": "float32",
        "preflight_go_ids": [ids[row] for row in probes], "max_absolute_pooling_difference": max_diff,
        "pooling_atol": _ATOL, "pooling_rtol": _RTOL, "snapshot_contextual_state_exact": True,
        "checkpoint_encoder_state_exact": True,
        "n_original_token_rows_verified": len(ids) - len(added),
    }


def _open_bank(directory, identity, ids, *, verify: bool) -> GoTokenBank:
    manifest = _read_json(directory / "manifest.json")
    id_to_row = {go: row for row, go in enumerate(ids)}
    _require(manifest["identity"] == identity and tuple(manifest["go_ids"]) == ids
             and manifest["go_id_to_row"] == {str(go): row for go, row in id_to_row.items()}
             and set(manifest["files"]) == set(_FILES), f"Incompatible GO token bank: {directory}")
    if verify:
        for name, digest in manifest["files"].items():
            _require(_digest(directory / name) == digest, f"GO token cache file SHA256 mismatch: {name}")
    with np.load(directory / _FILES[1], allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in _ARRAYS}
    emb = np.load(directory / _FILES[0], allow_pickle=False, mmap_mode="r")
    _require(emb.dtype == np.float32 and list(emb.shape) == manifest["audit"]["shape"]
             and emb.shape[:3] == (len(ids), len(_SEGMENTS), identity["segment_max_length"])
             and arrays["input_ids"].dtype == np.int64 and arrays["input_ids"].shape == emb.shape[:3]
             and all(arrays[name].dtype == np.bool_ and arrays[name].shape == emb.shape[:3]
                     for name in ("attention_mask", "special_tokens_mask"))
             and arrays["segment_present"].dtype == np.bool_ and arrays["segment_present"].shape == emb.shape[:2],
             f"Invalid GO token cache tensor layout: {directory}")
    return GoTokenBank(directory, ids, manifest, verify, id_to_row, emb, arrays)


def build_token_bank(cfg: Config) -> GoTokenBank:
    """Load or build the shared bank without opening General labels or RAW scores."""
    from src.ablations.b3_frequency_infonce.data import go_int

    _require(cfg.tokens is not None, "GO token extraction needs the tokens section of the shared MF YAML")
    protocol = build_protocol(cfg, "validation")
    sources = protocol.manifest["sources"]
    run = _read_json(Path(sources["run_manifest"]["path"]))
    _require(cfg.tokens.encoder_id == run["config"]["encoder_name"], "YAML encoder ID differs from the MF run")
    ids = tuple(map(go_int, _read_json(Path(sources["general_go_ids"]["path"]))))
    _require(set(protocol.go_ids) <= set(ids) and len(ids) == len(set(ids)), "Invalid shared GO universe")
    model = _snapshot(cfg.tokens.encoder_id, cfg.tokens.encoder_revision)
    tokenizer = _snapshot(cfg.tokens.encoder_id, cfg.tokens.tokenizer_revision)
    identity = _source_identity(cfg, protocol, run, ids, model, tokenizer)
    if cfg.tokens.segment_max_length != identity["segment_max_length"]:
        print(f"[MF09] YAML segment length {cfg.tokens.segment_max_length}; "
              f"using the audited source length {identity['segment_max_length']}", flush=True)
    key = hashlib.sha256(_json_bytes(identity)).hexdigest()
    root = cfg.tokens.cache_dir
    root.mkdir(parents=True, exist_ok=True)
    directory = root / key
    with _exclusive(root):
        if directory.exists():
            return _open_bank(directory, identity, ids, verify=True)
        for previous in sorted(root.glob("*/manifest.json")):
            prior = _read_json(previous).get("identity", {})
            changed = [name for name, value in identity.items() if prior.get(name) != value]
            print(f"[MF09 NEW CACHE] Previous {previous.parent.name}, changed identity fields: {changed}", flush=True)
        reference, presence, added, provenance = _reference_segments(cfg, protocol, run, ids)
        encoder = _load_encoder(cfg, run, model, tokenizer)
        arrays = _token_inputs(cfg, protocol, ids, encoder, presence,
                               identity["segment_max_length"], identity["text_max_length"])
        with tempfile.TemporaryDirectory(prefix=".stage-", dir=root) as temporary:
            stage = Path(temporary) / "bank"
            stage.mkdir()
            audit = _encode(stage, cfg, encoder, ids, arrays, reference, added)
            with (stage / _FILES[1]).open("wb") as handle:
                np.savez(handle, **arrays)
                handle.flush()
                os.fsync(handle.fileno())
            with np.load(stage / _FILES[1], allow_pickle=False) as saved:
                _require(all(np.array_equal(saved[name], arrays[name]) for name in _ARRAYS),
                         "Serialized GO token IDs or masks differ from the source tokenization")
            _write_json(stage / "manifest.json", {
                "identity": identity, "go_ids": ids, "go_id_to_row": {str(go): row for row, go in enumerate(ids)},
                "audit": {**audit, **provenance},
                "policy": {
                    "tokenization": "GoTextStore materialized; max-length padding and truncation; tokenizer special tokens",
                    "pooling": "BioMedBERT masked mean over encoder attention, including attended special tokens",
                    "special_tokens_mask": "token ID belongs to the pinned tokenizer all_special_ids set",
                    "special_token_ids": sorted(encoder.tokenizer.all_special_ids),
                    "reranker_token_mask": "encoder attention AND NOT special token AND segment present",
                    "absent_segment": "source tokenization kept; encoder skipped; embeddings and reranker mask zero",
                },
                "files": {name: _digest(stage / name) for name in _FILES},
            })
            stage.rename(directory)
        return _open_bank(directory, identity, ids, verify=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    bank = build_token_bank(load_config(parser.parse_args().config))
    state = "CACHE HIT" if bank.cache_hit else "BUILT"
    print(f"[MF09 {state}] {bank.directory}")
    print(json.dumps(bank.manifest["audit"], sort_keys=True))


if __name__ == "__main__":
    main()
