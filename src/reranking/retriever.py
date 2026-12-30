"""Read-only MF B3-FA scoring with a gated validation parity check."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np
import torch

from src.mzsgo_fa_benchmark.fa_scoring import (
    PACKAGE, inspect_checkpoint, isolated_b3_imports, prepare_base_resources,
)
from src.reranking.config import Config
from src.reranking.protocol import Protocol, SplitName, _digest, _require, build_protocol


@dataclass(frozen=True)
class _FrozenBank:
    go_ids: tuple[int, ...]
    name: Any
    definition: Any
    definition_present: Any


@dataclass(frozen=True)
class FrozenRetriever:
    model: Any
    metadata: Mapping[str, Any]
    protocol: Protocol
    bank: _FrozenBank
    device: Any
    bf16: bool
    parity: Mapping[str, Any]


@contextmanager
def _scoring_context(device, bf16):

    old_precision = torch.get_float32_matmul_precision()
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            yield
    finally:
        torch.set_float32_matmul_precision(old_precision)
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
        torch.backends.cudnn.allow_tf32 = old_cudnn


def _select_bank(payload, protocol, device) -> _FrozenBank:

    from src.ablations.b3_frequency_infonce.data import go_int

    names = list(payload["segment_names"])
    _require(names == ["name", "definition", "is_a"], "Unexpected frozen segment order")
    ni, di = names.index("name"), names.index("definition")
    _require(tuple(go_int(payload["go_ids"][row]) for row in protocol.bank_rows) == protocol.go_ids,
             "Selected bank rows differ from the audited GO order")
    indices = torch.tensor(protocol.bank_rows, dtype=torch.long)
    vectors = payload["segment_embs"].index_select(0, indices).float().contiguous().to(device)
    present = payload["segment_present"].index_select(0, indices).to(device)
    _require(vectors.ndim == 3 and vectors.shape[:2] == present.shape
             and bool(torch.isfinite(vectors).all()) and bool(((present == 0) | (present == 1)).all())
             and bool(present[:, ni].all()), "Invalid frozen GO embeddings or presence mask")
    name, definition, definition_present = vectors[:, ni], vectors[:, di], present[:, di].bool()
    if protocol.split == "general":
        name, definition, definition_present = name.contiguous(), definition.contiguous(), definition_present.contiguous()
    return _FrozenBank(protocol.go_ids, name, definition, definition_present)


def _score_batch(model, bank, batch, device, bf16):
    import torch

    h = batch["prot_emb_pad"]
    mask = batch["prot_attn_mask"]
    _require(h.ndim == 3 and mask.dtype == torch.bool and tuple(mask.shape) == tuple(h.shape[:2])
             and len(batch["protein_ids"]) == h.shape[0] and bool(mask.any(dim=1).all()),
             "Invalid original padded embeddings or mask")
    _require(not model.training and not any(param.requires_grad for param in model.parameters()),
             "B3-FA must remain frozen and in eval mode")
    with _scoring_context(device, bf16):
        weights = model.aggregation_weights(bank.name, bank.definition, bank.definition_present)
        scores = model.score_fine_grained(
            h.to(device, non_blocking=True).float(), mask.to(device, non_blocking=True),
            bank.name, bank.definition, bank.definition_present, segment_weights=weights,
        )
    _require(tuple(scores.shape) == (h.shape[0], len(bank.go_ids)) and bool(torch.isfinite(scores).all()),
             "Invalid B3-FA RAW score matrix")
    return scores


def score_batch(retriever: FrozenRetriever, batch: Mapping[str, Any]):
    """Return RAW scores [B, G] in the audited bank order."""
    _require(retriever.parity.get("passed") is True, "Validation RAW parity has not passed")
    return _score_batch(retriever.model, retriever.bank, batch, retriever.device, retriever.bf16)


def _compare(actual, expected, protein_ids, go_ids, ks, atol, mismatches):
    delta = np.abs(actual - expected)
    bad = ~(delta <= atol)
    examples = mismatches["raw_examples"]
    for row, column in np.argwhere(bad)[:max(0, 20 - len(examples))]:
        examples.append({"protein_id": protein_ids[row], "go_id": go_ids[column]})
    mismatches["raw_pairs"] += int(bad.sum())
    left = np.argsort(-actual, axis=1, kind="stable")
    right = np.argsort(-expected, axis=1, kind="stable")
    for k in ks:
        result = mismatches["topk"][k]
        for pid, a, b in zip(protein_ids, left[:, :k], right[:, :k]):
            if np.array_equal(a, b):
                continue
            result["rank_order_mismatched_proteins"] += 1
            only_actual, only_expected = set(a) - set(b), set(b) - set(a)
            result["membership_mismatched_proteins"] += bool(only_actual)
            if len(result["examples"]) < 20:
                rank = int(np.flatnonzero(a != b)[0])
                result["examples"].append({
                    "protein_id": pid, "first_different_rank": rank + 1,
                    "actual_go_id": go_ids[a[rank]], "reference_go_id": go_ids[b[rank]],
                    "actual_only_go_ids": sorted(go_ids[i] for i in only_actual),
                    "reference_only_go_ids": sorted(go_ids[i] for i in only_expected),
                })
    return float(np.max(delta)) if np.isfinite(delta).all() else None


def _validation_preflight(cfg, protocol, bundle, resources, model, bank, device, bf16, *,
                          package=PACKAGE, observe_batch=None):

    from time import perf_counter
    from src.datasets.residue_store import ESMResidueStore
    from src.training.collate import ContrastiveEmbCollator

    trainer_path = cfg.paths.repo_root.joinpath(*package.split("."), "trainer.py")
    trainer_hash = _digest(trainer_path)
    _require(trainer_hash == bundle["manifest"]["source_sha256"]["trainer.py"],
             "Original validation trainer source does not match the run")
    module = importlib.import_module(package + ".trainer")
    _require(Path(module.__file__).resolve() == trainer_path.resolve(), "Imported the wrong validation trainer")
    trainer = module.OppTrainer
    saved_config = bundle["cfg"]
    # Bind the original validation methods without initializing a trainer or an optimizer.
    reference = SimpleNamespace(
        model=model, device=device, go_representation="segments",
        eval_id_list=list(resources["active_go_ids"]), _file_sha256=trainer._file_sha256,
        cfg=SimpleNamespace(canonical_go_jsonl=resources["input_paths"]["canonical_text"], d_g=bundle["architecture"]["d_g"]),
        ctx=SimpleNamespace(go_text_store=SimpleNamespace(segment_max_len=saved_config["go_segment_max_len"],
                                                          segment_names=saved_config["enabled_segments"])),
    )
    trainer._load_frozen_go_bank(reference, resources["base_bank_path"])
    reference._scoring_indices = tuple(reference._segment_names.index(name) for name in ("name", "definition"))
    for field in ("segment_embs", "segment_present", "parent_bank", "parent_present"):
        setattr(reference, f"_{field}_gpu", getattr(reference, f"_{field}_cpu").to(device))
    _require(bank.go_ids == tuple(reference.eval_id_list),
             "GO order differs between the adapter and the original validation trainer")
    store = ESMResidueStore(str(resources["embed_dir"]), max_len=saved_config["max_len"],
                            overlap=saved_config["overlap"], prefer_fp16=saved_config["fp16"])
    collate = ContrastiveEmbCollator()
    batch_size = saved_config["eval_batch_size"]
    offsets = tuple(range(0, len(protocol.protein_ids), batch_size))[:cfg.checks.replay_pairs]
    _require(bool(offsets), "No validation batches for parity")
    ks = cfg.sweep.ks
    mismatches = {"raw_pairs": 0, "raw_examples": [], "topk": {
        k: {"rank_order_mismatched_proteins": 0, "membership_mismatched_proteins": 0, "examples": []} for k in ks
    }}
    report = {
        "reference": f"{package}.trainer.OppTrainer._score_full_go",
        "reference_trainer_sha256": trainer_hash,
        "checkpoint_sha256": bundle["checkpoint_sha256"],
        "go_order_sha256": protocol.manifest["go_order_sha256"], "go_order_equal": True,
        "mil_tau": model.mil.tau, "validation_loader_seed": saved_config["seed"] + 1,
        "sampling": "first complete original validation batches in split-file order",
        "batch_offsets": offsets, "raw_atol": cfg.checks.raw_atol, "raw_rtol": 0,
        "ranking_tie_rule": "stable audited GO column order for both RAW matrices",
    }
    print(f"[MF04 PREFLIGHT] {json.dumps(report, allow_nan=False)}", flush=True)
    n_pairs, maximum = 0, 0.0
    with _scoring_context(device, bf16):
        weights = trainer._aggregation_weights(reference)
    for offset in offsets:
        pids = protocol.protein_ids[offset:offset + batch_size]
        if observe_batch:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = perf_counter()
        batch = collate([{"protein_id": pid, "prot_emb": store.get(pid),
                          "pos_go_ids": sorted(protocol.references[pid])} for pid in pids])
        if observe_batch:
            loaded = perf_counter()
        with _scoring_context(device, bf16):
            scores, _ = trainer._score_full_go(reference, batch, segment_weights=weights)
            expected = scores.detach().float().cpu().numpy()
        if observe_batch:
            replayed = perf_counter()
        actual = _score_batch(model, bank, batch, device, bf16).detach().float().cpu().numpy()
        if observe_batch:
            observe_batch(offset, pids, actual, expected, started, loaded, replayed, perf_counter())
        delta = _compare(actual, expected, pids, bank.go_ids, ks, cfg.checks.raw_atol, mismatches)
        maximum = max(maximum, delta) if maximum is not None and delta is not None else None
        n_pairs += actual.size
    passed = maximum is not None and mismatches["raw_pairs"] == 0 and all(
        not row["rank_order_mismatched_proteins"] for row in mismatches["topk"].values())
    report.update(passed=passed, n_pairs=n_pairs, max_absolute_raw_difference=maximum, mismatches=mismatches)
    print(f"[MF04 PARITY] {json.dumps(report, allow_nan=False)}", flush=True)
    _require(passed, "Validation RAW or Top-K parity failed; frozen scorer is unavailable for full runs")
    return report


def load_frozen(cfg: Config, split: SplitName = "validation", *, audit_general: bool = True) -> FrozenRetriever:
    """Load the exact frozen scorer and require validation parity before returning it."""

    from src.mzsgo_fa_benchmark.evaluate_test import load_general_bank

    _require(split in ("train", "validation", "general"), f"Unsupported split: {split}")
    validation = build_protocol(cfg, "validation", audit_general=audit_general)
    _require(cfg.checkpoint.run_manifest.resolve() == (cfg.checkpoint.path.parent / "run_manifest.json").resolve(),
             "The checkpoint loader must use the audited adjacent run manifest")
    with isolated_b3_imports():
        bundle = inspect_checkpoint(cfg.checkpoint.path, cfg.paths.repo_root, "MF", config_source=cfg.checkpoint.config_source)
        _require(bundle["checkpoint_sha256"] == cfg.checkpoint.sha256
                 and _digest(bundle["manifest_path"]) == cfg.checkpoint.run_manifest_sha256,
                 "Checkpoint or run manifest changed from the configured identity")
        resources = prepare_base_resources(bundle, cfg.paths.data_root)
        _require(Path(resources["embed_dir"]).resolve() == cfg.paths.residue_store.resolve()
                 and Path(resources["base_bank_path"]).resolve() == cfg.retrieval.train_bank.resolve()
                 and tuple(bundle["package_data"].read_protein_ids(resources["input_paths"]["val_ids"])) == validation.protein_ids,
                 "Checkpoint resources disagree with the pilot protocol")
        for name, digest in resources["input_sha256"].items():
            source = validation.manifest["sources"].get(
                {"annotations": "train_validation_annotations"}.get(name, name))
            _require(source is None or source["sha256"] == digest, f"Checkpoint resource hash mismatch: {name}")
        device = torch.device(cfg.runtime.device)
        bf16 = bundle["cfg"]["fp16"] and device.type == "cuda"
        _require(str(torch.__version__) == cfg.runtime.scorer_torch_version
                 and cfg.runtime.scorer_batch_size == bundle["cfg"]["eval_batch_size"]
                 and cfg.runtime.scorer_autocast == ("bfloat16" if bf16 else "disabled"),
                 "Runtime differs from the frozen scorer configuration")
        model, metadata = bundle["inference_module"].load_aligner(
            cfg.checkpoint.path, device=device, expected_branch="MF", expected_ablation="B3-FA")
        _require(metadata == bundle["meta"] and model.architecture_metadata() == bundle["architecture"]
                 and model.segment_aggregation == "learned" and model.parent_strength == 0
                 and model.mil.tau == bundle["cfg"]["mil_tau"] and not model.training
                 and not any(param.requires_grad for param in model.parameters()), "Unexpected frozen B3-FA scorer state")
        bank = _select_bank(resources["base_bank"], validation, device)
        parity = _validation_preflight(cfg, validation, bundle, resources, model, bank, device, bf16)
        protocol = validation if split == "validation" else build_protocol(cfg, split, audit_general=audit_general)
        if split == "general":
            payload, ordered, audit = load_general_bank(bundle, resources, cfg.retrieval.general_bank)
            _require(tuple(ordered) == protocol.go_ids and audit["sha256"] == cfg.retrieval.general_bank_sha256,
                     "General bank differs from the audited protocol")
            bank = _select_bank(payload, protocol, device)
        elif split == "train":
            _require(protocol.go_ids == bank.go_ids and protocol.bank_rows == validation.bank_rows,
                     "Train and validation must share the exact active bank")
    return FrozenRetriever(model, metadata, protocol, bank, device, bf16, parity)
