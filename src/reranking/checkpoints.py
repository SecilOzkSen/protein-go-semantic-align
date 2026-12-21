"""Atomic epoch checkpoints for the validation-locked MF reranker."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Mapping, Protocol

import numpy as np
import torch

from src.ablations.b3_frequency_infonce.checkpoints import atomic_alias, atomic_torch_save, capture_rng, restore_rng
from src.reranking.candidates import _cache_path, _complete_parts, _exclusive, _verify_store, load_budget_lock, window_cache_record
from src.reranking.config import LEARNED_VARIANTS, WINDOW_ATTENTION, WINDOW_VARIANTS, Config, Run, resolve_variant, window_policy
from src.reranking.dataset import _token_compatible
from src.reranking.go_tokens import GoTokenBank
from src.reranking.model import WindowReranker
from src.reranking.protocol import _digest, _order_digest, _read_json, _require, build_protocol


_FORMAT = "mf-window-reranker-epoch-v1"
_LAST = "last.pt"
_BEST = "best.pt"
_PENDING = ".pending.pt"
# The unchanged single-window path from 870caf3 / 2f6a799.
_LEGACY_WINDOW_CODE = {
    "model.py": "90225ae41caea9715f1a951065772e28abe888d6bff166602dc288a9dc8045ae",
    "dataset.py": "13cce635aeb8614d01e8b901d501d101ca7cdb5b689cfaec331a8fdd0799c62a",
    "device_batches.py": "872c20ba74ee3533e063256c512432eaa5625547029f939ebf42c7233f4ee044",
}
# These releases used the same original-variant forward and window inputs.
_PRE_WIN04_MODEL = "a37d7454d0ee10698f7f7b56294b2040a79d029a76cbdf24cf4e8ba531346041"
_WIN01_TRAINER = "641f55dd9a2395d3ef3338854d876117917634b46880ce1b300968965c1ae3fa"
_WIN03_TRAINER = "0cb87d062b95e7cb60cc2f44232be25aa6113e388fa8980ffac8b0beeb26cf3f"
_PRE_WIN04_REPLAY_COMMON = {
    "model.py": _PRE_WIN04_MODEL,
    "retriever.py": "cb883d90d9f73361643ad175a4bb95132eca1ec0277611590190309aed6745fd",
    "dataset.py": "575f802ebca05b72cd61eeaf4ae1b7a8d64e2dbfb84113c8cf59b712e5f71241",
    "device_batches.py": "b0705f8427153471c49c40d04ddbef4023f677cffa74312d30df2317e9ba4600",
}
_PRE_WIN04_REPLAYS = (
    {**_PRE_WIN04_REPLAY_COMMON, "trainer.py": _WIN01_TRAINER,
     "evaluate.py": "bbf3563a41418c10822f6cefc160c3a27916b10c088d00cfac9adf2bc71a8f40"},  # f487f70
    {**_PRE_WIN04_REPLAY_COMMON, "trainer.py": _WIN03_TRAINER,
     "evaluate.py": "a14845b3a5bf7395afaebdb9b7151bb21266a8a3f1906800fe39eb1c301aed82"},  # 2f084d3
)


class Stateful(Protocol):
    def state_dict(self) -> dict: ...
    def load_state_dict(self, state_dict: dict) -> object: ...


@dataclass(frozen=True)
class EpochState:
    """Validation selection and progress at the end of a zero-based epoch."""

    completed_epoch: int
    global_step: int
    selection_metric: str
    best_epoch: int
    best_score: float
    best_threshold: float
    patience_count: int
    history: tuple[dict, ...]

    @property
    def next_epoch(self) -> int:
        return self.completed_epoch + 1


@dataclass(frozen=True)
class CheckpointRun:
    run: Run
    pooling: str
    k: int
    config: dict
    fingerprints: dict
    protected: tuple[Path, ...]


def prepare_checkpoint_run(cfg: Config, seed: int, token_bank: GoTokenBank) -> CheckpointRun:
    """Audit the current training inputs once before saving or restoring epochs."""
    from src.ablations.b3_frequency_infonce.data import read_protein_ids

    resolved = resolve_variant(cfg, cfg.variant)
    _require(resolved.variant in LEARNED_VARIANTS, "Expected a learned checkpoint variant")
    _require(type(seed) is int and seed in cfg.sweep.seeds, f"Seed {seed} is outside the MF sweep")
    run = next(item for item in resolved.runs if item.seed == seed)
    lock = cfg.output.directory / cfg.output.run_id / "budget_lock.json"
    k, lock_sha = load_budget_lock(cfg, lock)
    validation = build_protocol(cfg, "validation", audit_general=False)
    sources = validation.manifest["sources"]
    archived = _read_json(cfg.checkpoint.run_manifest)
    checkpoint_sha = _digest(cfg.checkpoint.path)
    _require(checkpoint_sha == cfg.checkpoint.sha256, "Frozen B3-FA checkpoint SHA256 mismatch")
    _token_compatible(cfg, token_bank, archived["config"], archived["architecture"]["d_g"])
    _require(cfg.tokens is not None and _digest(cfg.tokens.go_text) == cfg.tokens.go_text_sha256,
             "Pilot GO text SHA256 mismatch")
    token_manifest_path = token_bank.directory / "manifest.json"
    _require(_read_json(token_manifest_path) == token_bank.manifest, "GO token manifest changed after loading")
    for filename, digest in token_bank.manifest["files"].items():
        _require(_digest(token_bank.directory / filename) == digest, f"GO token cache SHA256 mismatch: {filename}")

    order = {
        "train": _order_digest(tuple(read_protein_ids(cfg.split.train_ids))),
        "validation": validation.manifest["protein_order_sha256"],
    }
    annotation_sha = sources["train_validation_annotations"]["sha256"]
    lock_record = _read_json(lock)
    validation_cache = _read_json(_cache_path(cfg, "validation") / "manifest.json")
    caches = {}
    for split, protein_order in order.items():
        directory = _cache_path(cfg, split)
        manifest_path, complete_path = directory / "manifest.json", directory / "complete.json"
        manifest = _read_json(manifest_path)
        identity = manifest["identity"]
        expected = {
            "split": split, "candidate_cache_id": resolved.candidate_cache_id, "checkpoint_sha256": checkpoint_sha,
            "run_manifest_sha256": cfg.checkpoint.run_manifest_sha256, "bank_sha256": cfg.retrieval.train_bank_sha256,
            "annotation_sha256": annotation_sha, "source_protein_order_sha256": protein_order,
            "go_order_sha256": validation.manifest["go_order_sha256"],
            "bank_rows_sha256": validation.manifest["bank_rows_sha256"],
            "residue_store_sha256": cfg.retrieval.residue_store_sha256,
            "selection_source_sha256": validation_cache["identity"]["selection_source_sha256"], "k": max(cfg.sweep.ks),
            "raw_atol": cfg.checks.raw_atol,
        }
        _require(all(identity.get(name) == value for name, value in expected.items()),
                 f"{split} candidate cache differs from the audited MF run")
        if split == "train":
            _complete_parts(directory, manifest)
        _verify_store(cfg, manifest["residue_store_stamp"])
        caches[split] = {"manifest_sha256": _digest(manifest_path), "complete_sha256": _digest(complete_path)}
    _require(caches["validation"]["complete_sha256"] == lock_record["validation_complete_sha256"]
             and _digest(lock) == lock_sha, "Validation budget or cache changed during checkpoint audit")
    fingerprints = {
        "checkpoint_sha256": checkpoint_sha, "budget_sha256": lock_sha, "candidate_caches": caches,
        "data_sources": {key: source["sha256"] for key, source in sources.items()},
        "residue_store_sha256": cfg.retrieval.residue_store_sha256,
        "token_bank_manifest_sha256": _digest(token_manifest_path),
        "token_bank_files": dict(token_bank.manifest["files"]),
        "input_dimensions": {key: archived["architecture"][key] for key in ("d_h", "d_g")},
        "code": {name: _digest(Path(__file__).with_name(name))
                 for name in ("model.py", "dataset.py", "device_batches.py", "loss.py", "metrics.py")},
        "runtime": {"torch": str(torch.__version__), "numpy": np.__version__, "cuda": torch.version.cuda},
    }
    if cfg.variant in WINDOW_VARIANTS:
        fingerprints["windows"] = window_policy(cfg)
        reference = window_reference(cfg, seed)
        fingerprints["window_reference"] = {"sha256": _digest(window_reference_path(cfg, seed)),
                                             "completed_epochs": reference["completed_epochs"]}
        for split in order:
            path, _ = window_cache_record(cfg, split, k)
            fingerprints["windows"][split] = {"cache_id": path.name, "complete_sha256": _digest(path / "complete.json")}
    config = json.loads(json.dumps(asdict(cfg), default=str, allow_nan=False))
    protected = (cfg.checkpoint.path, cfg.checkpoint.run_manifest, cfg.retrieval.train_bank, cfg.retrieval.general_bank)
    return CheckpointRun(run, resolved.pooling, k, config, fingerprints, protected)


def _identity(context: CheckpointRun) -> dict:
    return {"variant": context.run.variant, "seed": context.run.seed, "run_id": context.run.run_id,
            "k": context.k, "pooling": context.pooling, "fingerprints": context.fingerprints}


def _state(value: dict) -> EpochState:
    state = EpochState(**{**value, "history": tuple(value["history"])})
    integers = (state.completed_epoch, state.global_step, state.best_epoch, state.patience_count)
    _require(all(type(number) is int and number >= 0 for number in integers)
             and state.best_epoch <= state.completed_epoch and len(state.history) == state.next_epoch
             and all(isinstance(row, dict) for row in state.history)
             and isinstance(state.selection_metric, str) and bool(state.selection_metric.strip())
             and math.isfinite(state.best_score)
             and 0.0 <= state.best_threshold <= 1.0, "Invalid completed epoch or validation selection")
    return state


def _contract(config: dict) -> dict:
    # Resume paths and console cadence are independent of the recorded training contract.
    contract = {key: value for key, value in config.items() if key != "resume"}
    if "log" in contract:
        contract["log"] = {key: value for key, value in contract["log"].items() if key != "console_every_steps"}
    if config.get("variant") in ("RA", "RB"):
        contract["sweep"] = {key: value for key, value in config["sweep"].items()
                             if key not in ("window_candidate_k", "selection_seed")}
        if "runtime" in contract:
            contract["runtime"] = {key: value for key, value in contract["runtime"].items()
                                    if key != "reuse_validation_dataset"}
    elif "runtime" in contract:
        contract["runtime"] = {"reuse_validation_dataset": False, **contract["runtime"]}
    return contract


def _legacy_window_fingerprints(current: dict) -> dict:
    return {**current, "code": {**current["code"], **_LEGACY_WINDOW_CODE}}


def _pre_win04_fingerprints(current: dict) -> dict:
    return {**current, "code": {**current["code"], "model.py": _PRE_WIN04_MODEL}}


def window_reference_path(cfg: Config, seed: int) -> Path:
    suffix = f".{WINDOW_ATTENTION}" if cfg.variant == WINDOW_ATTENTION else ""
    return cfg.output.directory / cfg.output.run_id / f"window_reference{suffix}.seed_{seed}.json"


def window_reference_sources(cfg: Config, seed: int, variant: str = "RA") -> dict[str, Path]:
    root = cfg.output.directory / cfg.output.run_id
    run = root / variant / f"seed_{seed}"
    evaluation = run / "evaluation" / "validation" / variant
    _require(not (run / _PENDING).exists(), f"Complete {variant}'s pending checkpoint before checking the window reference")
    return {"last": run / _LAST, "best": run / _BEST, "training_identity": run / "training_identity.json",
            "summary": evaluation / "summary.json", "predictions": evaluation / "predictions.npz",
            "budget": root / "budget_lock.json", "frozen_manifest": cfg.checkpoint.run_manifest}


def window_reference(cfg: Config, seed: int) -> dict:
    path = window_reference_path(cfg, seed)
    _require(path.is_file(), f"Run --stage window-check --seed {seed} first: {path}")
    reference = _read_json(path)
    current = window_replay_code()
    compatible = (current,) if cfg.variant == WINDOW_ATTENTION else (current, *_PRE_WIN04_REPLAYS)
    _require(reference["format"] == "mf-window-reference-v1" and reference["seed"] == seed
             and reference["raw_replay"]["passed"] is True and reference["ra_replay"]["passed"] is True
             and reference["files"] == {key: _digest(source) for key, source in window_reference_sources(cfg, seed).items()}
             and reference["replay_code"] in compatible, "The checked RA/RAW reference or replay code changed")
    if cfg.variant == WINDOW_ATTENTION:
        control = reference["ra_k3_control"]
        if control != {"status": "skipped"}:
            sources = window_reference_sources(cfg, seed, "RA-K3")
            _require(control["replay"]["passed"] is True
                     and control["files"] == {key: _digest(source) for key, source in sources.items()},
                     "The checked RA-K3 control changed")
    return reference


def window_replay_code() -> dict:
    files = ("evaluate.py", "retriever.py", "model.py", "dataset.py", "device_batches.py", "trainer.py")
    return {file: _digest(Path(__file__).with_name(file)) for file in files}


def _load(path: Path, context: CheckpointRun) -> tuple[dict, EpochState]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing reranker checkpoint: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(f"Unreadable reranker checkpoint: {path}") from error
    required = {"identity", "config", "progress", "model", "optimizer", "scheduler", "scaler", "rng", "sampler"}
    _require(isinstance(payload, dict) and payload.get("format") == _FORMAT and required <= payload.keys(),
             f"Invalid reranker checkpoint schema: {path}")
    _require(all(isinstance(payload[key], dict) for key in ("identity", "config", "progress", "model", "optimizer", "rng")),
             f"Malformed reranker checkpoint state: {path}")
    expected = _identity(context)
    if context.run.variant != WINDOW_ATTENTION and "code" in context.fingerprints:
        compatible = [_pre_win04_fingerprints(context.fingerprints)]
        if context.run.variant in ("RA", "RB"):
            compatible.append(_legacy_window_fingerprints(context.fingerprints))
        recorded = payload["identity"].get("fingerprints")
        if recorded in compatible:
            expected["fingerprints"] = recorded
    changed = [key for key, value in expected.items() if payload["identity"].get(key) != value]
    _require(not changed, f"Reranker checkpoint identity differs in {changed}: {path}")
    _require(_contract(payload["config"]) == _contract(context.config), f"Reranker config differs: {path}")
    return payload, _state(payload["progress"])


def _model_check(context: CheckpointRun, model: WindowReranker) -> None:
    aggregation = context.fingerprints.get("windows", {}).get("aggregation", "mean")
    _require(model.pooling == context.pooling and model.window_aggregation == aggregation,
             "The reranker model uses a different variant readout or window aggregation")
    dims = context.fingerprints["input_dimensions"]
    _require(model.residue_projection.in_features == dims["d_h"] and model.go_projection.in_features == dims["d_g"]
             and model.go_projection.out_features == context.config["model"]["hidden_dim"]
             and model.head[2].p == context.config["model"]["dropout"],
             "The reranker model dimensions or dropout differ from the resolved run")


def _component(component: Stateful | None) -> dict | None:
    if component is None:
        return None
    kind = type(component)
    return {"type": f"{kind.__module__}.{kind.__qualname__}", "state": component.state_dict()}


def _selection(state: EpochState) -> tuple:
    return state.selection_metric, state.best_epoch, state.best_score, state.best_threshold


def _checked_best(path: Path, context: CheckpointRun, last: EpochState) -> tuple[dict, EpochState]:
    payload, best = _load(path, context)
    _require(best.completed_epoch == last.best_epoch and _selection(best) == _selection(last),
             f"Best checkpoint does not match the saved validation winner: {path}")
    return payload, best


def _check_destinations(context: CheckpointRun) -> Path:
    directory = context.run.directory
    protected = {path.resolve() for path in context.protected}
    _require(not protected.intersection((directory / name).resolve() for name in (_LAST, _BEST, _PENDING)),
             "Reranker checkpoint destinations overlap a frozen source")
    return directory


def _publish(directory: Path, state: EpochState) -> None:
    pending = directory / _PENDING
    if state.best_epoch == state.completed_epoch:
        atomic_alias(pending, directory / _BEST)
    atomic_alias(pending, directory / _LAST)
    pending.unlink()


def _recover(directory: Path, context: CheckpointRun) -> None:
    pending, last = directory / _PENDING, directory / _LAST
    if not pending.exists():
        return
    _, state = _load(pending, context)
    if last.exists():
        _, previous = _load(last, context)
        _require(state.completed_epoch == previous.next_epoch
                 or (state.completed_epoch == previous.completed_epoch and _digest(pending) == _digest(last)),
                 "Interrupted checkpoint publication conflicts with the latest committed epoch")
    else:
        _require(state.completed_epoch == 0, "Interrupted checkpoint publication has no preceding epoch")
    if state.best_epoch != state.completed_epoch:
        _checked_best(directory / _BEST, context, state)
    _publish(directory, state)


def save_epoch(
    context: CheckpointRun, state: EpochState, *, model: WindowReranker,
    optimizer: torch.optim.Optimizer, scheduler: Stateful | None,
    scaler: Stateful | None = None, sampler: Stateful | None = None,
    generators: Mapping[str, torch.Generator] | None = None,
) -> Path:
    """Publish epoch-end state after validation, scheduler and sampler updates."""
    _model_check(context, model)
    progress = json.loads(json.dumps(asdict(state), allow_nan=False))
    state = _state(progress)
    directory = _check_destinations(context)
    directory.mkdir(parents=True, exist_ok=True)
    last, best, pending = (directory / name for name in (_LAST, _BEST, _PENDING))
    with _exclusive(directory):
        _recover(directory, context)
        if last.exists():
            _, previous = _load(last, context)
            _require(state.completed_epoch == previous.next_epoch and state.global_step > previous.global_step
                     and state.selection_metric == previous.selection_metric
                     and state.history[:-1] == previous.history, "Checkpoint must extend the saved epoch and history")
            _checked_best(best, context, previous)
        else:
            _require(state.completed_epoch == 0 and context.run.resume_checkpoint is None and not best.exists(),
                     "The resolved checkpoint must be restored before continuing training")
        if state.best_epoch != state.completed_epoch:
            _checked_best(best, context, state)

        rng = capture_rng(dict(generators or {}))
        name, keys, offset, has_gauss, cached_gaussian = rng["numpy"]
        rng["numpy"] = (name, keys.tolist(), offset, has_gauss, cached_gaussian)
        atomic_torch_save({
            "format": _FORMAT, "identity": _identity(context), "config": context.config, "progress": progress,
            "model": model.state_dict(), "optimizer": _component(optimizer), "scheduler": _component(scheduler),
            "scaler": _component(scaler), "sampler": _component(sampler), "rng": rng,
        }, pending)
        _publish(directory, state)
    return last


def restore_training(
    context: CheckpointRun, *, model: WindowReranker,
    optimizer: torch.optim.Optimizer, scheduler: Stateful | None,
    scaler: Stateful | None = None, sampler: Stateful | None = None,
    generators: Mapping[str, torch.Generator] | None = None,
) -> EpochState | None:
    """Restore the YAML-selected checkpoint, or return None for a new run.

    Use the returned next_epoch and preserve its selection state and history.
    Pass DataLoader and RandomSampler generators by name. Pass a sampler
    object as well when it has extra state beyond its generator.
    """
    _model_check(context, model)
    directory = _check_destinations(context)
    selected = context.run.resume_checkpoint
    last, best, pending = (directory / name for name in (_LAST, _BEST, _PENDING))
    if selected is None:
        _require(not any(path.exists() for path in (last, best, pending)),
                 f"Reranker checkpoints already exist in {directory}; select a resume file in YAML")
        return None
    if not selected.is_file() and not (selected.resolve() == last.resolve() and pending.is_file()):
        raise FileNotFoundError(f"Missing YAML resume checkpoint: {selected}")
    directory.mkdir(parents=True, exist_ok=True)
    with _exclusive(directory):
        if pending.exists():
            _require(selected.resolve() == last.resolve(), "Resume from the YAML last.pt alias to finish a pending save")
            _recover(directory, context)
        payload, state = _load(selected, context)
        if last.exists():
            _require(_digest(last) == _digest(selected),
                     "The YAML checkpoint differs from the latest saved state in this run directory")
            _checked_best(best, context, state)
        else:
            source_best = selected if state.best_epoch == state.completed_epoch else selected.parent / _BEST
            _checked_best(source_best, context, state)

        components = {"optimizer": optimizer, "scheduler": scheduler, "scaler": scaler, "sampler": sampler}
        for key, component in components.items():
            live, saved = _component(component), payload[key]
            _require((live is None and saved is None) or
                     (live is not None and saved is not None and live["type"] == saved["type"]),
                     f"Reranker checkpoint {key} type differs from the active trainer")
        rng = payload["rng"]
        active_generators = dict(generators or {})
        _require(set(rng["loaders"]) == set(active_generators)
                 and len(rng["cuda"]) == torch.cuda.device_count(),
                 "Reranker checkpoint RNG generators or CUDA device count differ")
        model.load_state_dict(payload["model"], strict=True)
        for key, component in components.items():
            if component is not None:
                component.load_state_dict(payload[key]["state"])
        name, keys, offset, has_gauss, cached_gaussian = rng["numpy"]
        rng["numpy"] = (name, np.asarray(keys, dtype=np.uint32), offset, has_gauss, cached_gaussian)
        restore_rng(rng, active_generators)
        if not last.exists():
            atomic_alias(source_best, best)
            atomic_alias(selected, last)
    return state


def load_best(context: CheckpointRun, *, model: WindowReranker) -> EpochState:
    """Load the validation winner for this variant, seed, budget and data."""
    _model_check(context, model)
    directory = _check_destinations(context)
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing reranker checkpoint directory: {directory}")
    with _exclusive(directory):
        _recover(directory, context)
        _, last = _load(directory / _LAST, context)
        payload, best = _checked_best(directory / _BEST, context, last)
        model.load_state_dict(payload["model"], strict=True)
    return best
