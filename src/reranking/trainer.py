"""Fit one independently initialized MF reranker variant and seed."""

from __future__ import annotations

import argparse
from dataclasses import fields, replace
import hashlib
import json
import math
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from src.reranking.candidates import _atomic_json, _exclusive, _json_bytes
from src.reranking.checkpoints import (CheckpointRun, EpochState, _WIN01_TRAINER, _WIN03_TRAINER,
                                       _legacy_window_fingerprints, _pre_win04_fingerprints, prepare_checkpoint_run,
                                       restore_training, save_epoch, window_reference)
from src.reranking.config import LEARNED_VARIANTS, WINDOW_ATTENTION, WINDOW_VARIANTS, Config, load_config, resolve_variant
from src.reranking.dataset import CandidateBatch, CandidateDataset, collate
from src.reranking.device_batches import DeviceTokenBank, stage_cuda_tokens
from src.reranking.evaluate import evaluate_variant, open_cached_token_bank, prepare_validation_dataset
from src.reranking.go_tokens import GoTokenBank
from src.reranking.loss import _protein_bce_from_denominators, protein_bce, protein_candidate_counts
from src.reranking.model import WindowReranker
from src.reranking.protocol import _digest, _read_json, _require
from src.reranking.tracking import RunLogger


_SELECTION = "benchmark_protein_fmax"
_PAIRING_FORMAT = "mf-reranker-training-order-v1"
_LEGACY_SINGLE_WINDOW_TRAINERS = (
    "91022c2a89a9417a02108b8630264da83c5b6869c5137e134d8cf65b77591e73",  # 870caf3
    "36b327a5c053995f0270193ddb46ee1998fa4424e1ca844ae025b13a8a8a4066",  # 2f6a799
)
_LEGACY_TRAINER_SHA256 = (*_LEGACY_SINGLE_WINDOW_TRAINERS, _WIN01_TRAINER, _WIN03_TRAINER)


def _parameter_hash(model: WindowReranker) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        array = parameter.detach().cpu().numpy()
        digest.update(_json_bytes((name, array.shape, str(array.dtype))))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _initial_identity(context: CheckpointRun, model: WindowReranker, n_proteins: int) -> dict:
    settings = {key: context.config[key] for key in ("model", "bce", "optimizer", "runtime")}
    settings["runtime"] = {key: value for key, value in settings["runtime"].items()
                           if key != "reuse_validation_dataset"}
    first_order = torch.randperm(n_proteins, generator=torch.Generator().manual_seed(context.run.seed))
    return {
        "parameter_sha256": _parameter_hash(model),
        "first_epoch_protein_order_sha256": hashlib.sha256(first_order.numpy().astype("<i8").tobytes()).hexdigest(),
        "training_settings_sha256": hashlib.sha256(_json_bytes(settings)).hexdigest(),
        "input_fingerprints_sha256": hashlib.sha256(_json_bytes(context.fingerprints)).hexdigest(),
        "trainer_source_sha256": _digest(Path(__file__)),
        "n_train_proteins": n_proteins,
        "k": context.k,
        "scheduler": None,
    }


def _paired_record(context: CheckpointRun, initial: dict, history: tuple[dict, ...]) -> tuple[Path, dict]:
    """Compare metadata only. The peer's model and optimizer are never loaded."""
    run = context.run
    file_name = "training_identity.json"
    path = run.directory / file_name
    records = [(path, run.variant)]
    compatible = [initial]
    if run.variant != WINDOW_ATTENTION:
        previous = hashlib.sha256(_json_bytes(_pre_win04_fingerprints(context.fingerprints))).hexdigest()
        compatible.extend({**initial, "input_fingerprints_sha256": previous, "trainer_source_sha256": sha}
                          for sha in (_WIN01_TRAINER, _WIN03_TRAINER))
    if run.variant in ("RA", "RB"):
        peer = "RB" if run.variant == "RA" else "RA"
        records.append((run.directory.parent.parent / peer / run.directory.name / file_name, peer))
        legacy = hashlib.sha256(_json_bytes(_legacy_window_fingerprints(context.fingerprints))).hexdigest()
        compatible.extend({**initial, "input_fingerprints_sha256": legacy, "trainer_source_sha256": sha}
                          for sha in _LEGACY_SINGLE_WINDOW_TRAINERS)
    order = [row["candidate_order_sha256"] for row in history]
    for existing, variant in records:
        if not existing.exists():
            continue
        record = _read_json(existing)
        _require(record["format"] == _PAIRING_FORMAT and record["run_id"] == run.run_id
                 and record["variant"] == variant and record["seed"] == run.seed,
                 f"Unexpected paired training record: {existing}")
        _require(record["initial"] in compatible,
                 f"Initial weights, order, or shared training inputs differ from {variant} seed {run.seed}")
        previous = record["candidate_order_sha256_by_epoch"]
        if variant == run.variant:
            _require(len(previous) <= len(order), "Training identity is ahead of the restored checkpoint")
        overlap = min(len(previous), len(order))
        _require(previous[:overlap] == order[:overlap],
                 f"Natural candidate order differs from {variant} seed {run.seed}")
    return path, {
        "format": _PAIRING_FORMAT, "run_id": run.run_id, "variant": run.variant, "seed": run.seed,
        "initial": initial, "candidate_order_sha256_by_epoch": order,
    }


def _optimizer_step(
    model: WindowReranker, optimizer: torch.optim.Optimizer, batch: CandidateBatch,
    token_bank: GoTokenBank, device: torch.device, autocast_enabled: bool,
    device_tokens: DeviceTokenBank | None = None,
) -> float:
    counts = protein_candidate_counts(batch.pairs.protein_indices, len(batch.protein_ids))
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=device)
    seen = 0
    if device_tokens is None:
        chunks = batch.iter_chunks(token_bank)
    else:
        _require(device_tokens.source is token_bank and device_tokens.device == device,
                 "Resident GO tokens differ from the active bank or device")
        labels = batch.pairs.labels
        _require(bool(((labels == 0) | (labels == 1)).all()), "Valid candidates must have binary annotation targets")
        targets = labels.to(device, non_blocking=True)
        denominators = counts[batch.pairs.protein_indices].to(device, non_blocking=True)
        chunks = device_tokens.iter_chunks(batch)
    for chunk in chunks:
        inputs = chunk.inputs
        if device_tokens is None:
            inputs = replace(inputs, **{field.name: getattr(inputs, field.name).to(device) for field in fields(inputs)})
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
            if device_tokens is None:
                logits = model(inputs)
                loss = protein_bce(logits, chunk.pairs.labels, chunk.pairs.protein_indices, candidate_counts=counts)
            else:
                logits = model(inputs, window_mask_checked=True)
                rows = slice(seen, seen + len(chunk.pairs.labels))
                _require(logits.shape == targets[rows].shape, "Reranker returned misaligned training logits")
                loss = _protein_bce_from_denominators(logits, targets[rows], denominators[rows], counts.numel())
        loss.backward()
        total += loss.detach()
        seen += logits.numel()
    _require(seen == int(counts.sum()), "Training chunks differ from the complete optimizer batch")
    finite_gradients = torch.stack([parameter.grad.isfinite().all() for group in optimizer.param_groups
                                    for parameter in group["params"]])
    _require(bool(torch.isfinite(total) & finite_gradients.all()), "Nonfinite reranker loss or gradients")
    optimizer.step()
    return float(total.item())


def _train_epoch(
    cfg: Config, model: WindowReranker, optimizer: torch.optim.Optimizer, dataset: CandidateDataset,
    token_bank: GoTokenBank, generator: torch.Generator, logger: RunLogger, step: int,
    device_tokens: DeviceTokenBank | None = None,
) -> tuple[int, float, str]:
    model.train()
    device = next(model.parameters()).device
    amp = cfg.runtime.training_autocast == "bfloat16"
    size = cfg.optimizer.batch_size
    order = torch.randperm(len(dataset), generator=generator).tolist()
    digest = hashlib.sha256()
    epoch_loss = 0.0
    for start in range(0, len(order), size):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        proteins = [dataset[index] for index in order[start:start + size]]
        batch = collate(proteins, chunk_size=cfg.runtime.candidate_chunk_size)
        digest.update(_json_bytes(batch.protein_ids))
        digest.update(batch.pairs.go_ids.numpy().astype("<i8", copy=False).tobytes())
        loss = _optimizer_step(model, optimizer, batch, token_bank, device, amp, device_tokens)
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        step += 1
        epoch_loss += loss * len(proteins)
        logger.log_train(step=step, bce=loss, lr=optimizer.param_groups[0]["lr"],
                         elapsed_seconds=perf_counter() - started, n_proteins=len(proteins), peak_gpu_bytes=peak)
    return step, epoch_loss / len(order), digest.hexdigest()


def fit(cfg: Config, seed: int, token_bank: GoTokenBank) -> EpochState:
    """Fit one YAML variant and seed, selecting checkpoints on validation Fmax."""
    _require(cfg.variant in LEARNED_VARIANTS, "R0 is an untrained baseline and cannot be fitted")
    resolved = resolve_variant(cfg, cfg.variant)
    _require(cfg.bce.positive_weight is None, "The MF12 objective uses unweighted binary cross-entropy")
    context = prepare_checkpoint_run(cfg, seed, token_bank)
    dataset = CandidateDataset(cfg, "train", token_bank)
    _require(dataset.k == context.k and dataset.budget_sha256 == context.fingerprints["budget_sha256"],
             "Training candidates differ from the audited budget")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    sampler = torch.Generator().manual_seed(seed)
    dims = context.fingerprints["input_dimensions"]
    model = WindowReranker(dims["d_h"], dims["d_g"], resolved)
    initial = _initial_identity(context, model, len(dataset))
    reference = window_reference(cfg, seed) if cfg.variant in WINDOW_VARIANTS else None
    epochs = reference["completed_epochs"] if reference is not None else cfg.optimizer.epochs
    if reference is not None:
        keys = ("parameter_sha256", "first_epoch_protein_order_sha256", "training_settings_sha256", "n_train_proteins", "k")
        _require(all(initial[key] == reference["reference_initial"][key] for key in keys),
                 "Window experiment does not match RA's initial weights, data order or training settings")
    model.to(cfg.runtime.device)
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.optimizer.learning_rate, weight_decay=cfg.optimizer.weight_decay)
    training = {"model": model, "optimizer": optimizer, "scheduler": None, "generators": {"train_sampler": sampler}}
    state = restore_training(context, **training)
    history = state.history if state is not None else ()
    context.run.directory.mkdir(parents=True, exist_ok=True)
    group_dir = context.run.directory.parent.parent
    with _exclusive(group_dir):
        path, pairing = _paired_record(context, initial, history)
        _atomic_json(path, pairing)

    if state is not None:
        _require(state.selection_metric == _SELECTION, "Checkpoint selection metric differs from validation Fmax")
        if state.next_epoch >= epochs or (reference is None and state.patience_count >= cfg.optimizer.patience):
            return state
    next_epoch, step = (state.next_epoch, state.global_step) if state is not None else (0, 0)
    device_tokens = stage_cuda_tokens(token_bank, next(model.parameters()).device)
    validation_dataset = None
    with RunLogger(cfg, seed, k=context.k, token_cache_id=token_bank.directory.name, resume_state=state,
                   generators=training["generators"]) as logger:
        for epoch in range(next_epoch, epochs):
            step, train_bce, order_hash = _train_epoch(cfg, model, optimizer, dataset, token_bank, sampler,
                                                      logger, step, device_tokens)
            if reference is not None:
                _require(order_hash == reference["candidate_order_sha256_by_epoch"][epoch],
                         f"Training exposure differs from RA at epoch {epoch + 1}")
                if epoch + 1 == epochs:
                    _require(step == reference["global_step"], "Optimizer step budget differs from RA")
            optimizer.zero_grad(set_to_none=True)
            logger.log_validation_start(step=step, epoch=epoch)
            started = perf_counter()
            prepare_seconds = 0.0
            if cfg.runtime.reuse_validation_dataset and validation_dataset is None:
                validation_dataset = prepare_validation_dataset(cfg, token_bank, context.k)
                prepare_seconds = perf_counter() - started
            validation = evaluate_variant(cfg, "validation", seed=seed, token_bank=token_bank,
                                          model=model, save=False, device_tokens=device_tokens,
                                          validation_dataset=validation_dataset)[cfg.variant]
            score = float(validation.metrics[_SELECTION])
            threshold = float(validation.metrics["benchmark_best_threshold"])
            _require(math.isfinite(score) and 0 <= threshold <= 1, "Invalid validation score or threshold")
            improved = state is None or score > state.best_score
            best = (epoch, score, threshold) if improved else (state.best_epoch, state.best_score, state.best_threshold)
            history += ({"epoch": epoch, "global_step": step, "train_bce": train_bce,
                         "candidate_order_sha256": order_hash, _SELECTION: score,
                         "validation_best_threshold": threshold},)
            state = EpochState(epoch, step, _SELECTION, *best, 0 if improved else state.patience_count + 1, history)
            cost = validation.summary["cost"]
            logger.log_evaluation(split="validation", step=step, metrics=validation.metrics,
                                  elapsed_seconds=perf_counter() - started, n_proteins=len(validation.protein_ids),
                                  peak_gpu_bytes=cost["peak_gpu_memory_bytes"], epoch=epoch, selection=state,
                                  validation_cost={**cost, "setup_seconds": cost["setup_seconds"] + prepare_seconds})
            with _exclusive(group_dir):
                path, pairing = _paired_record(context, initial, history)
                save_epoch(context, state, **training)
                _atomic_json(path, pairing)
            if reference is None and state.patience_count >= cfg.optimizer.patience:
                break
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--variant", choices=LEARNED_VARIANTS, help="Override the YAML variant for this training run")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--token-bank", type=Path, required=True, help="Completed MF09 token cache")
    args = parser.parse_args()
    cfg = load_config(args.config, variant=args.variant, skip_r0_tokens=True)
    _require(cfg.variant in LEARNED_VARIANTS, "R0 is an untrained baseline and cannot be fitted")
    state = fit(cfg, args.seed, open_cached_token_bank(cfg, args.token_bank))
    print(json.dumps({"variant": cfg.variant, "seed": args.seed, "global_step": state.global_step,
                      "completed_epoch": state.completed_epoch, "best_epoch": state.best_epoch,
                      "best_validation_fmax": state.best_score, "best_validation_threshold": state.best_threshold}))


if __name__ == "__main__":
    main()
