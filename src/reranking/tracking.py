"""Common local and offline tracking for the MF reranking pilot."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
from numbers import Real
import os
from pathlib import Path
import re
import tempfile
from typing import TYPE_CHECKING, Mapping

from src.ablations.b3_frequency_infonce.checkpoints import capture_rng, restore_rng
from src.reranking.candidates import _atomic_json, _exclusive, _json_bytes
from src.reranking.config import Config, resolve_variant
from src.reranking.protocol import _read_json, _require

if TYPE_CHECKING:
    import torch
    from src.reranking.checkpoints import EpochState


_FORMAT = "mf-reranking-tracking-v1"


@contextmanager
def _preserve_rng(generators):
    state = capture_rng(generators)
    try:
        yield
    finally:
        restore_rng(state, generators)


def _number(value: Real, name: str) -> float:
    _require(isinstance(value, Real) and not isinstance(value, bool)
             and math.isfinite(value), f"Expected finite scalar {name}")
    return float(value)


def _cost(elapsed_seconds, n_items, peak_gpu_bytes, *, unit="protein") -> dict:
    seconds = _number(elapsed_seconds, "elapsed_seconds")
    _require(seconds >= 0 and type(n_items) is int and n_items > 0, "Invalid elapsed time or item count")
    _require(peak_gpu_bytes is None or (type(peak_gpu_bytes) is int and peak_gpu_bytes >= 0),
             "Peak GPU memory must be a nonnegative byte count or None")
    return {"elapsed_seconds": seconds, f"n_{unit}s": n_items, f"seconds_per_{unit}": seconds / n_items,
            "peak_gpu_memory_bytes": peak_gpu_bytes}


def _read_events(path: Path, *, recover_tail: bool = False) -> tuple[list[dict], bool]:
    lines = path.read_bytes().splitlines(keepends=True) if path.exists() else []
    torn = bool(lines and not lines[-1].endswith(b"\n"))
    _require(not torn or recover_tail, f"Incomplete tracking event in {path}")
    if torn:
        lines.pop()
    return [json.loads(line) for line in lines], torn


def _replace_events(path: Path, rows: list[dict]) -> None:
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=path.parent) as temp:
        staged = Path(temp) / path.name
        with staged.open("wb") as stream:
            for row in rows:
                stream.write(_json_bytes(row) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        staged.replace(path)


def _append_event(path: Path, row: dict) -> None:
    with path.open("ab") as stream:
        stream.write(_json_bytes(row) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def _stamp(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


class RunLogger:
    """Record allowlisted metrics using MF13's optimizer step on resume."""

    def __init__(
        self, cfg: Config, seed: int, *, k: int, token_cache_id: str | None = None,
        resume_state: EpochState | None = None, generators: Mapping[str, torch.Generator] | None = None,
    ) -> None:
        resolved = resolve_variant(cfg, cfg.variant)
        _require(type(seed) is int and seed in cfg.sweep.seeds and type(k) is int and k in cfg.sweep.ks,
                 "Tracking seed and K must belong to the configured sweep")
        run = next(item for item in resolved.runs if item.seed == seed)
        _require((run.resume_checkpoint is None) == (resume_state is None),
                 "Pass the restored MF13 state for the YAML-selected training checkpoint")
        _require(resume_state is None or (type(resume_state.global_step) is int and resume_state.global_step >= 0),
                 "Invalid trainer step in the restored MF13 state")
        _require(token_cache_id is None or re.fullmatch(r"[0-9a-f]{64}", token_cache_id) is not None,
                 "Use the shared token cache SHA256 ID, not a cache path")
        group = run.run_id
        self.run_id = hashlib.sha256(_json_bytes([group, run.variant, seed])).hexdigest()[:20]
        self.identity = {"run_id": self.run_id, "group": group, "variant": run.variant, "seed": seed, "k": k,
                         "candidate_cache_id": resolved.candidate_cache_id, "token_cache_id": token_cache_id}
        self._event_identity = {key: self.identity[key] for key in ("run_id", "candidate_cache_id", "token_cache_id", "k")}
        self.directory = run.directory / "tracking"
        self._shared_dir = cfg.output.directory / group
        self._history = self.directory / "metrics.jsonl"
        self._summary = self.directory / "summary.json"
        self._every_steps = cfg.log.every_steps
        self._console_every_steps = cfg.log.console_every_steps
        self._generators = dict(generators or {})
        self._wandb = None
        self._closed = False
        self._last_step = resume_state.global_step if resume_state is not None else 0
        self._latest = {}
        self.directory.mkdir(parents=True, exist_ok=True)
        with _exclusive(self.directory):
            if self._summary.exists():
                recorded = _read_json(self._summary)
                _require(recorded["format"] == _FORMAT and recorded["identity"] == self.identity,
                         "Existing tracking summary belongs to a different run or cache")
            rows, torn = _read_events(self._history, recover_tail=resume_state is not None)
            _require(not rows or resume_state is not None or run.variant == "R0",
                     "Existing training history requires a YAML resume checkpoint")
            previous_step = 0
            kept = []
            for row in rows:
                step = row["trainer_step"]
                _require(all(key in row and row[key] == value for key, value in self._event_identity.items())
                         and type(step) is int and step >= previous_step,
                         "Tracking history has a mismatched run, budget or cache ID, or unordered trainer steps")
                previous_step = step
                if resume_state is None or step <= self._last_step:
                    kept.append(row)
                    self._latest[row["channel"]] = row
            self._superseded = len(rows) - len(kept) + int(torn)
            if self._superseded or not self._history.exists():
                _replace_events(self._history, kept)
            if resume_state is None:
                self._last_step = previous_step
            self._n_events = len(kept)
            self._history_stamp = _stamp(self._history)
            self._write_summary()
        if cfg.log.mode == "offline":
            self._start_offline()

    def _start_offline(self) -> None:
        with _preserve_rng(self._generators):
            try:
                import wandb
            except ImportError as exc:
                raise RuntimeError("Install the repository's W&B dependency or use log.mode: disabled") from exc
            group = self.identity["group"]
            self._wandb = wandb.init(
                id=self.run_id, project=group.replace(".", "-"), group=group, mode="offline",
                name=f"{self.identity['variant']}-seed-{self.identity['seed']}",
                dir=str(self.directory), config=self.identity, reinit="create_new",
                settings=wandb.Settings(console="off", silent=True, disable_code=True, disable_git=True, x_disable_meta=True,
                                        x_disable_stats=True, x_disable_machine_info=True, x_save_requirements=False),
            )
            # Keep the established trainer axis independently of SDK history rows.
            self._wandb.define_metric("trainer_step")
            self._wandb.define_metric("*", step_metric="trainer_step")
            self._wandb.summary["last_trainer_step"] = self._last_step

    def _write_summary(self) -> None:
        _atomic_json(self._summary, {
            "format": _FORMAT, "identity": self.identity, "n_events": self._n_events,
            "last_trainer_step": self._last_step, "latest": self._latest,
            "superseded_events_on_open": self._superseded,
        })

    def _record(self, stage: str, step: int, values: dict, *, scope: str | None = None) -> None:
        _require(not self._closed, "The run logger is closed")
        _require(type(step) is int and step >= self._last_step, "Tracking step predates the checkpoint or last event")
        channel = stage if scope is None else f"{stage}/{scope}"
        cost_scope = "baseline_evaluation" if self.identity["variant"] == "R0" else "reranker"
        row = {**self._event_identity, "stage": stage, "channel": channel, "trainer_step": step,
               "cost_scope": cost_scope, **values}
        previous = self._latest.get(channel)
        if previous is not None and previous["trainer_step"] == step:
            _require(previous == row, f"A different {channel} event is already saved at trainer step {step}")
            return
        with _exclusive(self.directory):
            _require(_stamp(self._history) == self._history_stamp, "Tracking history changed in another writer")
            _append_event(self._history, row)
            self._history_stamp = _stamp(self._history)
            self._n_events += 1
            self._last_step = step
            self._latest[channel] = row
            self._write_summary()
        if self._wandb is not None:
            with _preserve_rng(self._generators):
                self._wandb.log({"trainer_step": step, **{f"{channel}/{key}": value for key, value in values.items()
                                                           if value is not None}}, commit=True)
                self._wandb.summary["last_trainer_step"] = step

    def _console(self, event: str, step: int, *, epoch: int | None = None, metrics: dict | None = None) -> None:
        message = (f"[MF {event}] {self.identity['variant']}/{self.identity['seed']} "
                   f"step={step} K={self.identity['k']}")
        if epoch is not None:
            message += f" epoch={epoch + 1}"
        if metrics is not None:
            message += f" {_json_bytes(metrics).decode('utf-8')}"
        print(message, flush=True)

    def log_train(self, *, step: int, bce: float, lr: float, elapsed_seconds: float,
                  n_proteins: int, peak_gpu_bytes: int | None = None) -> None:
        """Report optimizer steps at the configured tracking and console intervals."""
        _require(self.identity["variant"] != "R0", "R0 has no training BCE or learning rate")
        _require(type(step) is int and step > 0 and step >= self._last_step, "Invalid optimizer step for logging")
        track = step % self._every_steps == 0
        console = step % self._console_every_steps == 0
        if track or console:
            values = {"bce": _number(bce, "bce"), "learning_rate": _number(lr, "lr"),
                      **_cost(elapsed_seconds, n_proteins, peak_gpu_bytes)}
            if elapsed_seconds > 0:
                values["proteins_per_second"] = n_proteins / elapsed_seconds
                values["protein_go_pairs_per_second"] = n_proteins * self.identity["k"] / elapsed_seconds
            if track:
                self._record("train", step, values)
            if console:
                self._console("TRAIN", step, metrics=values)

    def log_validation_start(self, *, step: int, epoch: int) -> None:
        """Announce epoch validation before scoring starts."""
        self._console("VALIDATION START", step, epoch=epoch)

    def log_evaluation(
        self, *, split: str, step: int, metrics: Mapping, elapsed_seconds: float, n_proteins: int,
        peak_gpu_bytes: int | None = None, epoch: int | None = None, scope: str = "top_k",
        selection: EpochState | None = None,
        validation_cost: Mapping | None = None,
    ) -> None:
        """Record MF07 metrics while keeping validation selection away from General."""
        _require(split in ("validation", "general") and scope in ("top_k", "full")
                 and (scope == "top_k" or self.identity["variant"] == "R0"), "Invalid evaluation split or score scope")
        _require(epoch is None or (type(epoch) is int and epoch >= 0 and self.identity["variant"] != "R0"),
                 "An epoch may only describe learned reranker progress")
        _require(selection is None or (split == "validation" and self.identity["variant"] != "R0"
                                       and selection.global_step == step and selection.completed_epoch == epoch),
                 "A checkpoint selection must match the validation epoch and trainer step")
        k = self.identity["k"]
        retrieval = metrics["retrieval"][k]
        values = {
            "protein_fmax": metrics["benchmark_protein_fmax"],
            "protein_pr_trapezoidal_aupr": metrics["benchmark_protein_pr_trapezoidal_aupr"],
            "protein_map_at_k": retrieval["protein_mean_truncated_ap_at_k"],
            "recall_at_k": retrieval["recall_at_k"],
            "recall_at_fixed_threshold": metrics["benchmark_recall_at_fixed"],
            "fixed_threshold": metrics["fixed_threshold"],
        }
        if split == "validation":
            values["validation_best_threshold"] = metrics["benchmark_best_threshold"]
            if selection is not None:
                values["selection_threshold"] = selection.best_threshold
            elif self.identity["variant"] == "R0":
                values["selection_threshold"] = metrics["benchmark_best_threshold"]
        row = {key: _number(value, key) for key, value in values.items()}
        if epoch is not None:
            row["epoch"] = epoch
        if selection is not None:
            row["selection_epoch"] = selection.best_epoch
        row.update(_cost(elapsed_seconds, n_proteins, peak_gpu_bytes))
        if validation_cost is not None:
            _require(split == "validation", "Validation timings require the validation split")
            row.update({key: _number(validation_cost[key], key)
                        for key in ("setup_seconds", "reranker_seconds", "metrics_seconds")})
        if elapsed_seconds > 0:
            row["proteins_per_second"] = n_proteins / elapsed_seconds
        self._record(split, step, row, scope=scope)
        if split == "validation" and epoch is not None:
            console_metrics = {key: value for key, value in row.items() if key != "epoch"}
            console_metrics.update({key: value for key, value in metrics.items()
                                    if key.startswith("benchmark_") or key == "candidate_coverage_recall"})
            console_metrics.update({key: value for key, value in retrieval.items() if key.startswith("benchmark_")})
            if selection is not None:
                console_metrics.update(selection_epoch=selection.best_epoch + 1, patience_count=selection.patience_count)
                if selection.history and "train_bce" in selection.history[-1]:
                    console_metrics["train_bce"] = selection.history[-1]["train_bce"]
            self._console("VALIDATION RESULT", step, epoch=epoch, metrics=console_metrics)

    def log_extraction(self, *, cache: str, elapsed_seconds: float, n_items: int,
                       peak_gpu_bytes: int | None = None, split: str | None = None) -> None:
        """Log a measured cache build once in the shared experiment cost ledger."""
        _require(not self._closed, "The run logger is closed")
        _require((cache == "candidates" and split in ("train", "validation", "general"))
                 or (cache == "go_tokens" and split is None), "Invalid shared extraction cache or split")
        cache_id = self.identity["candidate_cache_id" if cache == "candidates" else "token_cache_id"]
        _require(cache_id is not None, "A cache ID is required to log its shared extraction cost")
        path = self._shared_dir / "shared_extraction.jsonl"
        key = {"group": self.identity["group"], "cache": cache, "cache_id": cache_id, "split": split}
        unit = "protein" if cache == "candidates" else "go_term"
        row = {**key, "cost_scope": "shared_extraction", **_cost(elapsed_seconds, n_items, peak_gpu_bytes, unit=unit)}
        with _exclusive(self._shared_dir):
            history, _ = _read_events(path)
            previous = next((event for event in history if all(event[field] == value for field, value in key.items())), None)
            if previous is not None:
                _require(previous == row, "A different extraction cost is already saved for this cache")
                return
            _append_event(path, row)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._wandb is not None:
                with _preserve_rng(self._generators):
                    self._wandb.finish()

    def __enter__(self) -> RunLogger:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
