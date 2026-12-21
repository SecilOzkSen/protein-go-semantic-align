"""Strict, immutable experiment configuration for the MF reranking pilot."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Literal, Optional, Union, get_args, get_origin, get_type_hints

import yaml


Variant = Literal["R0", "RA", "RB", "RRan", "RA-K3", "RA-K3-attn"]
Pooling = Literal["bypass", "mean", "attention"]
WindowAggregation = Literal["mean", "go_attention"]
ORIGINAL_VARIANTS = ("R0", "RA", "RB")
WINDOW_ATTENTION = "RA-K3-attn"
THREE_WINDOW_VARIANTS = ("RA-K3", WINDOW_ATTENTION)
WINDOW_VARIANTS = ("RRan", *THREE_WINDOW_VARIANTS)
LEARNED_VARIANTS = (*ORIGINAL_VARIANTS[1:], *WINDOW_VARIANTS)
_POOLING: dict[Variant, Pooling] = {"R0": "bypass", "RB": "attention",
                                   **dict.fromkeys(("RA", *WINDOW_VARIANTS), "mean")}


@dataclass(frozen=True)
class Paths:
    repo_root: Path
    data_root: Path
    residue_store: Path
    general_raw_dir: Path
    candidate_cache_dir: Path


@dataclass(frozen=True)
class Split:
    train_ids: Path
    train_ids_sha256: str
    validation_ids: Path
    validation_ids_sha256: str
    train_validation_labels: Path


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    sha256: str
    run_manifest: Path
    run_manifest_sha256: str
    config_source: Optional[Path] = None


@dataclass(frozen=True)
class Retrieval:
    train_bank: Path
    train_bank_sha256: str
    general_bank: Path
    general_bank_sha256: str
    active_go_count: int
    general_go_count: int
    active_go_ids_sha256: str
    general_go_ids_sha256: str
    general_raw_manifest_sha256: str
    residue_store_sha256: str
    windows_per_candidate: Literal[1]


@dataclass(frozen=True)
class Sweep:
    ks: tuple[int, ...]
    seeds: tuple[int, ...]
    window_candidate_k: int = 200
    selection_seed: int = 42

    @property
    def screening_seed(self) -> int:
        return self.seeds[0]


@dataclass(frozen=True)
class Model:
    hidden_dim: int
    dropout: float


@dataclass(frozen=True)
class Tokens:
    cache_dir: Path
    go_text: Path
    go_text_sha256: str
    encoder_id: str
    encoder_revision: str
    tokenizer_revision: str
    segment_max_length: int


@dataclass(frozen=True)
class BCE:
    positive_weight: Optional[float] = None


@dataclass(frozen=True)
class Optimizer:
    name: Literal["adamw"]
    learning_rate: float
    weight_decay: float
    epochs: int
    batch_size: int
    patience: int


@dataclass(frozen=True)
class Runtime:
    device: str
    scorer_batch_size: int
    scorer_autocast: Literal["disabled", "bfloat16"]
    scorer_torch_version: str
    candidate_chunk_size: int
    training_autocast: Optional[Literal["disabled", "bfloat16"]] = None
    reuse_validation_dataset: bool = False


@dataclass(frozen=True)
class Checks:
    replay_pairs: int
    raw_atol: float


@dataclass(frozen=True)
class Decision:
    minimum_validation_recall: float
    minimum_oracle_fmax_gap: float
    practical_fmax_difference: float


@dataclass(frozen=True)
class Bootstrap:
    seed: int
    repeats: int
    confidence: float


@dataclass(frozen=True)
class Log:
    every_steps: int
    mode: Literal["offline", "disabled"]
    console_every_steps: int = 500


@dataclass(frozen=True)
class Output:
    directory: Path
    run_id: str


@dataclass(frozen=True)
class Resume:
    checkpoint: Path
    variant: Literal["RA", "RB", "RRan", "RA-K3", "RA-K3-attn"]
    seed: int
    run_id: str


@dataclass(frozen=True)
class Config:
    variant: Variant
    paths: Paths
    split: Split
    checkpoint: Checkpoint
    retrieval: Retrieval
    sweep: Sweep
    runtime: Runtime
    checks: Checks
    decision: Decision
    bootstrap: Bootstrap
    log: Log
    output: Output
    model: Optional[Model] = None
    tokens: Optional[Tokens] = None
    bce: Optional[BCE] = None
    optimizer: Optional[Optimizer] = None
    resume: Optional[Resume] = None


@dataclass(frozen=True)
class Run:
    variant: Variant
    seed: int
    run_id: str
    directory: Path
    resume_checkpoint: Optional[Path]


@dataclass(frozen=True)
class ResolvedVariant:
    variant: Variant
    pooling: Pooling
    candidate_cache_id: str
    runs: tuple[Run, ...]
    model: Optional[Model]
    tokens: Optional[Tokens]
    bce: Optional[BCE]
    optimizer: Optional[Optimizer]
    window_aggregation: WindowAggregation = "mean"


def window_policy(cfg: Config) -> dict:
    """Describe the readout and the independently seeded window selection."""
    random = cfg.variant == "RRan"
    count = 3 if cfg.variant in THREE_WINDOW_VARIANTS else 1
    policy = {"policy": "score_blind_length_matched" if random else "go_responsibility",
              "windows_per_candidate": count,
              "selection_seed": cfg.sweep.selection_seed if cfg.variant in WINDOW_VARIANTS else None,
              "pooling": "equal_projected_window_means_overlap_retained_v1" if count > 1 else "single_window_v1"}
    if cfg.variant == WINDOW_ATTENTION:
        policy.update(aggregation="go_attention", pooling="go_token_attention_projected_window_means_overlap_retained_v1")
    return policy


class _StrictLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = {}
        for key, value in node.value:
            name = self.construct_object(key, deep=deep)
            if not isinstance(name, str) or name in result:
                raise ValueError(f"Expected a unique YAML string key at {key.start_mark}: {name!r}")
            result[name] = self.construct_object(value, deep=deep)
        return result


def _decode(value: Any, kind: Any, location: str, base: Path) -> Any:
    origin, args = get_origin(kind), get_args(kind)
    if origin is Union and len(args) == 2 and type(None) in args:
        concrete = next(arg for arg in args if arg is not type(None))
        return None if value is None else _decode(value, concrete, location, base)
    if is_dataclass(kind):
        if type(value) is not dict:
            raise ValueError(f"{location} must be a mapping")
        hints = get_type_hints(kind)
        unknown = value.keys() - hints.keys()
        if unknown:
            raise ValueError(f"Unknown fields in {location}: {', '.join(sorted(unknown))}")
        decoded = {key: _decode(item, hints[key], f"{location}.{key}", base) for key, item in value.items()}
        try:
            return kind(**decoded)
        except TypeError as exc:
            raise ValueError(f"{location}: {exc}") from exc
    if origin is tuple:
        if type(value) is not list:
            raise ValueError(f"{location} must be a YAML list")
        return tuple(_decode(item, args[0], f"{location}[{i}]", base) for i, item in enumerate(value))
    if origin is Literal and any(type(value) is type(option) and value == option for option in args):
        return value
    if kind is Path:
        return (base / Path(_decode(value, str, location, base)).expanduser()).resolve()
    if kind is str and type(value) is str and value and value == value.strip():
        def expand(match: re.Match[str]) -> str:
            name = match[1]
            setting = os.environ.get(name)
            if not setting or setting != setting.strip():
                raise ValueError(f"{location}: set the required environment variable {name}")
            return setting

        resolved = re.sub(r"\$\{([A-Za-z_][A-Za-z_0-9]*)\}", expand, value)
        if "${" in resolved:
            raise ValueError(f"{location}: unresolved environment placeholder")
        return resolved
    if kind in (int, bool) and type(value) is kind:
        return value
    if kind is float and type(value) in (int, float) and math.isfinite(value):
        return float(value)
    raise ValueError(f"Invalid {location}: {value!r}; expected {kind}")


def _validate(cfg: Config) -> None:
    for section in (cfg.split, cfg.checkpoint, cfg.retrieval, cfg.tokens):
        if section is None:
            continue
        for field in fields(section):
            if (field.name == "sha256" or field.name.endswith("_sha256")) and not re.fullmatch(
                r"[0-9a-f]{64}", getattr(section, field.name)
            ):
                raise ValueError(f"{type(section).__name__}.{field.name} must be a lowercase SHA256 digest")
    if cfg.split.train_ids == cfg.split.validation_ids or cfg.split.train_ids_sha256 == cfg.split.validation_ids_sha256:
        raise ValueError("Train and validation must use distinct split identities")
    max_k = min(cfg.retrieval.active_go_count, cfg.retrieval.general_go_count)
    if (not cfg.sweep.ks or tuple(sorted(set(cfg.sweep.ks))) != cfg.sweep.ks
            or not 1 <= cfg.sweep.ks[0] <= cfg.sweep.ks[-1] <= max_k):
        raise ValueError(f"sweep.ks must be strictly increasing, unique and within both GO universes (1..{max_k})")
    if not cfg.sweep.seeds or len(set(cfg.sweep.seeds)) != len(cfg.sweep.seeds) or min(cfg.sweep.seeds) < 0:
        raise ValueError("sweep.seeds must contain distinct nonnegative integers")
    if cfg.sweep.window_candidate_k < 1 or cfg.sweep.selection_seed < 0:
        raise ValueError("Window experiment budget must be positive and selection seed nonnegative")
    if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", cfg.runtime.device):
        raise ValueError("runtime.device must identify CPU or CUDA")
    if cfg.runtime.device == "cpu" and "bfloat16" in (cfg.runtime.scorer_autocast, cfg.runtime.training_autocast):
        raise ValueError("The frozen scorer does not use CUDA bfloat16 autocast on CPU")
    if (min(cfg.runtime.scorer_batch_size, cfg.runtime.candidate_chunk_size,
            cfg.checks.replay_pairs, cfg.log.every_steps, cfg.log.console_every_steps) < 1 or cfg.checks.raw_atol <= 0):
        raise ValueError("Batch size, candidate chunk, replay pairs, log interval and RAW tolerance must be positive")
    if not all(0 < value <= 1 for value in (cfg.decision.minimum_validation_recall,
                                            cfg.decision.minimum_oracle_fmax_gap,
                                            cfg.decision.practical_fmax_difference)):
        raise ValueError("Decision thresholds must be in (0, 1]")
    if cfg.bootstrap.seed < 0 or cfg.bootstrap.repeats < 2 or not 0 < cfg.bootstrap.confidence < 1:
        raise ValueError("Invalid bootstrap seed, repeat count or confidence level")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", cfg.output.run_id):
        raise ValueError("output.run_id must be a single filesystem-safe identifier")
    if cfg.model and (cfg.model.hidden_dim < 1 or not 0 <= cfg.model.dropout < 1):
        raise ValueError("Invalid shared model dimensions or dropout")
    if cfg.tokens and cfg.tokens.segment_max_length < 1:
        raise ValueError("tokens.segment_max_length must be positive")
    if cfg.bce and cfg.bce.positive_weight is not None and cfg.bce.positive_weight <= 0:
        raise ValueError("bce.positive_weight must be positive")
    opt = cfg.optimizer
    if opt and (opt.learning_rate <= 0 or opt.weight_decay < 0 or opt.batch_size < 1
                or not 1 <= opt.patience <= opt.epochs):
        raise ValueError("Invalid shared optimizer settings")


def _candidate_cache_id(cfg: Config) -> str:
    # These identities describe frozen natural candidates, apart from training and labels.
    retrieval = {field.name: getattr(cfg.retrieval, field.name)
                 for field in fields(Retrieval) if field.name.endswith("_sha256")}
    payload = {
        "protocol": "mf-b3-fa-natural-topk-single-window-v1",
        "checkpoint_sha256": cfg.checkpoint.sha256,
        "run_manifest_sha256": cfg.checkpoint.run_manifest_sha256,
        "train_ids_sha256": cfg.split.train_ids_sha256,
        "validation_ids_sha256": cfg.split.validation_ids_sha256,
        "device_type": cfg.runtime.device.split(":")[0],
        "batch_size": cfg.runtime.scorer_batch_size,
        "autocast": cfg.runtime.scorer_autocast,
        "torch_version": cfg.runtime.scorer_torch_version,
        "active_go_count": cfg.retrieval.active_go_count,
        "general_go_count": cfg.retrieval.general_go_count,
        "windows_per_candidate": cfg.retrieval.windows_per_candidate,
        "ks": cfg.sweep.ks,
        **retrieval,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def resolve_variant(cfg: Config, variant: Variant) -> ResolvedVariant:
    """Resolve the only experiment switch against the shared settings."""
    if type(variant) is not str or variant not in _POOLING:
        raise ValueError(f"Unsupported variant: {variant!r}")
    _validate(cfg)
    resume = cfg.resume
    if resume and (resume.variant != variant or resume.seed not in cfg.sweep.seeds
                   or resume.run_id != cfg.output.run_id or resume.checkpoint == cfg.checkpoint.path):
        raise ValueError("Resume must identify the same learned variant, configured seed and run ID with a reranker checkpoint")
    learned = variant != "R0"
    if variant in WINDOW_VARIANTS and cfg.sweep.window_candidate_k not in cfg.sweep.ks:
        raise ValueError("sweep.window_candidate_k must be one of the shared GO budgets")
    if learned and any(value is None for value in (cfg.model, cfg.tokens, cfg.bce, cfg.optimizer,
                                                   cfg.runtime.training_autocast)):
        raise ValueError(f"{variant} requires shared model, tokens, BCE, optimizer and training precision")
    runs = tuple(Run(variant, seed, cfg.output.run_id,
                     cfg.output.directory / cfg.output.run_id / variant / f"seed_{seed}",
                     resume.checkpoint if resume and resume.seed == seed else None) for seed in cfg.sweep.seeds)
    return ResolvedVariant(variant, _POOLING[variant], _candidate_cache_id(cfg), runs,
                           cfg.model if learned else None, cfg.tokens if learned else None,
                           cfg.bce if learned else None, cfg.optimizer if learned else None,
                           "go_attention" if variant == WINDOW_ATTENTION else "mean")


def load_config(
    path: Union[str, Path], *, variant: Variant | None = None, skip_r0_tokens: bool = False,
    ignore_resume: bool = False,
) -> Config:
    """Read one YAML, allowing non-training stages to omit the resume target."""
    path = Path(path).expanduser().resolve()
    with path.open(encoding="utf-8") as handle:
        try:
            raw = yaml.load(handle, Loader=_StrictLoader)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
    if isinstance(raw, dict):
        if variant is not None:
            raw["variant"] = variant
        if skip_r0_tokens and raw.get("variant") == "R0":
            raw["tokens"] = None
        if ignore_resume:
            raw["resume"] = None
    cfg = _decode(raw, Config, "config", path.parent)
    resolve_variant(cfg, cfg.variant)
    return cfg
