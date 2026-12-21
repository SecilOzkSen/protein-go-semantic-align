"""Run the MF reranking experiment by explicit, restartable stages."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

from src.reranking.config import (ORIGINAL_VARIANTS, WINDOW_ATTENTION, WINDOW_VARIANTS, Config, Run, Variant,
                                  load_config, resolve_variant, window_policy)
from src.reranking.protocol import _digest, _read_json, _require

if TYPE_CHECKING:
    from src.reranking.go_tokens import GoTokenBank


_VARIANTS = ORIGINAL_VARIANTS
_STAGES = ("dry-run", "window-check", "prepare", "train", "evaluate", "compare", "validation", "freeze", "general")
_PREPARED = "prepared_inputs.json"
_FROZEN = "experiment_lock.json"
_FROZEN_FORMAT = "mf-reranking-frozen-experiment-v1"


@dataclass(frozen=True)
class Budget:
    record: dict
    restricted: dict
    sha256: str

    @property
    def k(self) -> int:
        return self.record["k"]


def _root(cfg: Config) -> Path:
    return cfg.output.directory / cfg.output.run_id


def _variant(cfg: Config, variant: Variant) -> Config:
    resume = cfg.resume if cfg.resume is not None and cfg.resume.variant == variant else None
    return replace(cfg, variant=variant, resume=resume, tokens=None if variant == "R0" else cfg.tokens)


def _cache_id(cfg: Config) -> str:
    return resolve_variant(_variant(cfg, "R0"), "R0").candidate_cache_id


def _budget(cfg: Config) -> Budget:
    from src.reranking.compare import _lock

    path = _root(cfg) / "budget_lock.json"
    _require(path.is_file(), "Run --stage prepare to publish the MF08 validation budget")
    record, selected, digest = _lock(cfg, path, _cache_id(cfg))
    directory = cfg.paths.candidate_cache_dir / _cache_id(cfg) / "validation"
    for file, key in (("manifest.json", "validation_manifest_sha256"), ("complete.json", "validation_complete_sha256")):
        _require(_digest(directory / file) == record[key], f"MF08 validation cache changed: {file}")
    _require(_digest(path) == digest, "MF08 budget changed during inspection")
    return Budget(record, selected, digest)


def _jobs(cfg: Config, variants: tuple[Variant, ...], seed: int | None):
    configs = {variant: _variant(cfg, variant) for variant in variants}
    runs = {(variant, run.seed): run for variant, selected in configs.items()
            for run in resolve_variant(selected, variant).runs}
    if "R0" in configs:
        yield configs["R0"], runs["R0", cfg.sweep.screening_seed]
    for current_seed in cfg.sweep.seeds if seed is None else (seed,):
        for variant in variants:
            if variant != "R0":
                yield configs[variant], runs[variant, current_seed]


@contextmanager
def _stage_lock(cfg: Config, relative: Path):
    from src.reranking.candidates import _exclusive

    directory = _root(cfg) / ".mf18" / relative
    directory.mkdir(parents=True, exist_ok=True)
    with _exclusive(directory):
        yield


def _run_lock(cfg: Config, run: Run):
    return _stage_lock(cfg, Path(run.variant) / run.directory.name)


def _token_identity(cfg: Config, budget: Budget, bank: GoTokenBank) -> dict:
    return {"format": "mf-reranking-prepared-inputs-v1", "run_id": cfg.output.run_id,
            "candidate_cache_id": _cache_id(cfg), "budget_sha256": budget.sha256,
            "token_cache_id": bank.directory.name, "token_manifest_sha256": _digest(bank.directory / "manifest.json")}


def _prepared_bank(cfg: Config, budget: Budget) -> GoTokenBank:
    from src.reranking.dataset import _token_compatible
    from src.reranking.evaluate import open_cached_token_bank

    path = _root(cfg) / _PREPARED
    _require(path.is_file(), "Run --stage prepare with RA, RB or all to bind the shared MF09 bank")
    record = _read_json(path)
    bank_id = record["token_cache_id"]
    _require(isinstance(bank_id, str) and len(bank_id) == 64 and all(c in "0123456789abcdef" for c in bank_id),
             "Invalid prepared token cache identity")
    _require(cfg.tokens is not None, "A learned stage requires configured GO tokens")
    bank = open_cached_token_bank(cfg, cfg.tokens.cache_dir / bank_id)
    _require(record == _token_identity(cfg, budget, bank), "Prepared MF09 bank or MF08 budget identity changed")
    source = _read_json(cfg.checkpoint.run_manifest)
    _token_compatible(cfg, bank, source["config"], source["architecture"]["d_g"])
    return bank


def _prepare(cfg: Config, variants: tuple[Variant, ...]) -> tuple[Budget, GoTokenBank | None]:
    from src.reranking.baseline import select_budget
    from src.reranking.candidates import _atomic_json, export_candidates, load_budget_lock

    shared = _variant(cfg, "R0")
    lock_path = _root(cfg) / "budget_lock.json"
    with _stage_lock(cfg, Path("prepare")):
        if len(variants) == 1 and variants[0] in WINDOW_VARIANTS:
            from src.reranking.candidates import prepare_window_cache, window_cache_record

            budget = _budget(cfg)
            bank = _prepared_bank(cfg, budget)
            for split in ("train", "validation"):
                path = prepare_window_cache(cfg, split, budget.k)
                _, record = window_cache_record(cfg, split, budget.k)
                print(f"[WIN01 COVERAGE] {cfg.variant} {split} {path} {json.dumps(record['coverage'], sort_keys=True)}", flush=True)
            return budget, bank
        if not lock_path.exists():
            export_candidates(shared, "validation")
            decision = select_budget(shared)
            if decision["status"] != "selected":
                raise ValueError(f"MF08 stopped: {decision['reason']}")
        budget = _budget(cfg)
        _require(load_budget_lock(shared, lock_path) == (budget.k, budget.sha256), "MF08 budget audit failed")
        print(f"[MF18 BUDGET] K={budget.k} {lock_path}", flush=True)
        learned = next((variant for variant in variants if variant != "R0"), None)
        if learned is None:
            return budget, None
        export_candidates(shared, "train")
        selected = _variant(cfg, learned)
        receipt = _root(cfg) / _PREPARED
        if receipt.exists():
            bank = _prepared_bank(selected, budget)
        else:
            from src.reranking.go_tokens import build_token_bank

            bank = build_token_bank(selected)
            _atomic_json(receipt, _token_identity(selected, budget, bank))
        print(f"[MF18 TOKENS] {bank.directory}", flush=True)
        return budget, bank


def _training_state(cfg: Config, run: Run, bank: GoTokenBank, budget: Budget):
    from src.reranking.candidates import _exclusive
    from src.reranking.checkpoints import _checked_best, _load, prepare_checkpoint_run

    last_path, best_path = (run.directory / name for name in ("last.pt", "best.pt"))
    _require(last_path.is_file() and best_path.is_file(), f"Missing MF16 epoch checkpoints: {run.directory}")
    context = prepare_checkpoint_run(cfg, run.seed, bank)
    _require(context.fingerprints["budget_sha256"] == budget.sha256, "Training budget changed")
    with _exclusive(run.directory):
        _require(not (run.directory / ".pending.pt").exists(), "Resume the pending epoch via YAML before evaluation")
        _, last = _load(last_path, context)
        _, best = _checked_best(best_path, context, last)
        _require(last.selection_metric == "benchmark_protein_fmax", "Unexpected checkpoint selection metric")
        return last, {"sha256": _digest(best_path), "epoch": best.completed_epoch, "threshold": best.best_threshold}


def _finished(cfg: Config, state, seed: int | None = None) -> bool:
    if cfg.variant in WINDOW_VARIANTS:
        from src.reranking.checkpoints import window_reference

        reference = window_reference(cfg, seed)
        return state.next_epoch == reference["completed_epochs"] and state.global_step == reference["global_step"]
    return state.next_epoch >= cfg.optimizer.epochs or state.patience_count >= cfg.optimizer.patience


def _train(cfg: Config, run: Run, bank: GoTokenBank, budget: Budget) -> None:
    from src.reranking.trainer import fit

    last, best, pending = (run.directory / name for name in ("last.pt", "best.pt", ".pending.pt"))
    with _run_lock(cfg, run):
        if not pending.exists() and last.is_file() and best.is_file():
            state, _ = _training_state(cfg, run, bank, budget)
            if _finished(cfg, state, run.seed):
                if run.resume_checkpoint is not None:
                    _require(_digest(run.resume_checkpoint) == _digest(last), "YAML resume differs from the last checkpoint")
                print(f"[MF18 SKIP] {run.variant}/{run.seed} training complete", flush=True)
                return
        if any(path.exists() for path in (last, best, pending)):
            _require(run.resume_checkpoint is not None,
                     f"Use YAML resume for the interrupted run {run.variant}/{run.seed}: {last}")
        history = run.directory / "tracking" / "metrics.jsonl"
        if not any(path.exists() for path in (last, best, pending)) and history.is_file() and history.stat().st_size:
            _require(run.resume_checkpoint is not None,
                     f"Training history exists without an epoch checkpoint: {run.directory}. Preserve it before starting a new run ID.")
        print(f"[MF18 TRAIN] {run.variant}/{run.seed} on {cfg.runtime.device}", flush=True)
        state = fit(cfg, run.seed, bank)
        _require(_finished(cfg, state, run.seed), f"Training returned before its stopping condition: {run.directory}")


def _evaluation_records(cfg: Config, run: Run, split: str, budget: Budget,
                        bank: GoTokenBank | None, winner: dict | None) -> list[dict]:
    from src.reranking.compare import _check_summary

    names = ("R0-full", "R0-at-K") if run.variant == "R0" else (run.variant,)
    records = []
    for name in names:
        directory = run.directory / "evaluation" / split / name
        path = directory / "summary.json"
        summary = _read_json(path)
        _check_summary(summary, name, run.seed, split, cfg, budget.record, budget.sha256)
        identity = summary["identity"]
        threshold = (budget.record["r0_full"] if name == "R0-full" else budget.restricted)["benchmark_best_threshold"]
        if winner is not None:
            _require(identity["reranker_checkpoint_sha256"] == winner["sha256"]
                     and identity["selected_validation_epoch"] == winner["epoch"]
                     and identity["token_cache_id"] == bank.directory.name, f"Stale checkpoint or token bank in {path}")
            threshold = winner["threshold"]
        _require(summary["metrics"]["fixed_threshold"] == threshold, f"Locked threshold differs in {path}")
        files = summary["files"]
        _require(set(files) == {"predictions.npz", "protein_threshold_stats.npz"}, f"Incomplete MF15 output: {directory}")
        _require(all(_digest(directory / file) == sha for file, sha in files.items()), f"MF15 artifact changed: {directory}")
        records.append({"model": name, "seed": run.seed, "summary_sha256": _digest(path), "winner": winner})
    return records


def _evaluate(cfg: Config, run: Run, split: str, budget: Budget, bank: GoTokenBank | None,
              winner: dict | None = None) -> None:
    from src.reranking.evaluate import evaluate_variant

    with _run_lock(cfg, run):
        if run.variant != "R0":
            if winner is None:
                state, winner = _training_state(cfg, run, bank, budget)
                _require(_finished(cfg, state, run.seed), f"Finish MF16 training before evaluation: {run.directory}")
            else:
                _require(_digest(run.directory / "best.pt") == winner["sha256"], "Frozen winner changed before evaluation")
        destination = run.directory / "evaluation" / split
        if destination.exists():
            _evaluation_records(cfg, run, split, budget, bank, winner)
            print(f"[MF18 SKIP] {run.variant}/{run.seed} {split} evaluation complete", flush=True)
        else:
            print(f"[MF18 EVALUATE] {run.variant}/{run.seed} {split}", flush=True)
            evaluate_variant(cfg, split, seed=run.seed, token_bank=bank)


def _comparison(cfg: Config, split: str, seed: int | None = None) -> int:
    from src.reranking.compare import compare_runs, save_comparison

    return save_comparison(cfg, compare_runs(cfg, split, window_variant=cfg.variant if cfg.variant in WINDOW_VARIANTS else None,
                                            seed=seed))


def _general_identity(cfg: Config, budget: Budget) -> dict:
    return {"format": _FROZEN_FORMAT, "run_id": cfg.output.run_id, "seeds": list(cfg.sweep.seeds),
            "k": budget.k, "budget_sha256": budget.sha256, "candidate_cache_id": _cache_id(cfg),
            "bootstrap": asdict(cfg.bootstrap), "decision": asdict(cfg.decision),
            "frozen_checkpoint_sha256": cfg.checkpoint.sha256, "general_bank_sha256": cfg.retrieval.general_bank_sha256,
            "general_raw_manifest_sha256": cfg.retrieval.general_raw_manifest_sha256}


def _freeze(cfg: Config, budget: Budget, bank: GoTokenBank) -> None:
    from src.reranking.candidates import _atomic_json

    root = _root(cfg)
    comparison_path = root / "comparison.validation.json"
    path = root / _FROZEN
    with _stage_lock(cfg, Path("freeze")):
        comparison = _read_json(comparison_path)
        _require(comparison["format"] == "mf-paired-comparison-v1" and comparison["split"] == "validation"
                 and comparison["run_id"] == cfg.output.run_id and comparison["status"] == "complete"
                 and comparison["seeds"] == list(cfg.sweep.seeds) and comparison["k"] == budget.k
                 and comparison["provenance"]["budget_sha256"] == budget.sha256
                 and all(comparison["bootstrap"][key] == value for key, value in asdict(cfg.bootstrap).items())
                 and comparison["decision"]["practical_fmax_difference"] == cfg.decision.practical_fmax_difference,
                 "Freeze requires a complete current MF17 validation comparison")
        records = []
        for selected, run in _jobs(cfg, _VARIANTS, None):
            with _run_lock(cfg, run):
                active_bank = None if run.variant == "R0" else bank
                winner = None
                if active_bank is not None:
                    state, winner = _training_state(selected, run, active_bank, budget)
                    _require(_finished(selected, state), f"Unfinished training: {run.directory}")
                records.extend(_evaluation_records(selected, run, "validation", budget, active_bank, winner))
        reported = {(row["model"], row["seed"]): row["result"]["summary_sha256"] for row in comparison["models"]}
        _require(len(reported) == len(comparison["models"]) and
                 reported == {(row["model"], row["seed"]): row["summary_sha256"] for row in records},
                 "Validation outputs changed after MF17 comparison")
        _require(_read_json(comparison_path) == comparison, "MF17 comparison changed during freeze")
        freeze = {**_general_identity(cfg, budget), "comparison_sha256": _digest(comparison_path),
                  "token_manifest_sha256": _digest(bank.directory / "manifest.json"), "evaluations": records}
        if path.exists():
            _require(_read_json(path) == freeze, f"Existing frozen experiment differs: {path}")
        else:
            _atomic_json(path, freeze)
        print(f"[MF18 FROZEN] {path}", flush=True)


def _general(cfg: Config, variants: tuple[Variant, ...], seed: int | None, budget: Budget, path: Path) -> int:
    from src.reranking.candidates import export_candidates

    frozen = _read_json(path)
    _require(all(frozen.get(key) == value for key, value in _general_identity(cfg, budget).items()),
             "Frozen experiment differs from the configured benchmark, seeds or budget")
    _require(frozen["comparison_sha256"] == _digest(_root(cfg) / "comparison.validation.json"),
             "Validation comparison changed after freezing")
    learned = next((variant for variant in variants if variant != "R0"), None)
    bank = _prepared_bank(_variant(cfg, learned), budget) if learned is not None else None
    if bank is not None:
        _require(frozen["token_manifest_sha256"] == _digest(bank.directory / "manifest.json"),
                 "Prepared token bank changed after freezing")
    # Verify every requested validation winner before the first General read or cache export.
    jobs = list(_jobs(cfg, variants, seed))
    expected = {(row["model"], row["seed"]): row for row in frozen["evaluations"]}
    _require(len(expected) == len(frozen["evaluations"]) == 2 + 2 * len(cfg.sweep.seeds), "Incomplete frozen experiment")
    winners = {}
    for selected, run in jobs:
        with _run_lock(cfg, run):
            active_bank = None if run.variant == "R0" else bank
            winner = None
            if active_bank is not None:
                state, winner = _training_state(selected, run, active_bank, budget)
                _require(_finished(selected, state), f"Unfinished training: {run.directory}")
            rows = _evaluation_records(selected, run, "validation", budget, active_bank, winner)
            _require(all(expected.get((row["model"], row["seed"])) == row for row in rows),
                     f"Validation artifacts or winner changed after freezing {run.variant}/{run.seed}")
            winners[run.variant, run.seed] = winner
    if bank is not None:
        export_candidates(_variant(cfg, "R0"), "general", k_lock=_root(cfg) / "budget_lock.json")
    for selected, run in jobs:
        _evaluate(selected, run, "general", budget, None if run.variant == "R0" else bank, winners[run.variant, run.seed])
    return _comparison(_variant(cfg, "R0"), "general") if variants == _VARIANTS and seed is None else 0


def _plan(cfg: Config, variants: tuple[Variant, ...], seed: int | None) -> dict:
    root = _root(cfg)
    cache = cfg.paths.candidate_cache_dir / _cache_id(cfg)
    learned = any(variant != "R0" for variant in variants)
    paths = {"frozen_checkpoint": cfg.checkpoint.path, "run_manifest": cfg.checkpoint.run_manifest,
             "validation_ids": cfg.split.validation_ids, "validation_bank": cfg.retrieval.train_bank,
             "residue_store": cfg.paths.residue_store, "validation_candidates": cache / "validation" / "complete.json",
             "budget": root / "budget_lock.json", "general_experiment_lock": root / _FROZEN,
             "general_raw_manifest": cfg.paths.general_raw_dir / "evaluation_manifest.json"}
    if learned:
        paths.update(train_ids=cfg.split.train_ids, train_candidates=cache / "train" / "complete.json",
                     token_bank_root=cfg.tokens.cache_dir, token_text=cfg.tokens.go_text, prepared_inputs=root / _PREPARED)
    budget_path = paths["budget"]
    lock_record = _read_json(budget_path) if budget_path.is_file() else {}
    return {"run_id": cfg.output.run_id, "variants": variants, "screening_seed": cfg.sweep.screening_seed,
            "device": cfg.runtime.device, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "candidate_cache_id": _cache_id(cfg), "k_options": cfg.sweep.ks,
            "recorded_budget": {"status": lock_record.get("status"), "k": lock_record.get("k")},
            "configured_hashes": {"checkpoint": cfg.checkpoint.sha256, "run_manifest": cfg.checkpoint.run_manifest_sha256,
                                  "validation_ids": cfg.split.validation_ids_sha256, "bank": cfg.retrieval.train_bank_sha256,
                                  "residue_store": cfg.retrieval.residue_store_sha256},
            "validation_sequence": ["prepare", *(["train"] if learned else []), "evaluate",
                                    *(["compare"] if variants == _VARIANTS and seed is None else [])],
            "jobs": [{"variant": run.variant, "seed": run.seed, "directory": run.directory, "resume": run.resume_checkpoint,
                      "best_present": (run.directory / "best.pt").is_file(),
                      "last_present": (run.directory / "last.pt").is_file(),
                      "pending_present": (run.directory / ".pending.pt").is_file(),
                      "training_log_present": (run.directory / "tracking" / "metrics.jsonl").is_file(),
                      "validation_present": (run.directory / "evaluation" / "validation").is_dir()}
                     for _, run in _jobs(cfg, variants, seed)],
            "sources": {name: {"path": path, "present": path.exists()} for name, path in paths.items()}}


def _check_ra_only_attention(cfg: Config, seed: int, bank: GoTokenBank) -> dict:
    from time import perf_counter

    from src.reranking.dataset import CandidateDataset, collate
    from src.reranking.evaluate import _probe_window_readouts, check_window_reference

    reference = check_window_reference(cfg, seed, bank)
    control = _variant(cfg, "RA-K3")
    started = perf_counter()
    validation = CandidateDataset(cfg, "validation", bank)
    rows = [validation[index] for index in range(min(cfg.optimizer.batch_size, len(validation)))]
    batch = collate(rows, chunk_size=cfg.runtime.candidate_chunk_size)
    validation_setup = perf_counter() - started
    dims = _read_json(cfg.checkpoint.run_manifest)["architecture"]
    probe = _probe_window_readouts(cfg, control, seed, bank, dims, batch,
                                   reference["reference_initial"]["parameter_sha256"])
    probe["validation_input_setup_seconds"] = validation_setup
    return {**reference, "ra_k3_control": {"status": "skipped"}, "attention_probe": probe}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Use the same YAML for independent single-variant jobs after prepare. "
        "Expose a different physical GPU to each process with CUDA_VISIBLE_DEVICES and keep the YAML's logical device. "
        "Validation stops at the validation split; freeze and general are explicit."))
    parser.add_argument("--config", type=Path, required=True, help="Shared MF YAML")
    parser.add_argument("--stage", choices=_STAGES, default="dry-run", help="Execution stage (default: dry-run)")
    parser.add_argument("--variant", choices=(*_VARIANTS, *WINDOW_VARIANTS, "all"),
                        help="Variant selection; all retains R0, RA and RB")
    parser.add_argument("--seed", type=int, help="Limit learned jobs to one configured seed; R0 uses the screening seed")
    parser.add_argument("--skip-ra-k3-control", action="store_true",
                        help="Use only the completed RA reference for RA-K3-attn window-check")
    parser.add_argument("--experiment-lock", type=Path, help="Frozen record from --stage freeze; required for general")
    args = parser.parse_args(argv)
    if args.skip_ra_k3_control and (args.stage != "window-check" or args.variant != WINDOW_ATTENTION):
        parser.error("--skip-ra-k3-control requires --stage window-check --variant RA-K3-attn")
    if (args.stage == "general") != (args.experiment_lock is not None):
        parser.error("--experiment-lock is required for general and only accepted in that stage")
    window_compare = args.stage == "compare" and args.variant in WINDOW_VARIANTS
    if args.stage in ("compare", "freeze") and not window_compare and (args.variant not in (None, "all") or args.seed is not None):
        parser.error("compare and freeze cover all configured variants and seeds")
    if args.seed is not None and args.stage == "prepare":
        parser.error("prepare shares inputs across all seeds")
    try:
        override = "R0" if args.stage == "compare" and not window_compare else args.variant if args.variant != "all" else None
        group = args.variant == "all" or (args.stage in ("compare", "freeze") and not window_compare)
        read_only_resume = args.stage in ("prepare", "evaluate", "compare", "freeze", "general", "window-check") or override == "R0"
        cfg = load_config(args.config, variant=override, skip_r0_tokens=not group or args.stage == "compare",
                          ignore_resume=read_only_resume)
        variants = _VARIANTS if group else (cfg.variant,)
        window = len(variants) == 1 and cfg.variant in WINDOW_VARIANTS
        if window and args.seed is None and args.stage != "prepare":
            args.seed = cfg.resume.seed if cfg.resume is not None else cfg.sweep.screening_seed
        _require(args.seed is None or args.seed in cfg.sweep.seeds, "Seed is outside the configured sweep")
        _require(not window or args.stage != "general", "Window experiments are validation-only")
        _require(variants != ("R0",) or args.seed in (None, cfg.sweep.screening_seed), "R0 uses the screening seed")
        if cfg.resume is not None and args.stage in ("train", "validation"):
            _require(variants == (cfg.resume.variant,) and args.seed in (None, cfg.resume.seed),
                     "Run a YAML resume as one matching variant and seed")
            args.seed = cfg.resume.seed
        if args.stage != "compare":
            for variant in variants:
                resolve_variant(_variant(cfg, variant), variant)
        if args.stage == "dry-run":
            plan = _plan(cfg, variants, args.seed)
            if window:
                plan["window_selection"] = window_policy(cfg)
                plan["window_candidate_k"] = cfg.sweep.window_candidate_k
            print(json.dumps(plan, indent=2, default=str))
            return 0
        if args.stage == "window-check":
            from src.reranking.candidates import _atomic_json
            from src.reranking.checkpoints import window_reference, window_reference_path
            from src.reranking.evaluate import check_attention_reference, check_window_reference

            _require(len(variants) == 1 and variants[0] in ("RA", *WINDOW_VARIANTS), "Choose RA or a window variant for window-check")
            seed = cfg.sweep.screening_seed if args.seed is None else args.seed
            budget = _budget(cfg)
            bank = _prepared_bank(cfg, budget)
            path = window_reference_path(cfg, seed)
            attention = cfg.variant == WINDOW_ATTENTION
            lock_name = f"window-check.{WINDOW_ATTENTION}.{seed}" if attention else f"window-check.{seed}"
            with _stage_lock(cfg, Path(lock_name)):
                present = path.is_file()
                if present:
                    report = window_reference(cfg, seed)
                    if attention:
                        skipped = report["ra_k3_control"].get("status") == "skipped"
                        _require(skipped == args.skip_ra_k3_control, f"WIN04 control scope differs from {path}")
                if not present or not attention:
                    check = check_attention_reference if attention else check_window_reference
                    if args.skip_ra_k3_control:
                        check = _check_ra_only_attention
                    report = check(cfg, seed, bank)
                if not present:
                    _atomic_json(path, report)
                if attention:
                    replay = report["ra_replay"] if args.skip_ra_k3_control else report["ra_k3_control"]["replay"]
                    scope = "RA only; RA-K3 control skipped" if args.skip_ra_k3_control else "RA and RA-K3"
                    print(f"[WIN04 PASS] {path} ({scope}) {json.dumps(replay, sort_keys=True)}", flush=True)
                    print(f"[WIN04 PROBE] {json.dumps(report['attention_probe'], sort_keys=True)}", flush=True)
                else:
                    print(f"[WIN01 PASS] {path} {json.dumps(report['ra_replay'], sort_keys=True)}", flush=True)
            return 0
        if args.stage == "compare":
            return _comparison(cfg, "validation", args.seed)
        if window and args.stage in ("train", "evaluate", "validation"):
            from src.reranking.checkpoints import window_reference

            window_reference(cfg, args.seed)
        if args.stage == "train":
            variants = tuple(variant for variant in variants if variant != "R0")
            _require(bool(variants), "R0 has no training stage")
        if args.stage in ("prepare", "validation"):
            budget, bank = _prepare(cfg, variants)
            if args.stage == "prepare":
                return 0
        else:
            budget = _budget(cfg)
            if args.stage == "general":
                return _general(cfg, variants, args.seed, budget, args.experiment_lock)
            learned = next((variant for variant in variants if variant != "R0"), None)
            bank = _prepared_bank(_variant(cfg, learned), budget) if learned is not None else None
            if args.stage == "freeze":
                _freeze(cfg, budget, bank)
                return 0
        for selected, run in _jobs(cfg, variants, args.seed):
            active_bank = None if run.variant == "R0" else bank
            if active_bank is not None and args.stage in ("train", "validation"):
                _train(selected, run, active_bank, budget)
            if args.stage in ("evaluate", "validation"):
                _evaluate(selected, run, "validation", budget, active_bank)
        if args.stage == "validation" and variants == _VARIANTS and args.seed is None:
            return _comparison(_variant(cfg, "R0"), "validation")
        return 0
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"[MF18 ERROR] {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
