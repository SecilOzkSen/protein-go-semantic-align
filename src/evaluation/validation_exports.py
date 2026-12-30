"""Validation workflow for the saved retrieval CLI. GPU dependencies are lazy."""
from __future__ import annotations

import csv
import hashlib
import importlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from src.evaluation.mzsgo_saved_retrieval import (
    _json, _order_hash, _sha_string, evaluate_known_go_validation, evaluate_saved_validation,
    load_validation_scope, require, sha256_file,
)
from src.mzsgo_fa_benchmark import fa_scoring
from src.reports.validation_comparison import compare, frequency_rows, write_tables

REPO = Path(__file__).resolve().parents[2]
SCORES = "scores_raw.npy"
DATA = "evaluation_data.npz"


def read_plan(path):
    path = Path(path)
    cfg = _json(path)
    require(set(cfg) == {"protocol", "inputs", "runs", "bootstrap", "packages", "replay",
                         "historical_config", "saved_exports"} and cfg["protocol"] == "KG03-v1",
            "Unsupported validation plan")
    for name in ("comparison_scope.csv", "evaluation_contract.md", "frequency_groups.csv"):
        require(sha256_file(REPO / name) == cfg["inputs"][name], f"Protocol input changed: {name}")
    with (REPO / "comparison_scope.csv").open(encoding="utf-8-sig") as stream:
        rows = [r for r in csv.DictReader(stream) if r["kg01_evidence"] == "metadata_verified"]
    runs = {r["kg01_run_id"]: r for r in rows}
    require(len(runs) == len(rows) and runs.keys() == cfg["runs"].keys()
            and cfg["saved_exports"].keys() <= runs.keys() and cfg["historical_config"].keys() <= runs.keys(),
            "Run selection differs from the audited roster")
    for rid, row in runs.items():
        require(row["protocol"] == cfg["protocol"] and row["kg07_new_runs"] == "0",
                f"Unexpected protocol or budget: {rid}")
        package = REPO.joinpath(*cfg["packages"][row["model"]].split("."))
        for name in (*fa_scoring.CRITICAL_SOURCE_FILES, "data.py", "trainer.py"):
            require((package / name).is_file(), f"Missing scorer component: {package / name}")
    with (REPO / "frequency_groups.csv").open(encoding="utf-8") as stream:
        bins = {r["group"]: [int(r["min_train_proteins"]), int(r["max_train_proteins"] or 0) or None]
                for r in csv.DictReader(stream)}
    boot = cfg["bootstrap"]
    require(boot["branch_index"] == {"MF": 0, "BP": 1, "CC": 2}
            and type(boot["seed"]) is int and boot["seed"] >= 0
            and type(boot["replicates"]) is int and boot["replicates"] > 0, "Invalid bootstrap plan")
    replay = cfg["replay"]
    require(replay["ks"] == [200] and 0 <= replay["raw_atol"] <= 1e-5
            and type(replay["batches"]) is int and replay["batches"] > 0, "Invalid replay plan")
    return cfg, runs, bins


def _scope(root, path, row, reference):
    scope = load_validation_scope(path, root=root, manifest_sha256=row["run_manifest_sha256"],
                                  checkpoint_sha256=row["checkpoint_sha256"], reference_scope=reference)
    meta = scope["metadata"]
    require(all(str(meta[k]) == row[k] for k in ("branch", "seed", "ablation_id")), "Roster identity mismatch")
    run = _json(path)
    arch, config = run["architecture"], run["config"]
    require(arch["protein_mode"] == ("global_mean" if row["model"] == "A" else "local")
            and arch["segment_aggregation"] == "learned" and arch["gate_conditioning"] == "go_text"
            and arch["score_segments"] == ["name", "definition"] and arch["parent_strength"] == 0
            and config.get("frequency_aware_infonce", False) is (row["model"] == "C")
            and config["pbr_lambda"] == 0, "Wrong scorer or training objective")
    active = scope["active_go_ids"]
    digest = fa_scoring._json_hash({"go_ids": active, "counts": [scope["train_counts"].get(g, 0) for g in active]})
    if row["model"] == "C":
        require(run["data"]["frequency_infonce"]["train_counts_sha256"] == digest,
                "Train counts differ from FA training")
    meta.update(train_counts_sha256=digest, run_id=row["kg01_run_id"], training_identity=row["training_identity"])
    return scope


def _source_hashes():
    return {file: sha256_file(REPO / file) for file in (
        "src/evaluation/validation_exports.py", "src/reranking/retriever.py", "src/reranking/candidates.py",
        "src/training/collate.py", "src/datasets/residue_store.py", "src/mzsgo_fa_benchmark/fa_scoring.py")}


def _expected(scope, cfg, row):
    meta = scope["metadata"]
    size = meta["eval_batch_size"]
    ids = scope["protein_ids"]
    batches = [ids[i:i + size] for i in range(0, len(ids), size)]
    keys = ("branch", "ablation_id", "active_go_ids_sha256", "known_go_ids_sha256", "window_layout",
            "scorer_window", "eval_batch_size", "validation_order_sha256", "training_source_sha256")
    return {**scope["identity"], **{k: meta[k] for k in keys}, "score_kind": "raw", "true_path_applied": False,
            "canonical_text_sha256": meta["input_sha256"]["canonical_text"], "training_seed": meta["seed"],
            "adapter_sha256": _source_hashes(), "package": cfg["packages"][row["model"]],
            "batch_policy": "ordered_original_evaluation_batches", "batch_plan_sha256": _order_hash(batches),
            "scope": meta["scope"], "replay_policy": cfg["replay"]}


def _check_replay(identity, expected):
    for key, value in expected.items():
        require(identity.get(key) == value, f"Validation provenance mismatch: {key}")
    proof = identity["parity"]
    require(proof["passed"] is True and proof["go_order_equal"] is True and proof["known_top_200_equal"] is True
            and proof["checkpoint_sha256"] == expected["checkpoint_sha256"]
            and proof["go_order_sha256"] == expected["active_go_ids_sha256"]
            and proof["reference_trainer_sha256"] == expected["training_source_sha256"]["trainer.py"]
            and 0 <= proof["max_absolute_raw_difference"] <= expected["replay_policy"]["raw_atol"]
            and proof["n_pairs"] > 0, "Invalid native validation replay")
    _sha_string(identity["store_inventory_sha256"], "residue store inventory")


def _read_cache(directory, expected):
    identity = _json(directory / "manifest.json")
    _check_replay(identity, expected)
    require(identity["complete"] is True and set(identity["files"]) == {SCORES, DATA},
            "Incomplete validation cache")
    _sha_string(identity["protein_embeddings_sha256"], "validation embeddings")
    _sha_string(identity["bank_rows_sha256"], "bank rows")
    _sha_string(identity["batch_plan_sha256"], "batch plan")
    return identity


def _frozen_inputs(root, run_dir, scope, cfg, row, device):
    """Use the native loaders and the same trainer reference for every validation run."""
    import torch
    from src.datasets.residue_store import ESMResidueStore
    from src.reranking.candidates import _batch_plan, _store_inventory
    from src.reranking.protocol import _bank_rows
    from src.reranking.retriever import _select_bank
    from src.script.mzsgo.zero_shot.zero_shot_eval_model import resolve_loader
    from src.training.collate import ContrastiveEmbCollator

    rid = row["kg01_run_id"]
    package = cfg["packages"][row["model"]]
    checkpoint = run_dir / "best_primary.pt"
    require(sha256_file(checkpoint) == row["checkpoint_sha256"], f"Checkpoint hash mismatch: {rid}")
    selection = _json(run_dir / "selection.json")
    run = _json(run_dir / "run_manifest.json")
    require(sha256_file(run_dir / "run_manifest.json") == row["run_manifest_sha256"], "Changed run manifest")
    saved = run["config"]
    if row["model"] == "C":
        historical = cfg["historical_config"].get(rid)
        bundle = fa_scoring.inspect_checkpoint(checkpoint, REPO, row["branch"],
                                               config_source=root / historical if historical else None)
        require(package == fa_scoring.PACKAGE, "Unexpected FA package")
        module = bundle["inference_module"]
    else:
        name, _ = resolve_loader(run, REPO, explicit_module=package + ".inference")
        module = importlib.import_module(name)
        require(Path(module.__file__).resolve() == REPO.joinpath(*name.split(".")).with_suffix(".py"),
                "Loaded a different scorer package")
        bundle = dict(manifest=run, cfg=saved, architecture=run["architecture"],
                      checkpoint_sha256=row["checkpoint_sha256"])
    package_dir = REPO.joinpath(*package.split("."))
    require(sha256_file(package_dir / "data.py") == run["source_sha256"]["data.py"], "Data source mismatch")
    model, meta = module.load_aligner(checkpoint, device=device, expected_branch=row["branch"],
                                      expected_ablation=row["ablation_id"])
    require(meta["epoch_complete"] is True and meta["config"] == saved and meta["data_identity"] == run["data"]
            and meta["architecture"] == run["architecture"] and sha256_file(checkpoint) == row["checkpoint_sha256"]
            and meta["epoch"] == selection["best_primary_epoch"] == int(row["epoch_zero_based"])
            and meta["global_step"] == selection["best_primary_step"] == int(row["step"]),
            f"Checkpoint metadata or selection mismatch: {rid}")
    paths = {k: fa_scoring._input_path(bundle, root, fa_scoring.INPUT_CONFIG_KEYS[k])
             for k in ("frozen_bank", "canonical_text", "annotations")}
    for key, path in paths.items():
        require(sha256_file(path) == scope["metadata"]["input_sha256"][key], f"Changed input: {key}")
    payload = torch.load(paths["frozen_bank"], map_location="cpu", weights_only=False)
    require(payload["metadata"]["canonical_jsonl_sha256"] == scope["metadata"]["input_sha256"]["canonical_text"]
            and payload["metadata"]["model"] == saved["encoder_name"]
            and payload["metadata"]["segment_max_len"] == saved["go_segment_max_len"],
            "GO bank provenance mismatch")
    active = tuple(scope["active_go_ids"])
    data = importlib.import_module(package + ".data")
    rows = _bank_rows(active, tuple(data.go_int(g) for g in payload["go_ids"]))
    # Keep even validation proteins whose only labels fall outside K in their native padded batch.
    annotations = _json(paths["annotations"])
    references = {pid: {data.go_int(g) for g in annotations[pid]} for pid in scope["protein_ids"]}
    protocol = SimpleNamespace(split="validation", protein_ids=tuple(scope["protein_ids"]), references=references,
                               go_ids=active, bank_rows=rows, manifest={"go_order_sha256": _order_hash(active)})
    bank = _select_bank(payload, protocol, device)
    embed = fa_scoring._input_path(bundle, root, "embed_dir_res")
    store = ESMResidueStore(str(embed), max_len=saved["max_len"], overlap=saved["overlap"], prefer_fp16=saved["fp16"])
    settings = SimpleNamespace(paths=SimpleNamespace(repo_root=REPO, residue_store=embed),
                               checks=SimpleNamespace(replay_pairs=cfg["replay"]["batches"],
                                                      raw_atol=cfg["replay"]["raw_atol"]),
                               sweep=SimpleNamespace(ks=cfg["replay"]["ks"]))
    plan, batching = _batch_plan(protocol, saved)
    resources = dict(active_go_ids=active, input_paths=paths, base_bank_path=paths["frozen_bank"], embed_dir=embed)
    bf16 = saved["fp16"] and device.type == "cuda"
    require(not saved["fp16"] or bf16, "Original validation requires CUDA bfloat16")
    runtime = dict(torch=str(torch.__version__), device_type=device.type, autocast="bfloat16" if bf16 else "disabled")
    inventory = _order_hash(_store_inventory(settings)[1])
    return SimpleNamespace(model=model, bank=bank, protocol=protocol, bundle=bundle, resources=resources,
                           store=store, collate=ContrastiveEmbCollator(), settings=settings, plan=plan, bf16=bf16,
                           signature=dict(runtime=runtime, batch_plan_sha256=batching["batch_plan_sha256"],
                                          store_inventory_sha256=inventory, bank_rows_sha256=_order_hash(rows)))


def _prepare(stage, root, run_dir, cache, proof_path, scope, cfg, row, device_name, expected):
    started = perf_counter()
    import torch
    from src.reranking.candidates import _store_inventory
    from src.reranking.retriever import _score_batch, _validation_preflight

    require(device_name, "A device is required for uncached frozen validation")
    device = torch.device(device_name)
    with fa_scoring.isolated_b3_imports():
        inputs = _frozen_inputs(root, run_dir, scope, cfg, row, device)
        require(inputs.signature["batch_plan_sha256"] == expected["batch_plan_sha256"],
                "Native batch plan differs from recorded validation order")
        expected = {**expected, **inputs.signature}
        if stage == "smoke":
            timings = []

            def observe(offset, ids, actual, native, ready, loaded, replayed, scored):
                require(list(ids) == scope["protein_ids"][offset:offset + len(ids)], "Replay ID mismatch")
                sl = slice(offset, offset + len(ids))
                sample = dict(scope, protein_ids=list(ids), labels=scope["labels"][sl], eligible=scope["eligible"][sl])
                identity = dict(expected, source_protein_order_sha256=_order_hash(ids),
                                go_order_sha256=expected["active_go_ids_sha256"])
                t = perf_counter()
                result = evaluate_known_go_validation(sample, actual, protein_ids=ids, go_ids=scope["active_go_ids"],
                                                      identity=identity)
                metric_seconds = perf_counter() - t
                if sample["eligible"].any():
                    known = np.flatnonzero(scope["candidate_mask"])
                    columns = np.argsort(-native[np.ix_(sample["eligible"], known)], kind="stable")[:, :200]
                    target = np.asarray(scope["active_go_ids"])[known[columns]]
                    require(np.array_equal(result["top_200_go_ids"], target), "Known-GO Top-200 parity failed")
                timings.append(dict(offset=offset, n=len(ids), eligible=len(result["protein_ids"]),
                                    io_collate_s=loaded-ready, reference_s=replayed-loaded, adapter_s=scored-replayed,
                                    cpu_metrics_s=metric_seconds))
                if not offset:
                    timings[0]["setup_s"] = ready-started

            proof = _validation_preflight(inputs.settings, inputs.protocol, inputs.bundle, inputs.resources,
                                          inputs.model, inputs.bank, device, inputs.bf16, package=expected["package"],
                                          observe_batch=observe)
            require(sum(batch["eligible"] for batch in timings) > 0, "No eligible validation rows for replay")
            proof.update(timings=timings, device=str(device), known_top_200_equal=True)
            print(f"[SMOKE] {row['kg01_run_id']} {timings}", flush=True)
            proof_path.parent.mkdir(exist_ok=True, parents=True)
            with proof_path.open("x") as stream:
                json.dump(dict(**expected, parity=proof), stream, indent=2, allow_nan=False)
            return
        identity = _json(proof_path)
        _check_replay(identity, expected)
        cache.mkdir(exist_ok=False, parents=True)
        scores = np.lib.format.open_memmap(cache / SCORES, mode="w+", dtype=np.float32, shape=scope["labels"].shape)
        embeddings = hashlib.sha256()
        offset = 0
        for pids in inputs.plan:
            items = []
            for pid in pids:
                tensor = inputs.store.get(pid)
                embeddings.update(str((pid, tuple(tensor.shape), tensor.dtype)).encode())
                embeddings.update(tensor.contiguous().view(torch.uint8).numpy())
                items.append(dict(protein_id=pid, prot_emb=tensor, pos_go_ids=sorted(inputs.protocol.references[pid])))
            batch = inputs.collate(items)
            require(tuple(batch["protein_ids"]) == pids, "Validation collator changed protein order")
            scores[offset:offset + len(pids)] = _score_batch(
                inputs.model, inputs.bank, batch, device, inputs.bf16).detach().float().cpu().numpy()
            offset += len(pids)
        require(offset == len(scores) and _order_hash(_store_inventory(inputs.settings)[1])
                == expected["store_inventory_sha256"], "Incomplete validation or changed residue store")
        scores.flush()
        del scores
        with (cache / DATA).open("xb") as stream:
            np.savez(stream, protein_ids=scope["protein_ids"], go_ids=scope["active_go_ids"],
                     labels=scope["labels"], candidate_mask=scope["candidate_mask"])
        identity.update(complete=True, source_protein_order_sha256=expected["validation_order_sha256"],
                        go_order_sha256=expected["active_go_ids_sha256"], protein_embeddings_sha256=embeddings.hexdigest(),
                        files={name: sha256_file(cache / name) for name in (SCORES, DATA)})
        with (cache / "manifest.json").open("x") as stream:
            json.dump(identity, stream, indent=2, allow_nan=False)
        print(f"[EXPORTED] {cache}", flush=True)


def execute_validation(args):
    cfg, runs, bins = read_plan(args.config)
    stage = args.stage
    require(not args.device or stage in ("smoke", "score"), "Device only applies to smoke/score")
    require(not args.run_id or (args.run_id in runs and stage in ("smoke", "score")), "Invalid frozen run ID")
    if stage:
        require(args.root and args.out_dir, "Specify --root and --out-dir")
        if stage in ("smoke", "score"):
            require(args.run_id, "Explicit --run-id required for smoke or score")
    print(f"[PLAN] {cfg['protocol']} {stage or 'config'} runs={list(runs)} "
          f"groups={bins} bootstrap={cfg['bootstrap']} config_sha256={sha256_file(args.config)}", flush=True)
    if args.check_only and stage != "frequencies":
        print("[CHECK] Static plan and roster verified. No remote input, runtime or parity check.")
        return
    require(stage and args.root and args.out_dir, "Specify --stage, --root and --out-dir")
    root, output = Path(args.root).resolve(), Path(args.out_dir).resolve()
    require(root.is_dir(), "Dataset root not found")
    producing = stage in ("frequencies", "analyze")
    if producing and not args.check_only:
        require(not (output / stage).exists(), f"Refusing to overwrite {output / stage}")
    tables = {"frequency_groups.csv": []}
    if stage == "analyze":
        tables.update({"validation_comparison.csv": [], "frequency_results.csv": [],
                       "validation_paired_differences.csv": []})
    metadata = dict(protocol=cfg["protocol"], inputs=cfg["inputs"], config_sha256=sha256_file(args.config),
                    frequency_groups=bins, unit="distinct train proteins per GO", runs={})
    if stage == "analyze":
        metadata.update(bootstrap=cfg["bootstrap"], uncertainty="protein sampling conditional on one training seed",
                        interval="paired deltas, percentile 95%, linear, PCG64, methods 0=protein 1=multiplier",
                        macro="fixed original positive terms, Exp(1), invalid replicate suppresses CI",
                        scale="fractions", scope="validation_train_known_go",
                        metrics_sha256={p: sha256_file(REPO / p) for p in (
                            "src/metrics/validated_metrics.py", "src/reranking/metrics.py",
                            "src/mzsgo_fa_benchmark/evaluate_mzsgo_generic.py")})
    cohorts = sorted({(r["branch"], r["seed"]) for r in runs.values()},
                     key=lambda item: (cfg["bootstrap"]["branch_index"][item[0]], item[1]))
    for branch, seed in cohorts:
        reference, paired_input, results = None, None, {}
        for rid, row in runs.items():
            if (row["branch"], row["seed"]) != (branch, seed) or (args.run_id and rid != args.run_id):
                continue
            run_dir = root / cfg["runs"][rid]
            scope = _scope(root, run_dir / "run_manifest.json", row, reference)
            if reference is None:
                reference = scope
                rows = frequency_rows(scope, bins)
                tables["frequency_groups.csv"].extend(rows)
                if stage == "frequencies":
                    for group in bins:
                        counts = [r["eval_positive_pairs"] for r in rows if r["group"] == group]
                        print(f"[TRAIN] {branch} seed={seed} group={group} GO={len(counts)} "
                              f"positive_GO={sum(n > 0 for n in counts)} eval_pairs={sum(counts)}")
            metadata["runs"][rid] = scope["metadata"]
            if stage == "frequencies":
                print(f"[SCOPE] {rid} known={scope['metadata']['known_go_ids_sha256']} "
                      f"counts={scope['metadata']['train_counts_sha256']} eligible={scope['eligible'].sum()}")
                continue
            expected = _expected(scope, cfg, row)
            override = cfg["saved_exports"].get(rid)
            cache = root / override if override else output / "scores" / rid
            proof = output / "smoke" / f"{rid}.json"
            if cache.exists() or override or stage == "analyze":
                identity = _read_cache(cache, expected)
                if not producing:
                    evaluate_saved_validation(scope, scores_npy=cache / SCORES, data_npz=cache / DATA,
                                              identity=identity, check_only=True)
                    print(f"[REUSE] {rid} {cache} (hashes, replay, IDs, labels and masks)")
                    return
                key = [identity[k] for k in ("runtime", "batch_plan_sha256", "protein_embeddings_sha256",
                                              "bank_rows_sha256")]
                require(paired_input is None or paired_input == key, "Unmatched runtime, batches, embeddings or bank")
                paired_input = key
                result = evaluate_saved_validation(scope, scores_npy=cache / SCORES, data_npz=cache / DATA,
                                                   identity=identity)
                per_protein = result["per_protein"]
                no_hits = 0 if per_protein is None else int(np.count_nonzero(per_protein["recall_at_200"] == 0))
                metadata["runs"][rid] = dict(**result["metadata"], export=str(cache),
                                             export_manifest_sha256=sha256_file(cache / "manifest.json"),
                                             zero_hits_at_200=no_hits,
                                             aligned_rows=result["source_rows"].tolist(),
                                             known_columns=result["source_columns"].tolist())
                results[row["model"]] = result
            elif stage == "smoke" and proof.exists():
                _check_replay(_json(proof), expected)
                print(f"[REUSE] {rid} {proof}")
                return
            else:
                if stage == "score":
                    _check_replay(_json(proof), expected)
                _prepare(stage, root, run_dir, cache, proof, scope, cfg, row, args.device, expected)
                return
        if results:
            scores, groups, contrasts = compare(results, bins, cfg["bootstrap"])
            tables["validation_comparison.csv"].extend(scores)
            tables["frequency_results.csv"].extend(groups)
            tables["validation_paired_differences.csv"].extend(contrasts)
    if args.check_only:
        print("[CHECK] Training frequencies and validation scopes verified. No scores read or outputs written.")
    elif producing:
        write_tables(output / stage, tables, metadata)
