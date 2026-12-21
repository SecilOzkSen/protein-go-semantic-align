"""Regression tests for the MF reranking protocol shared by R0, RA and RB."""

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.ablations.b3_frequency_infonce.aligner import ProteinGoAligner
from src.reranking import baseline, candidates, metrics, protocol, retriever
from src.reranking.config import Decision, load_config
from src.reranking.windows import random_starts, replay_ranked_windows, select_windows
from src.training.collate import ContrastiveEmbCollator


class MetricsTests(unittest.TestCase):
    def test_r0_raw_benchmark_matches_pre_win04_recording(self):
        # Recorded from 2f084d3 with the native RAW score mapping.
        result = metrics.evaluate_scores(np.array([[.55, -.2, .7], [.15, .5, -.3]], dtype=np.float32),
                                         np.array([[0, 1, 1], [1, 0, 0]], dtype=np.uint8),
                                         score_kind="raw", ks=(2,), fixed_threshold=.5)
        self.assertAlmostEqual(result["benchmark_protein_fmax"], .7368421052631579, places=12)
        self.assertAlmostEqual(result["benchmark_best_threshold"], .35, places=12)
        self.assertAlmostEqual(result["benchmark_protein_pr_trapezoidal_aupr"], .34375, places=12)
    def test_top_k_keeps_full_recall_denominator_and_masks_threshold_zero(self):
        labels = np.array([[1, 0, 1, 1, 0]], dtype=bool)
        mask = np.array([[1, 1, 1, 0, 0]], dtype=bool)
        scores = np.array([[.95, .25, .70, .99, .98]])
        result = metrics.evaluate_scores(scores, labels, mask, score_kind="probability", fixed_threshold=.65, ks=(3,))
        self.assertAlmostEqual(result["retrieval"][3]["recall_at_k"], 2 / 3)
        self.assertEqual(result["benchmark_precision_at_fixed"], 1)
        self.assertAlmostEqual(result["benchmark_recall_at_fixed"], 2 / 3)
        self.assertAlmostEqual(result["benchmark_f1_at_fixed"], .8)
        counts = result["bootstrap_counts"]
        self.assertEqual(counts["thresholds"][0], 0)
        np.testing.assert_array_equal(counts["predictions"][:, 0], [3])
        np.testing.assert_array_equal(counts["true_positives"][:, 0], [2])
        np.testing.assert_array_equal(counts["true_positives_total"], [3])

        # Put a false positive between the two retrieved positives for the rank-AP check.
        scores[0, 1] = .80
        ranked = metrics.evaluate_scores(scores, labels, mask, score_kind="probability", fixed_threshold=.65, ks=(3,))
        self.assertAlmostEqual(ranked["retrieval"][3]["protein_mean_truncated_ap_at_k"], (1 + 2 / 3) / 3)

    def test_zero_hit_protein_remains_eligible_and_oracle_uses_benchmark_f(self):
        labels = np.array([[1, 0], [0, 1]], dtype=bool)
        mask = np.array([[1, 0], [1, 0]], dtype=bool)
        scores = np.array([[.9, .1], [.2, .9]])
        result = metrics.evaluate_scores(scores, labels, mask, score_kind="probability", fixed_threshold=.5, ks=(1,))
        self.assertEqual(result["benchmark_eligible_proteins"], 2)
        np.testing.assert_array_equal(result["bootstrap_counts"]["eligible"], [True, True])
        self.assertEqual(result["benchmark_precision_at_fixed"], 1)
        self.assertEqual(result["benchmark_recall_at_fixed"], .5)
        self.assertAlmostEqual(result["benchmark_f1_at_fixed"], 2 / 3)
        self.assertEqual(result["retrieval"][1]["recall_at_k"], .5)
        self.assertEqual(result["retrieval"][1]["protein_mean_truncated_ap_at_k"], .5)
        # A protein-wise F1 average would be (1 + 0) / 2. MF07's oracle is 2/3.
        self.assertAlmostEqual(result["retrieval"][1]["benchmark_oracle_f_at_k"], 2 / 3)

    def test_threshold_includes_exact_score_ties_and_keeps_first_best_threshold(self):
        scores = np.array([[.75, .75, .49]])
        labels = np.array([[1, 1, 0]], dtype=bool)
        result = metrics.evaluate_scores(scores, labels, score_kind="probability", fixed_threshold=.75)
        self.assertEqual(result["benchmark_best_threshold"], .5)
        self.assertEqual(result["benchmark_protein_fmax"], 1)
        self.assertEqual(result["benchmark_f1_at_fixed"], 1)
        np.testing.assert_array_equal(result["bootstrap_counts"]["predictions"][0, [49, 50, 75, 76]], [3, 2, 2, 0])


class BudgetTests(unittest.TestCase):
    def test_smallest_passing_k_inclusive_limits_and_stop(self):
        raw = np.linspace(.9, -.9, 10, dtype=np.float32)[None, :]
        columns = candidates._top_columns(raw, 4)
        cases = (
            ("both equal the limits", (1, 8, 9), 1 / 3, 1 / 26, 2, [True, True]),
            ("only larger K passes", (1, 3, 9), 2 / 3, .005, 4, [False, True]),
            ("recall just below the limit", (1, 8, 9), 1 / 3 + 1e-6, 1 / 26, None, [False, False]),
            ("oracle gap just below the limit", (1, 8, 9), 1 / 3, 1 / 26 + 1e-6, None, [False, False]),
        )
        for name, positive_columns, recall, gap, picked, pass_flags in cases:
            with self.subTest(name=name):
                labels = np.zeros(raw.shape, dtype=bool)
                labels[0, list(positive_columns)] = True
                cfg = SimpleNamespace(sweep=SimpleNamespace(ks=(2, 4)), decision=Decision(recall, gap, .005))
                result = baseline._validation_results(cfg, raw, labels, columns)
                self.assertEqual(result["k"], picked)
                self.assertEqual(result["status"], "stopped" if picked is None else "selected")
                self.assertEqual([row["passed"] for row in result["r0_at_k"]], pass_flags)


class IdentityTests(unittest.TestCase):
    def test_protein_id_disjointness_rejects_all_three_pairwise_overlaps(self):
        self.assertEqual(protocol._disjoint(("T",), ("V",), ("G",)), {
            "train_and_validation": 0, "train_and_general": 0, "validation_and_general": 0,
        })
        for splits, overlap in ((("T", "T", "G"), "train/validation"),
                                (("T", "V", "T"), "train/general"),
                                (("T", "V", "V"), "validation/general")):
            with self.subTest(overlap=overlap), self.assertRaisesRegex(ValueError, f"Protein overlap {overlap}"):
                protocol._disjoint(*((pid,) for pid in splits))
        with self.assertRaisesRegex(ValueError, "duplicate protein IDs"):
            protocol._disjoint(("T", "T"), ("V",), None)

    def test_development_removes_reserved_candidates_and_filters_validation_references(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = Path(__file__).resolve().parents[2]

            def write(name, data):
                path = root / name
                path.write_text(data, encoding="utf-8")
                return path

            inputs = {
                "train_ids": write("train.txt", "T\n"),
                "val_ids": write("validation.txt", "V\n"),
                "canonical_text": write("canonical.jsonl", ""),
                "candidate_ids": write("candidates.json", "[30,10,20]"),
                "temporal_ids": write("temporal.json", "[30]"),
                "annotations": write("labels.json", '{"T":[10], "V":[20,10,10]}'),
                "frozen_bank": root / "bank.pt",
            }
            torch.save({"format": "mzsgo_frozen_segment_parent_v1", "go_ids": [20, 30, 10]}, inputs["frozen_bank"])
            hashes = {name: protocol._digest(path) for name, path in inputs.items()}
            order_sha = hashlib.sha256(b"[10,20]").hexdigest()
            source = repo / "src/ablations/b3_frequency_infonce"
            run = {
                "config": {
                    "ablation_id": "B3-FA", "branch": "MF", "root": str(root),
                    "go_text_path": str(inputs["canonical_text"]), "branch_go_ids_path": str(inputs["candidate_ids"]),
                    "temporal_go_ids_path": str(inputs["temporal_ids"]),
                },
                "data": {
                    "branch": "MF", "input_sha256": hashes, "n_train_proteins": 1, "n_val_proteins": 1,
                    "n_active_go": 2, "active_go_ids_sha256": order_sha,
                    "validation_label_policy": "legacy_exclude_train_unobserved_positives",
                    "n_val_source_positive_pairs": 2, "n_val_evaluated_positive_pairs": 1, "n_train_positive_pairs": 1,
                },
                "source_sha256": {name: protocol._digest(source / name) for name in
                                  ("aligner.py", "config.py", "inference.py", "checkpoints.py", "data.py")},
            }
            manifest = write("run_manifest.json", json.dumps(run))
            cfg = SimpleNamespace(
                paths=SimpleNamespace(data_root=root, repo_root=repo, general_raw_dir=root / "absent"),
                tokens=None,
                checkpoint=SimpleNamespace(run_manifest=manifest, config_source=None,
                                           run_manifest_sha256=protocol._digest(manifest), sha256="fixture"),
                split=SimpleNamespace(train_ids=inputs["train_ids"], train_ids_sha256=hashes["train_ids"],
                                      validation_ids=inputs["val_ids"], validation_ids_sha256=hashes["val_ids"],
                                      train_validation_labels=inputs["annotations"]),
                retrieval=SimpleNamespace(active_go_count=2, active_go_ids_sha256=order_sha,
                                          train_bank=inputs["frozen_bank"], train_bank_sha256=hashes["frozen_bank"]),
            )
            result = protocol.build_protocol(cfg, "validation", audit_general=False)
            self.assertEqual(result.go_ids, (10, 20))
            self.assertEqual(result.bank_rows, (2, 0))
            self.assertEqual(result.source_references, {"V": frozenset({10, 20})})
            self.assertEqual(result.references, {"V": frozenset({10})})
            self.assertEqual(result.manifest["validation"]["filtered_positive_pairs"], 1)
            self.assertEqual(result.manifest["n_duplicate_annotation_go_entries_deduplicated"], 1)
            self.assertFalse(result.manifest["general_labels_opened"])
            cfg.retrieval.active_go_ids_sha256 = hashlib.sha256(b"[20,10]").hexdigest()
            with self.assertRaisesRegex(ValueError, "Active GO count or order"):
                protocol.build_protocol(cfg, "validation", audit_general=False)


class CandidateTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.model = ProteinGoAligner(4, 4, 4, window_length=4, window_stride=3, parent_strength=0, go_chunk_size=2)
        self.model.proj_local = torch.nn.Identity()
        self.model.proj_g = torch.nn.Identity()
        self.model.eval().requires_grad_(False)
        first, second = torch.eye(4)[:2]
        self.embeddings = {"short": torch.stack([first] * 3 + [second] * 2), "long": second.repeat(8, 1)}
        self.names = {10: second, 20: second, 30: -second}
        self.ids = (10, 20, 30)
        refs = {"short": frozenset({10}), "long": frozenset({20})}
        identity = {name: {"sha256": "fixture"} for name in ("train_validation_annotations", "frozen_bank")}
        self.protocol = protocol.Protocol("validation", tuple(self.embeddings), self.ids, (0, 1, 2), refs, refs,
                                          {"sources": identity, "protein_order_sha256": "p", "go_order_sha256": "g",
                                           "bank_rows_sha256": "r"})

    def frozen(self, bank_order, view):
        rows = protocol._bank_rows(view.go_ids, bank_order)
        view = replace(view, bank_rows=rows)
        names = torch.stack([self.names[go] for go in bank_order])
        payload = {"go_ids": [f"GO:{go:07d}" for go in bank_order], "segment_names": ["name", "definition", "is_a"],
                   "segment_embs": torch.stack((names, -names, names), dim=1),
                   "segment_present": torch.tensor([[True, False, True]] * len(bank_order))}
        device = torch.device("cpu")
        bank = retriever._select_bank(payload, view, device)
        return retriever.FrozenRetriever(self.model, {}, view, bank, device, False, {"passed": True, "raw_atol": 1e-6})

    def test_bank_row_permutation_preserves_scores_and_missing_id_fails(self):
        batch = ContrastiveEmbCollator()([{"protein_id": pid, "prot_emb": emb, "pos_go_ids": [10]}
                                         for pid, emb in self.embeddings.items()])
        canonical = self.frozen(self.ids, self.protocol)
        reordered = self.frozen((30, 10, 20), self.protocol)
        raw = retriever.score_batch(canonical, batch)
        torch.testing.assert_close(raw, retriever.score_batch(reordered, batch), atol=0, rtol=0)
        # All long-protein windows point along the second axis. Definitions point the other way and are absent.
        torch.testing.assert_close(raw[1], torch.tensor([1., 1., -1.]), atol=1e-6, rtol=0)
        with self.assertRaisesRegex(ValueError, "missing from bank:.*20"):
            self.frozen((30, 10), self.protocol)
        with self.assertRaisesRegex(ValueError, "Duplicate GO ID in bank"):
            self.frozen((30, 10, 10), self.protocol)

    def test_ranked_windows_keep_old_top1_ties_tail_and_available_prefix(self):
        embeddings = {"one": self.embeddings["long"][:2], "two": self.embeddings["long"][:4], **self.embeddings}
        selected = np.full((len(embeddings), 1), 10)
        frozen = self.frozen(self.ids, self.protocol)
        # Keep the same local scorer; only adjust the observer's original batch IDs.
        batch = ContrastiveEmbCollator()([{"protein_id": pid, "prot_emb": emb, "pos_go_ids": [20]}
                                         for pid, emb in embeddings.items()])
        raw = retriever.score_batch(frozen, batch)
        old = select_windows(frozen, batch, selected, raw_scores=raw)
        ranked = replay_ranked_windows(frozen, batch, selected, raw.numpy(), 3)
        np.testing.assert_array_equal(ranked[..., 0], [[row[0].start] for row in old])
        np.testing.assert_array_equal(ranked[:, 0], [[0, -1, -1], [0, 3, -1], [3, 4, 0], [0, 3, 4]])

    def test_random_windows_use_only_top1_length_and_private_rng(self):
        state = torch.random.get_rng_state()
        numpy_state = np.random.get_state()
        python_state = random.getstate()
        lengths = np.array([4, 4, 2, 1])
        starts, counts = random_starts("short", "validation", 42, 8, 5, 4, 3, lengths)
        np.testing.assert_array_equal(starts, [0, 0, 3, 4])
        np.testing.assert_array_equal(counts, np.ones(4))
        repeated = [random_starts("long", "train", 42, 8, 8, 4, 3, lengths[:2]) for _ in range(2)]
        np.testing.assert_array_equal(repeated[0], repeated[1])
        self.assertIn(repeated[0][0][0], (0, 3, 4))
        self.assertEqual(repeated[0][0][0], repeated[0][0][1])
        np.testing.assert_array_equal(repeated[0][1], [3, 3])
        torch.testing.assert_close(torch.random.get_rng_state(), state, atol=0, rtol=0)
        result = np.random.get_state()
        np.testing.assert_array_equal(result[1], numpy_state[1])
        self.assertEqual((result[0], *result[2:]), (numpy_state[0], *numpy_state[2:]))
        self.assertEqual(random.getstate(), python_state)

    def test_export_ignores_changed_labels_and_preserves_tied_and_padded_windows(self):
        changed = {pid: frozenset({30}) for pid in self.embeddings}
        alternate = replace(self.protocol, references=changed, source_references=changed)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            indices = root / "res_esm2_00000.index.tsv"
            indices.write_text("short\t0\t5\nlong\t5\t13\n", encoding="utf-8")
            metadata = root / "res_esm2_00000.meta.json"
            metadata.write_text('{"used_rows":13}', encoding="utf-8")
            matrix = root / "res_esm2_00000.data.npy"
            np.save(matrix, torch.cat(tuple(self.embeddings.values())).numpy(), allow_pickle=False)
            inventory = [(path.name, protocol._digest(path)) for path in (indices, metadata, matrix)]
            digest = hashlib.sha256(json.dumps(inventory, separators=(",", ":")).encode()).hexdigest()
            manifest = root / "run_manifest.json"
            saved = {"eval_batch_size": 2, "window_length": 4, "window_stride": 3, "mil_tau": .1,
                     "go_chunk_size": 2, "max_len": 16, "overlap": 4, "fp16": True}
            manifest.write_text(json.dumps({"config": saved}), encoding="utf-8")
            cfg = SimpleNamespace(
                paths=SimpleNamespace(residue_store=root), retrieval=SimpleNamespace(residue_store_sha256=digest),
                sweep=SimpleNamespace(ks=(1, 2)), checks=SimpleNamespace(raw_atol=1e-6),
                runtime=SimpleNamespace(device="cpu", scorer_torch_version=str(torch.__version__), scorer_autocast="disabled"),
                checkpoint=SimpleNamespace(sha256="fixture", run_manifest=manifest,
                                           run_manifest_sha256=protocol._digest(manifest)),
            )
            frozen = [self.frozen(self.ids, view) for view in (self.protocol, alternate)]
            with patch.dict(os.environ, {"HF_HOME": str(root / "hf_cache")}), \
                    patch.object(candidates, "build_protocol", side_effect=[self.protocol, alternate]), \
                    patch.object(candidates, "_cache_id", return_value="fixture"), \
                    patch.object(candidates, "_cache_path", side_effect=[root / "original", root / "changed"]), \
                    patch.object(retriever, "load_frozen", side_effect=frozen):
                original = candidates.export_candidates(cfg, "validation")
                modified = candidates.export_candidates(cfg, "validation")
            pids = self.protocol.protein_ids
            shard = candidates._read_part(original / "part-000000", self.protocol, pids, 2, 2, True)
            altered = candidates._read_part(modified / "part-000000", alternate, pids, 2, 2, True)
            self.assertNotEqual(shard.targets, altered.targets)
            np.testing.assert_array_equal(shard.raw_scores, altered.raw_scores)
            for field in shard.candidates:
                np.testing.assert_array_equal(shard.candidates[field], altered.candidates[field], err_msg=field)
            np.testing.assert_array_equal(shard.candidates["go_ids"], [[10, 20], [10, 20]])
            np.testing.assert_array_equal(shard.candidates["starts"], [[3, 3], [0, 0]])
            np.testing.assert_array_equal(shard.candidates["ends"], [[5, 5], [4, 4]])
            np.testing.assert_array_equal(shard.candidates["padded_ends"], [[7, 7], [4, 4]])
            for row, pid in enumerate(pids):
                choices = [random_starts(pid, "validation", 42, item.padded_batch_length, len(self.embeddings[pid]),
                                         4, 3, item.candidates["valid_lengths"][row])[0] for item in (shard, altered)]
                np.testing.assert_array_equal(*choices)
            prefix = candidates._read_part(original / "part-000000", self.protocol, pids, 2, 1, False)
            np.testing.assert_array_equal(prefix.candidates["go_ids"], [[10], [10]])

        batch = ContrastiveEmbCollator()([{"protein_id": pid, "prot_emb": emb, "pos_go_ids": [10]}
                                         for pid, emb in self.embeddings.items()])
        short, long = select_windows(frozen[0], batch, ((10,), (10,)))
        self.assertEqual(short[0].padded_mask, (True, True, False, False))
        self.assertEqual(short[0].report_coordinates, (4, 5))
        self.assertEqual(long[0].start, 0)


class RealRawTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("MF_RERANK_RAW_CONFIG"), "RunPod MF04 inputs require MF_RERANK_RAW_CONFIG")
    def test_real_mf04_replay_matches_original_validation_trainer(self):
        cfg = load_config(os.environ["MF_RERANK_RAW_CONFIG"], variant="R0", skip_r0_tokens=True)
        result = retriever.load_frozen(cfg, "validation").parity
        self.assertTrue(result["passed"])
        self.assertTrue(result["go_order_equal"])
        self.assertGreater(result["n_pairs"], 0)
        self.assertEqual(result["mismatches"]["raw_pairs"], 0)
        for k in cfg.sweep.ks:
            mismatch = result["mismatches"]["topk"][k]
            self.assertEqual(mismatch["rank_order_mismatched_proteins"], 0)
            self.assertEqual(mismatch["membership_mismatched_proteins"], 0)
