"""Tiny independent examples for the paired validation analysis and CLI."""
from __future__ import annotations

from contextlib import redirect_stdout, redirect_stderr
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src.evaluation import mzsgo_saved_retrieval as reader, validation_exports as exports
from src.reports import validation_comparison as reports


PLAN = exports.REPO / "configs/known_go_validation.yaml"


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.cfg, _, self.bins = exports.read_plan(PLAN)
        self.boot = dict(self.cfg["bootstrap"], replicates=23)
        self.ids = ["p1", "p2", "excluded"]
        self.gos = [1, 2, 3, 4]
        self.labels = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]], bool)
        self.raw = {
            "A": np.array([[1, -1], [1, -1]], np.float32),
            "B": np.array([[1, -1], [-1, 1]], np.float32),
            "C": np.array([[-1, 1], [1, -1]], np.float32),
        }

    def example(self, model, permute=False):
        ids, gos = self.ids, self.gos[:2]
        mask = np.array([True, True])
        meta = dict(branch="MF", seed=42, scope="validation_train_known_go", input_sha256={},
                    validation_order_sha256=reader._order_hash(ids), known_go_ids_sha256=reader._order_hash(gos),
                    active_go_ids_sha256=reader._order_hash(gos), n_zero_known_positives=1, eval_batch_size=2,
                    n_val_filtered_positive_pairs=1, checkpoint_sha256=model.lower() * 64)
        scope = dict(metadata=meta, identity={}, protein_ids=ids, active_go_ids=gos, candidate_mask=mask,
                     labels=self.labels[:, :2], eligible=self.labels.any(1), train_counts={1: 9, 2: 100})
        scores = np.vstack((self.raw[model], np.zeros((1, 2), np.float32)))
        labels = self.labels[:, :2]
        if permute:
            ids, gos = ids[::-1], gos[::-1]
            scores, labels = scores[::-1, ::-1], labels[::-1, ::-1]
        identity = dict(source_protein_order_sha256=reader._order_hash(ids), go_order_sha256=reader._order_hash(gos),
                        true_path_applied=False, score_kind="raw")
        return reader.evaluate_known_go_validation(scope, scores, protein_ids=ids, go_ids=gos, identity=identity,
                                                   source_labels=labels)

    def test_hand_deltas_permutations_and_aggregate_replay(self):
        results = {m: self.example(m, m == "B") for m in "ABC"}
        scores, groups, differences = reports.compare(results, self.bins, self.boot)
        self.assertEqual(len(scores), 3)
        self.assertEqual({s["contrast"] for s in differences}, {"B-A", "C-B"})
        d = {(r["contrast"], r["metric"]): r["delta"] for r in differences if r["group"] == "all"}
        for metric, expected in (("protein_mAP_full", .25), ("recall_at_200", 0), ("AP_at_200", .25),
                                 ("macro_term_AP", .5), ("benchmark_Fmax", 1/3), ("protein_PR_AUPR", -.25)):
            self.assertAlmostEqual(d["B-A", metric], expected, places=12)
        self.assertEqual(d["C-B", "protein_mAP_full"], -.5)
        self.assertEqual(d["C-B", "macro_term_AP"], -.5)
        # Draw p1 twice and p2 once. Above zero, P=R=2/3. At zero P=1/2, R=1.
        # Individual Fmax averaging would give 8/9. Trapezoidal area is (1/2+2/3)/6.
        draw = reports._protein_draw(results["A"], np.array([0, 0, 1]))
        self.assertAlmostEqual(draw[-2], 2/3)
        self.assertAlmostEqual(draw[-1], 7/36)
        empty = [r for r in groups if r["group"] == "10-99"]
        self.assertTrue(all(r["macro_term_AP"] is None and r["candidate_go"] == 0 for r in empty))
        self.assertTrue(all(r["eval_positive_pairs"] == 1 for r in groups if r["group"] != "10-99"))
        full = [r for r in differences if r["group"] == "all"]
        self.assertTrue(all(r["replicates"] == 23 for r in full))
        self.assertEqual(reports.compare({m: self.example(m) for m in "ABC"}, self.bins, self.boot)[2],
                         differences)

    def test_same_draws_and_unmatched_rows(self):
        results = {m: self.example("A", m == "B") for m in "ABC"}
        _, _, rows = reports.compare(results, self.bins, self.boot)
        for row in rows:
            if row["status"] == "ok":
                self.assertEqual((row["delta"], row["ci_low"], row["ci_high"]), (0, 0, 0))
        results["B"]["protein_ids"] = results["B"]["protein_ids"][::-1]
        with self.assertRaisesRegex(ValueError, "protein_ids"):
            reports.compare(results, self.bins, self.boot)

    def test_weighted_ties_and_zero_weight_policy(self):
        # Positive tied with a negative, then a second positive.
        weights = np.array([[1, 0], [3, 2], [2, 0]], float)
        values = reports._weighted_ap(np.array([1, 0, 1]), np.array([1, 1, 0]), weights)
        self.assertAlmostEqual(values[0], (1/4 + 2 * 3/6)/3)
        self.assertTrue(np.isnan(values[1]))
        record = reports._contrast(values, np.array([.5, .5]), "AP", "multiplier")
        self.assertIsNone(record["ci_low"])
        self.assertEqual(record["status"], "invalid_replicate_no_CI")
        self.assertIsNone(reports._contrast(np.array([1.]), np.array([0.]), "AP", "paired")["ci_high"])

    def test_boundaries_and_descriptive_only(self):
        masks = reports.frequency_masks([1, 9, 10, 99, 100, 101], self.bins)
        self.assertEqual([np.flatnonzero(mask).tolist() for mask in masks.values()], [[0, 1], [2, 3], [4, 5]])
        with self.assertRaisesRegex(ValueError, "train counts"):
            reports.frequency_masks([0], self.bins)
        self.assertEqual(reports.compare({"C": self.example("C")}, self.bins, self.boot)[2], [])

    def test_empty_scope_and_mismatched_provenance(self):
        results = {m: self.example(m) for m in "AB"}
        results["B"]["metadata"]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "seed"):
            reports.compare(results, self.bins, self.boot)
        for result in results.values():
            result["metadata"].update(seed=42, eligible_order_sha256=reader._order_hash([]))
            result.update(protein_ids=result["protein_ids"][:0], labels=result["labels"][:0],
                          metrics=None, term_ap_mask=np.zeros(2, bool))
        scores, _, deltas = reports.compare(results, self.bins, self.boot)
        self.assertIsNone(scores[0]["protein_mAP_full"])
        self.assertTrue(all(row["status"] == "empty_denominator" for row in deltas))

    def test_locked_configuration_and_entry_points(self):
        self.assertEqual(self.cfg["bootstrap"], dict(seed=42, replicates=2000, branch_index={"MF": 0, "BP": 1, "CC": 2}))
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            base = ["--config", str(PLAN), "--root", "data", "--out-dir", "out", "--check-only"]
            self.assertEqual(reader.main(base + ["--stage", "analyze"]), 0)
            for stage in ("smoke", "score"):
                for rid in self.cfg["runs"]:
                    self.assertEqual(reader.main(base + ["--stage", stage, "--run-id", rid, "--device", "cuda:0"]), 0)
            self.assertEqual(reader.main(base + ["--ks", "10"]), 1)
            self.assertEqual(reader.main(base + ["--stage", "score", "--run-id", "BP-A1"]), 1)

    def _synthetic_run(self, root, model):
        rid = "MF-" + model + "1"
        directory = root / self.cfg["runs"][rid]
        directory.mkdir(parents=True)
        cfg = dict(ablation_id={"A": "B1-1", "B": "B3", "C": "B3-FA"}[model], root=str(root),
                   seed=42, branch="MF", eval_batch_size=2, frequency_aware_infonce=model == "C", pbr_lambda=0.)
        hashes = dict(canonical_text="a" * 64, frozen_bank="b" * 64)
        for key, text in dict(train_ids="t\n", val_ids="\n".join(self.ids), candidate_ids="[1,2,3,4,5]",
                              temporal_ids="[5]", annotations=json.dumps(
                                  dict(t=[1, 1, 2, 3], p1=[1], p2=[2], excluded=[4]))).items():
            (root / key).write_text(text)
            cfg[exports.fa_scoring.INPUT_CONFIG_KEYS[key]] = key
            hashes[key] = reader.sha256_file(root / key)
        data = dict(branch="MF", input_sha256=hashes, n_train_proteins=1, n_val_proteins=3, n_active_go=4,
                    n_observed_train_go=3, n_train_positive_pairs=3, n_val_source_positive_pairs=3,
                    n_val_evaluated_positive_pairs=2, n_val_filtered_positive_pairs=1,
                    active_go_ids_sha256=reader._order_hash(self.gos))
        if model == "C":
            data["frequency_infonce"] = {"train_counts_sha256": exports.fa_scoring._json_hash(
                {"go_ids": self.gos, "counts": [1, 1, 1, 0]})}
        arch = dict(protein_mode="global_mean" if model == "A" else "local", segment_aggregation="learned",
                    gate_conditioning="go_text", score_segments=["name", "definition"], parent_strength=0.)
        path = directory / "run_manifest.json"
        path.write_text(json.dumps(dict(data=data, config=cfg, architecture=arch, source_sha256={"trainer.py": "f"*64})))
        row = dict(kg01_run_id=rid, branch="MF", seed="42", model=model, run_manifest_sha256=reader.sha256_file(path),
                   checkpoint_sha256=model.lower()*64, ablation_id=cfg["ablation_id"], training_identity=model)
        scope = exports._scope(root, path, row, None)
        cache = root / "out" / "scores" / rid
        cache.mkdir(parents=True)
        raw = np.full(self.labels.shape, -1, dtype=np.float32)
        raw[:2, :2] = self.raw[model]
        raw[:, 3] = 2
        np.save(cache / exports.SCORES, raw)
        np.savez(cache / exports.DATA, labels=self.labels, go_ids=self.gos, protein_ids=self.ids,
                 candidate_mask=scope["candidate_mask"])
        identity = exports._expected(scope, self.cfg, row)
        proof = dict(passed=True, go_order_equal=True, known_top_200_equal=True, checkpoint_sha256=row["checkpoint_sha256"],
                     go_order_sha256=data["active_go_ids_sha256"],
                     reference_trainer_sha256="f"*64, n_pairs=8, max_absolute_raw_difference=0.)
        identity.update(parity=proof, complete=True, protein_embeddings_sha256="e"*64, runtime={"torch": "fixture"},
                        bank_rows_sha256="f"*64, store_inventory_sha256="c"*64,
                        source_protein_order_sha256=reader._order_hash(self.ids), go_order_sha256=reader._order_hash(self.gos),
                        files={name: reader.sha256_file(cache / name) for name in (exports.SCORES, exports.DATA)})
        (cache / "manifest.json").write_text(json.dumps(identity))
        return row

    def test_synthetic_cache_to_reports_no_inference_no_overwrite(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            root = Path(tmp)
            rows = {r["kg01_run_id"]: r for r in (self._synthetic_run(root, model) for model in "ABC")}
            self.cfg["bootstrap"] = self.boot
            args = ["--config", str(PLAN), "--root", str(root), "--out-dir", str(root / "out"), "--stage"]
            with patch.object(exports, "read_plan", return_value=(self.cfg, rows, self.bins)), \
                    patch.object(exports, "_prepare", side_effect=AssertionError("Unexpected inference")):
                self.assertEqual(reader.main(args + ["frequencies", "--check-only"]), 0)
                self.assertFalse((root / "out" / "frequencies").exists())
                self.assertEqual(reader.main(args + ["frequencies"]), 0)
                self.assertEqual(reader.main(args + ["score", "--run-id", "MF-A1"]), 0)
                self.assertEqual(reader.main(args + ["analyze"]), 0)
                self.assertEqual(reader.main(args + ["analyze"]), 1)
                output = root / "out" / "analyze"
                with (output / "frequency_groups.csv").open() as stream:
                    groups = list(csv.DictReader(stream))
                self.assertEqual([row["train_proteins"] for row in groups], ["1", "1", "1"])
                self.assertEqual([row["eval_positive_pairs"] for row in groups], ["1", "1", "0"])
                self.assertEqual((root / "out" / "frequencies" / "frequency_groups.csv").read_bytes(),
                                 (output / "frequency_groups.csv").read_bytes())
                for name, digest in json.loads((output / "manifest.json").read_text())["files"].items():
                    self.assertEqual(reader.sha256_file(output / name), digest)
                cache = root / "out" / "scores" / "MF-A1"
                manifest = json.loads((cache / "manifest.json").read_text())
                manifest["parity"]["passed"] = False
                (cache / "manifest.json").write_text(json.dumps(manifest))
                self.assertEqual(reader.main(args + ["smoke", "--run-id", "MF-A1"]), 1)
                manifest["parity"]["passed"] = True
                np.savez(cache / exports.DATA, labels=self.labels, go_ids=self.gos, protein_ids=self.ids,
                         candidate_mask=np.ones(4, bool))
                manifest["files"][exports.DATA] = reader.sha256_file(cache / exports.DATA)
                (cache / "manifest.json").write_text(json.dumps(manifest))
                self.assertEqual(reader.main(args + ["score", "--run-id", "MF-A1"]), 1)
                (cache / exports.SCORES).write_bytes(b"partial")
                self.assertEqual(reader.main(args + ["score", "--run-id", "MF-A1"]), 1)


if __name__ == "__main__":
    unittest.main()
