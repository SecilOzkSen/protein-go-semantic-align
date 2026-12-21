"""CPU regressions for the shared model and production chunked backward path."""

from dataclasses import replace
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.reranking.config import Model, ResolvedVariant
from src.reranking.dataset import ModelInputs, ProteinCandidates, _check_chunks, collate
from src.reranking.device_batches import DeviceTokenBank, stage_cuda_tokens
from src.reranking.evaluate import _score_batch
from src.reranking.go_tokens import GoTokenBank
from src.reranking.model import WindowReranker
from src.reranking.trainer import _optimizer_step


SEED = 42
RA = ResolvedVariant("RA", "mean", "fixture", (), Model(hidden_dim=2, dropout=0.0), None, None, None)
RB = replace(RA, variant="RB", pooling="attention")
RRAN = replace(RA, variant="RRan")
K3 = replace(RA, variant="RA-K3")
K3_ATTN = replace(K3, variant="RA-K3-attn", window_aggregation="go_attention")
# Float32 dot products, softmax, and multi-chunk gradient sums round at different points.
READOUT_TOL = {"atol": 1e-6, "rtol": 1e-6}
GRAD_TOL = {"atol": 2e-7, "rtol": 1e-5}


def _controlled_state(model):
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.residue_projection.weight.copy_(torch.eye(2))
        model.go_projection.weight.copy_(torch.eye(2))
        # Read q[0] and context[0] from each segment, plus the RAW score.
        model.head[0].weight[0, [0, 2, 6, 8, 12]] = 1
        model.head[0].bias[0] = 1
        model.head[3].weight[0, 0] = 1
    return model.state_dict()


def _inputs():
    return ModelInputs(
        residue=torch.tensor([[[2., 1.], [2., 3.], [9., 8.]]]),
        residue_mask=torch.tensor([[True, True, False]]),
        go_tokens=torch.tensor([[[[1., 0.], [3., 4.]], [[5., 6.], [7., 8.]]]]),
        go_token_mask=torch.tensor([[[True, False], [True, True]]]),
        segment_present=torch.tensor([[True, False]]),
        raw_scores=torch.tensor([.25]),
    )


def _score_and_features(model, inputs):
    features = []
    hook = model.head.register_forward_pre_hook(lambda _, args: features.append(args[0].detach().clone()))
    try:
        with torch.no_grad():
            logits = model(inputs)
    finally:
        hook.remove()
    return logits, features[0]


class ReadoutTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED)
            self.ra = WindowReranker(2, 2, RA).eval()
            self.rb = WindowReranker(2, 2, RB).eval()
        self.rb.load_state_dict(_controlled_state(self.ra), strict=True)

    def test_legacy_logits_match_pre_win04_recordings(self):
        # Recorded from 2f084d3, torch 2.6.0, seed 42, dropout disabled.
        expected = {
            "RA": ([-.009875372052192688, .23801225423812866, .19466155767440796],
                   [-.01031494140625, .2373046875, .1943359375]),
            "RB": ([-.009516119956970215, .23801225423812866, .19466155767440796],
                   [-.00933837890625, .2373046875, .1943359375]),
            "RA-K3": ([.023122727870941162, .22548824548721313, .19466155767440796],
                      [.0228271484375, .224609375, .1943359375]),
        }
        expected["RRan"] = expected["RA"]
        residues = (torch.arange(81).reshape(3, 3, 3, 3).float() - 37) / 13
        windows = torch.tensor([[[1, 1, 1], [1, 1, 0], [0, 0, 0]], [[1, 0, 0], [1, 1, 1], [1, 1, 0]],
                                [[1, 1, 0], [0, 0, 0], [0, 0, 0]]], dtype=torch.bool)
        tokens = (torch.arange(36).reshape(3, 2, 2, 3).float() - 16) / 9
        inputs = ModelInputs(residues, windows, tokens,
                            torch.tensor([[[1, 1], [0, 0]], [[1, 0], [1, 1]], [[1, 1], [1, 1]]], dtype=torch.bool),
                            torch.tensor([[1, 0], [1, 1], [1, 1]], dtype=torch.bool), torch.tensor([.15, -.25, .7]))
        for run in (RA, RB, RRAN, K3):
            with self.subTest(variant=run.variant), torch.random.fork_rng(devices=[]):
                torch.manual_seed(SEED)
                model = WindowReranker(3, 3, replace(run, model=Model(4, 0.))).eval()
                row = inputs if run == K3 else replace(inputs, residue=residues[:, 0], residue_mask=windows[:, 0])
                for amp, golden in zip((False, True), expected[run.variant]):
                    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                        actual = model(row).float()
                    torch.testing.assert_close(actual, torch.tensor(golden), atol=1e-6, rtol=0)

    def test_one_valid_window_matches_ra_and_uniform_window_attention_matches_mean(self):
        attention = WindowReranker(2, 2, K3_ATTN).eval()
        mean = WindowReranker(2, 2, K3).eval()
        for model in (attention, mean):
            model.load_state_dict(self.ra.state_dict(), strict=True)
        row = _inputs()
        residues = torch.stack((row.residue, row.residue + 5), dim=1)
        valid = torch.stack((row.residue_mask, torch.zeros_like(row.residue_mask)), dim=1)
        one = replace(row, residue=residues, residue_mask=valid)
        torch.testing.assert_close(_score_and_features(attention, one)[0], _score_and_features(self.ra, row)[0], **READOUT_TOL)
        # Zero queries make every valid window's attention score equal.
        uniform = replace(one, residue_mask=torch.stack((row.residue_mask, row.residue_mask), dim=1),
                          go_tokens=torch.zeros_like(row.go_tokens))
        actual, features = _score_and_features(attention, uniform)
        expected, expected_features = _score_and_features(mean, uniform)
        torch.testing.assert_close(actual, expected, **READOUT_TOL)
        torch.testing.assert_close(features, expected_features, **READOUT_TOL)
        self.assertEqual([(n, p.numel()) for n, p in attention.named_parameters()],
                         [(n, p.numel()) for n, p in mean.named_parameters()])

    def test_window_attention_uses_distinct_go_token_queries_and_masks(self):
        model = WindowReranker(2, 2, K3_ATTN).eval()
        model.load_state_dict(self.ra.state_dict(), strict=True)
        row = _inputs()
        component = math.sqrt(2) * math.log(3)
        tokens = row.go_tokens.clone()
        tokens[0, 0] = torch.tensor([[component, 0.], [-component, 0.]])
        row = replace(row, go_tokens=tokens, go_token_mask=torch.ones_like(row.go_token_mask),
                      residue=torch.tensor([[[[0., 0.], [9., 9.]], [[1., 0.], [-9., 9.]], [[9., 9.], [9., 9.]]]]),
                      residue_mask=torch.tensor([[[True, False], [True, False], [False, False]]]))
        with patch.object(torch, "bmm", wraps=torch.bmm) as multiply:
            logits, features = _score_and_features(model, row)
        weights, values = multiply.call_args.args
        torch.testing.assert_close(weights[0, :2], torch.tensor([[.25, .75, 0.], [.75, .25, 0.]]), **READOUT_TOL)
        torch.testing.assert_close(values[0], torch.tensor([[0., 0.], [1., 0.], [0., 0.]]), **READOUT_TOL)
        torch.testing.assert_close(features[0, [2, 4]], torch.tensor([.5, .25 * component]), **READOUT_TOL)
        torch.testing.assert_close(logits, torch.tensor([1.75]), **READOUT_TOL)
        changed = replace(row, residue=row.residue.masked_fill(~row.residue_mask.unsqueeze(-1), -123.),
                          go_tokens=tokens.masked_fill(~row.segment_present[:, :, None, None], 123.))
        torch.testing.assert_close(_score_and_features(model, changed)[0], logits, atol=0, rtol=0)
        masked = replace(row, go_token_mask=torch.tensor([[[True, False], [True, True]]]))
        modified = replace(masked, go_tokens=tokens.masked_fill(~masked.go_token_mask.unsqueeze(-1), -123.))
        torch.testing.assert_close(_score_and_features(model, modified)[0], _score_and_features(model, masked)[0], atol=0, rtol=0)
        residues, mask = row.residue.clone(), row.residue_mask.clone()
        residues[0, 2, 0] = torch.tensor([-1., 0.])
        mask[0, 2, 0] = True
        with patch.object(torch, "bmm", wraps=torch.bmm) as multiply:
            model(replace(row, residue=residues, residue_mask=mask))
        torch.testing.assert_close(multiply.call_args.args[0][0, :2],
                                   torch.tensor([[3., 9., 1.], [3., 1., 9.]]) / 13, **READOUT_TOL)
        with self.assertRaisesRegex(ValueError, "at least one valid residue"):
            model(replace(row, residue_mask=torch.zeros_like(row.residue_mask)))

    def test_shared_parameter_layout_accepts_the_same_state_dict(self):
        ra = dict(self.ra.named_parameters())
        rb = dict(self.rb.named_parameters())
        self.assertEqual({name: p.shape for name, p in ra.items()}, {name: p.shape for name, p in rb.items()})
        self.assertEqual(sum(p.numel() for p in ra.values()), sum(p.numel() for p in rb.values()))
        for name in ra:
            torch.testing.assert_close(ra[name], rb[name], atol=0, rtol=0)
        self.ra.load_state_dict(self.rb.state_dict(), strict=True)

    def test_one_residue_has_the_same_context_and_logit(self):
        inputs = replace(_inputs(), residue_mask=torch.tensor([[True, False, False]]))
        expected_context = torch.tensor([[2., 1.]])
        for model in (self.ra, self.rb):
            with self.subTest(pooling=model.pooling):
                logits, features = _score_and_features(model, inputs)
                torch.testing.assert_close(features[:, 2:4], expected_context, **READOUT_TOL)
                torch.testing.assert_close(logits, torch.tensor([4.25]), **READOUT_TOL)

    def test_window_variants_keep_legacy_one_window_logits_and_parameters(self):
        inputs = _inputs()
        legacy = torch.tensor([4.25])  # Controlled RA head: bias 1 + q 1 + residue mean 2 + RAW .25.
        for run in (RA, RRAN, K3):
            model = WindowReranker(2, 2, run).eval()
            model.load_state_dict(self.ra.state_dict(), strict=True)
            self.assertEqual([(key, p.shape) for key, p in model.named_parameters()],
                             [(key, p.shape) for key, p in self.ra.named_parameters()])
            row = inputs if run != K3 else replace(inputs, residue=inputs.residue.unsqueeze(1),
                                                    residue_mask=inputs.residue_mask.unsqueeze(1))
            logits, _ = _score_and_features(model, row)
            torch.testing.assert_close(logits, legacy, **READOUT_TOL)

    def test_equal_window_means_ignore_absent_slots_and_masked_values(self):
        model = WindowReranker(2, 2, K3).eval()
        model.load_state_dict(self.ra.state_dict(), strict=True)
        inputs = _inputs()
        residue = torch.tensor([[[[2., 1.], [4., 3.], [90., 90.]],
                                 [[9., 4.], [99., 99.], [99., 99.]],
                                 [[12., 6.], [91., 91.], [91., 91.]]]])
        mask = torch.tensor([[[True, True, False], [True, False, False], [True, False, False]]])
        for count, context in ((1, [3., 2.]), (2, [6., 3.]), (3, [8., 4.])):
            valid = mask.clone()
            valid[:, count:] = False
            row = replace(inputs, residue=residue, residue_mask=valid)
            logits, features = _score_and_features(model, row)
            tokens = inputs.go_tokens.masked_fill(~(inputs.go_token_mask & inputs.segment_present.unsqueeze(-1)).unsqueeze(-1), 99)
            changed, _ = _score_and_features(model, replace(row, residue=residue.masked_fill(~valid.unsqueeze(-1), -99),
                                                           go_tokens=tokens))
            torch.testing.assert_close(features[:, 2:4], torch.tensor([context]), **READOUT_TOL)
            torch.testing.assert_close(logits, torch.tensor([context[0] + 2.25]), **READOUT_TOL)
            torch.testing.assert_close(changed, logits, atol=0, rtol=0)
        with self.assertRaisesRegex(ValueError, "at least one valid residue"):
            model(replace(inputs, residue=residue, residue_mask=torch.zeros_like(mask)))

    def _attention_score(self, inputs):
        # Observe the actual attention passed to the value multiplication while leaving bmm intact.
        with patch.object(torch, "bmm", wraps=torch.bmm) as multiply:
            logits, features = _score_and_features(self.rb, inputs)
        return logits, features, multiply.call_args.args[0][0, 0]

    def test_distinct_residues_with_equal_query_scores_have_uniform_attention(self):
        inputs = _inputs()
        ra_logits, ra_features = _score_and_features(self.ra, inputs)
        rb_logits, rb_features, weights = self._attention_score(inputs)
        torch.testing.assert_close(weights, torch.tensor([.5, .5, 0.]), **READOUT_TOL)
        torch.testing.assert_close(rb_features[:, 2:4], torch.tensor([[2., 2.]]), **READOUT_TOL)
        torch.testing.assert_close(rb_features, ra_features, **READOUT_TOL)
        torch.testing.assert_close(rb_logits, ra_logits, **READOUT_TOL)
        torch.testing.assert_close(rb_logits, torch.tensor([4.25]), **READOUT_TOL)

    def test_nonuniform_attention_matches_the_analytic_weights_and_context(self):
        inputs = _inputs()
        token_component = math.sqrt(2) * math.log(3)
        tokens = inputs.go_tokens.clone()
        tokens[0, 0, 0] = torch.tensor([token_component, 0.])
        inputs = replace(inputs, go_tokens=tokens, residue=torch.tensor([[[0., 2.], [1., 4.], [9., 8.]]]))
        logits, features, weights = self._attention_score(inputs)
        # Scaled scores are 0 and log(3). The masked residue receives zero mass.
        torch.testing.assert_close(weights, torch.tensor([.25, .75, 0.]), **READOUT_TOL)
        torch.testing.assert_close(features[:, 2:4], torch.tensor([[.75, 3.5]]), **READOUT_TOL)
        torch.testing.assert_close(logits, torch.tensor([2. + token_component]), **READOUT_TOL)

    def test_masked_inputs_are_inert_and_absent_definition_features_are_zero(self):
        inputs = _inputs()
        residue = inputs.residue.clone()
        tokens = inputs.go_tokens.clone()
        residue[0, 2] = torch.tensor([-90., 51.])
        tokens[0, 0, 1] = torch.tensor([31., -75.])
        tokens[0, 1] = torch.tensor([[-46., 21.], [89., -54.]])
        changed = replace(inputs, residue=residue, go_tokens=tokens)
        for model in (self.ra, self.rb):
            with self.subTest(pooling=model.pooling):
                logits, features = _score_and_features(model, inputs)
                modified_logits, modified_features = _score_and_features(model, changed)
                self.assertTrue(bool(torch.isfinite(modified_logits).all()))
                torch.testing.assert_close(modified_logits, logits, **READOUT_TOL)
                torch.testing.assert_close(modified_features, features, **READOUT_TOL)
                torch.testing.assert_close(features[:, 6:12], torch.zeros(1, 6), atol=0, rtol=0)

    def test_empty_residue_window_is_rejected(self):
        inputs = _inputs()
        inputs = replace(inputs, residue_mask=torch.zeros_like(inputs.residue_mask))
        for model in (self.ra, self.rb):
            with self.subTest(pooling=model.pooling), self.assertRaisesRegex(ValueError, "at least one valid residue"):
                model(inputs)

    def test_ra_logit_depends_on_the_valid_go_query(self):
        inputs = _inputs()
        tokens = inputs.go_tokens.clone()
        tokens[0, 0, 0, 0] = 3
        baseline, baseline_features = _score_and_features(self.ra, inputs)
        changed, changed_features = _score_and_features(self.ra, replace(inputs, go_tokens=tokens))
        torch.testing.assert_close(baseline_features[:, 2:4], changed_features[:, 2:4], atol=0, rtol=0)
        torch.testing.assert_close(baseline, torch.tensor([4.25]), **READOUT_TOL)
        torch.testing.assert_close(changed, torch.tensor([6.25]), **READOUT_TOL)


def _training_inputs():
    rng = np.random.default_rng(SEED)
    location = Path("synthetic-token-bank")
    ids = (10, 20, 30)
    shape = (3, 2, 2)
    bank = GoTokenBank(
        location, ids, {}, False, {go: index for index, go in enumerate(ids)},
        rng.normal(scale=.25, size=(*shape, 2)).astype(np.float32),
        {"input_ids": np.ones(shape, dtype=np.int64), "attention_mask": np.ones(shape, dtype=bool),
         "special_tokens_mask": np.zeros(shape, dtype=bool),
         "segment_present": np.array([[True, True], [True, False], [True, True]])},
    )
    proteins = []
    for pid, order, references in (("P0", ids, frozenset({10, 30})), ("P1", (20, 30, 10), frozenset({40}))):
        windows = torch.from_numpy(rng.normal(scale=.25, size=(2, 3, 2)).astype(np.float32))
        proteins.append(ProteinCandidates(
            pid, location, torch.tensor(order), torch.arange(1, 4), torch.tensor([.4, .1, -.2]),
            torch.tensor([go in references for go in order]), references, references, windows,
            torch.tensor([[True, True, False], [True, True, True]]), torch.tensor([0, 0, 1]),
        ))
    return proteins, bank


class ChunkedBackwardTests(unittest.TestCase):
    def test_production_chunked_backward_matches_full_batch_for_both_variants(self):
        proteins, bank = _training_inputs()
        for variant in (RA, RB, K3, K3_ATTN):
            with self.subTest(variant=variant.variant):
                rows = proteins if variant not in (K3, K3_ATTN) else [replace(row, window_indices=torch.tensor([[0, 1, -1],
                                                                                                  [0, -1, -1],
                                                                                                  [1, 0, -1]])) for row in proteins]
                self._check_chunked_backward(rows, bank, variant)

    def _check_chunked_backward(self, proteins, bank, variant):
        full = collate(proteins, chunk_size=6)
        chunked = collate(proteins, chunk_size=4)
        self.assertEqual(_check_chunks(full, bank), _check_chunks(chunked, bank))
        # The first slice crosses protein boundaries and the second slice is short.
        self.assertEqual([len(chunk.pairs.labels) for chunk in chunked.iter_chunks(bank)], [4, 2])
        fixed = next(full.iter_chunks(bank))
        for resolved in (variant,):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(SEED)
                reference = WindowReranker(2, 2, resolved)
                split = WindowReranker(2, 2, resolved)
                initial = {name: tensor.clone() for name, tensor in reference.state_dict().items()}
                split.load_state_dict(initial, strict=True)
                with torch.no_grad():
                    logits = reference(fixed.inputs).tolist()
                pair_bce = [math.log1p(math.exp(-logit if target else logit))
                            for logit, target in zip(logits, [1, 0, 1, 0, 0, 0])]
                expected_loss = (sum(pair_bce[:3]) / 3 + sum(pair_bce[3:]) / 3) / 2
                losses = []
                for model, batch in ((reference, full), (split, chunked)):
                    optimizer = torch.optim.AdamW(model.parameters(), lr=0)
                    losses.append(_optimizer_step(model, optimizer, batch, bank, torch.device("cpu"), False))
                self.assertAlmostEqual(losses[0], expected_loss, places=6)
                self.assertAlmostEqual(losses[1], losses[0], places=6)
                self.assertTrue(any(bool(parameter.grad.abs().max() > 0) for parameter in reference.parameters()))
                for name, expected in reference.named_parameters():
                    actual = split.get_parameter(name)
                    torch.testing.assert_close(actual.grad, expected.grad, **GRAD_TOL, msg=name)
                    torch.testing.assert_close(expected, initial[name], atol=0, rtol=0)
                    torch.testing.assert_close(actual, initial[name], atol=0, rtol=0)


class DeviceBatchTests(unittest.TestCase):
    def _check_device_path(self, device, *, amp):
        proteins, bank = _training_inputs()
        batch = collate(proteins, chunk_size=4)
        staged = DeviceTokenBank(bank, device)
        self.assertEqual(staged.embeddings.dtype, torch.float32)
        original_chunks = list(batch.iter_chunks(bank))
        resident_chunks = list(staged.iter_chunks(batch))
        self.assertEqual(len(original_chunks), len(resident_chunks))
        for original, resident in zip(original_chunks, resident_chunks):
            for name, tensor in vars(original.inputs).items():
                value = getattr(resident.inputs, name)
                self.assertEqual(value.device, device)
                torch.testing.assert_close(tensor, value.cpu(), atol=0, rtol=0)

        expected = {"expected_ids": batch.pairs.go_ids.reshape(2, 3).numpy(),
                    "expected_raw": batch.raw_scores.reshape(2, 3).numpy(),
                    "expected_labels": batch.pairs.labels.reshape(2, 3).numpy()}
        devices = [device.index] if device.type == "cuda" else []
        for variant in (RA, RB):
            with self.subTest(variant=variant.variant), torch.random.fork_rng(devices=devices):
                torch.manual_seed(SEED)
                reference = WindowReranker(2, 2, variant).to(device)
                optimized = WindowReranker(2, 2, variant).to(device)
                optimized.load_state_dict(reference.state_dict())
                previous = torch.optim.AdamW(reference.parameters(), lr=.001)
                current = torch.optim.AdamW(optimized.parameters(), lr=.001)
                loss = _optimizer_step(reference, previous, batch, bank, device, amp)
                resident_loss = _optimizer_step(optimized, current, batch, bank, device, amp, staged)
                self.assertAlmostEqual(resident_loss, loss, places=6)
                for name, parameter in reference.named_parameters():
                    other = optimized.get_parameter(name)
                    torch.testing.assert_close(other.grad, parameter.grad, **GRAD_TOL, msg=name)
                    torch.testing.assert_close(other, parameter, **GRAD_TOL, msg=name)
                with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    logits = _score_batch(reference.eval(), batch, bank, device=device, **expected)
                    resident_logits = _score_batch(reference, batch, bank, device=device, device_tokens=staged, **expected)
                np.testing.assert_array_equal(logits, resident_logits)

    def test_staged_inputs_optimizer_step_and_validation_match_on_cpu(self):
        self._check_device_path(torch.device("cpu"), amp=False)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA runner required for the resident bank parity test")
    def test_staged_inputs_optimizer_step_and_validation_match_on_cuda(self):
        self._check_device_path(torch.device("cuda", torch.cuda.current_device()), amp=torch.cuda.is_bf16_supported())

    def test_low_vram_keeps_streaming_path(self):
        _, bank = _training_inputs()
        with patch.object(torch.cuda, "mem_get_info", return_value=(128, 4096)):
            self.assertIsNone(stage_cuda_tokens(bank, torch.device("cuda:0")))

    def test_stager_rejects_a_fully_masked_window_before_upload(self):
        proteins, bank = _training_inputs()
        batch = collate(proteins, chunk_size=4)
        invalid = replace(batch, window_masks=torch.zeros_like(batch.window_masks))
        with self.assertRaisesRegex(ValueError, "at least one valid residue"):
            next(DeviceTokenBank(bank, torch.device("cpu")).iter_chunks(invalid))
