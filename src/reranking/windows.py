"""Select score-sensitive B3-FA windows on the original padded batch."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from numbers import Integral
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from src.mzsgo_fa_case_study.extract import LocalEvidenceCapture, window_starts
from src.reports.evaluate_general_region_localization import window_responsibilities
from src.reports.localization_metrics import choose_window
from src.reranking.protocol import _require

if TYPE_CHECKING:
    from src.reranking.retriever import FrozenRetriever


@dataclass(frozen=True)
class WindowSelection:
    protein_id: str
    go_id: int
    start: int
    end: int
    mask: tuple[bool, ...]
    valid_length: int
    weight: float
    padded_end: int
    padded_mask: tuple[bool, ...]

    @property
    def report_coordinates(self) -> tuple[int, int]:
        """Return one-based inclusive localization-report coordinates."""
        return self.start + 1, self.end


def _select_capture(
    protein_id: str, go_id: int, captured: Mapping[str, Any],
    mask: np.ndarray, window_length: int, window_stride: int,
) -> WindowSelection:
    _require(mask.ndim == 1 and mask.dtype == np.bool_ and len(mask) == captured["padded_batch_length"],
             "Capture does not match the original padded residue mask")
    length = int(mask.sum())
    _require(length > 0 and length == captured["protein_length"]
             and bool(mask[:length].all()) and not bool(mask[length:].any()),
             "Expected a contiguous nonempty residue mask")
    windows = captured["windows"]
    starts = window_starts(len(mask), window_length, window_stride)
    expected = [(start + 1, min(start + window_length, length))
                for start in starts if start < length]
    _require([(window["start"], window["end"]) for window in windows] == expected,
             "Captured windows differ from the original padded window grid")

    weights = window_responsibilities(captured)
    index = choose_window(windows, weights)
    selected = windows[index]
    begin, end = selected["start"] - 1, selected["end"]
    padded_end = min(begin + window_length, len(mask))
    actual_mask = tuple(mask[begin:end].tolist())
    padded_mask = tuple(mask[begin:padded_end].tolist())
    valid_length = sum(padded_mask)
    _require(valid_length == selected["valid_residue_count"] == sum(actual_mask) > 0,
             "Selected window length disagrees with the observed scorer mask")
    return WindowSelection(protein_id, go_id, begin, end, actual_mask, valid_length,
                           float(weights[index]), padded_end, padded_mask)


def select_windows(
    retriever: FrozenRetriever,
    batch: Mapping[str, Any],
    candidate_go_ids: Sequence[Sequence[int]],
    *,
    raw_scores: Any = None,
) -> tuple[tuple[WindowSelection, ...], ...]:
    """Replay one original batch, observing every supplied natural candidate.

    Candidate rows follow the batch protein order and retain the caller's GO
    order. Coordinates are zero-based and half-open. The effective mask aligns
    with [start:end]; padded_mask aligns with the scorer's [start:padded_end].
    If supplied, raw_scores is the full RAW matrix from the same batch. It is
    checked against the hooked replay and is never changed.
    """
    from src.reranking.retriever import score_batch

    _require(retriever.parity.get("passed") is True, "Validation RAW parity has not passed")
    pids = tuple(batch["protein_ids"])
    _require(bool(pids) and len(pids) == len(set(pids)) == len(candidate_go_ids),
             "Candidate rows must match unique original-batch protein IDs")
    columns = {go: column for column, go in enumerate(retriever.bank.go_ids)}
    cases = []
    row_case_ids = []
    for pid, row in zip(pids, candidate_go_ids):
        ids = tuple(row)
        _require(bool(ids) and all(isinstance(go, Integral) and not isinstance(go, bool) and go in columns for go in ids),
                 f"Invalid or out-of-universe candidate GO ID for {pid}")
        _require(len(ids) == len(set(ids)), f"Duplicate candidate GO ID for {pid}")
        indices = []
        for go in ids:
            case_id = len(cases)
            indices.append(case_id)
            cases.append({"case_id": case_id, "protein_id": pid, "go_id": int(go), "go_column": columns[go]})
        row_case_ids.append(indices)

    model = retriever.model
    with LocalEvidenceCapture(model, pids, cases, len(columns)) as observer:
        replayed = score_batch(retriever, batch)
    _require(observer.offset == len(pids) and observer.results.keys() == set(range(len(cases))),
             "The frozen scorer did not capture all requested candidate windows")
    if raw_scores is not None:
        prior = raw_scores.detach().float().cpu().numpy() if hasattr(raw_scores, "detach") else np.asarray(raw_scores)
        current = replayed.detach().float().cpu().numpy()
        atol = retriever.parity["raw_atol"]
        _require(prior.shape == current.shape and np.allclose(prior, current, atol=atol, rtol=0),
                 "Window observation replay differs from the supplied RAW score matrix")

    masks = batch["prot_attn_mask"].detach().cpu().numpy()
    return tuple(tuple(
        _select_capture(pids[row], cases[case_id]["go_id"], observer.results[case_id],
                        masks[row], model.window_length, model.window_stride)
        for case_id in indices
    ) for row, indices in enumerate(row_case_ids))


def valid_grid(padded: int, length: int, width: int, stride: int) -> np.ndarray:
    """Reconstruct the valid slice of the scorer grid for a contiguous residue mask."""
    _require(0 < length <= padded and min(width, stride) > 0, "Invalid scorer grid or empty protein mask")
    return np.asarray([start for start in window_starts(padded, width, stride) if start < length], dtype=np.int64)


def random_starts(pid: str, split: str, seed: int, padded: int, length: int, width: int, stride: int,
                  top_lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Select from one private per-protein permutation, conditional on Top1 length only."""
    starts = valid_grid(padded, length, width, stride)
    identity = json.dumps([seed, split, pid, padded, length, width, stride], separators=(",", ":"))
    entropy = int.from_bytes(hashlib.sha256(identity.encode()).digest(), "big")
    shuffled = np.random.Generator(np.random.PCG64(entropy)).permutation(starts)
    lengths = np.minimum(width, length - shuffled)
    first, counts = {}, {}
    for start, size in zip(shuffled, lengths):
        first.setdefault(int(size), int(start))
        counts[size] = counts.get(size, 0) + 1
    _require(all(size in first for size in top_lengths), f"No length-matched scorer window for {pid}")
    return (np.asarray([first[size] for size in top_lengths]),
            np.asarray([counts[size] for size in top_lengths]))


def ranked_starts(pid: str, go: int, capture: Mapping[str, Any], mask: np.ndarray,
                  width: int, stride: int, count: int) -> np.ndarray:
    """Rank distinct valid windows with the unchanged mixed responsibility tie rule."""
    original = _select_capture(pid, go, capture, mask, width, stride)
    windows = capture["windows"]
    weights = window_responsibilities(capture)
    order = sorted(range(len(windows)), key=lambda i: (-weights[i], windows[i]["start"], windows[i]["end"]))
    starts = [windows[index]["start"] - 1 for index in order[:count]]
    _require(starts[0] == original.start, f"Ranked window Top1 differs for {pid}/GO:{go:07d}")
    return np.asarray(starts + [-1] * (count - len(starts)), dtype=np.int32)


def replay_ranked_windows(retriever: FrozenRetriever, batch: Mapping[str, Any], candidate_go_ids: np.ndarray,
                          archived_raw: np.ndarray, count: int) -> np.ndarray:
    """Observe the unchanged scorer on an original batch with audited candidate columns."""
    from src.reranking.retriever import score_batch

    pids = tuple(batch["protein_ids"])
    bank = {go: col for col, go in enumerate(retriever.bank.go_ids)}
    _require(retriever.parity.get("passed") is True and len(pids) == len(candidate_go_ids),
             "Ranked windows need RAW parity and original candidate rows")
    cases = [{"case_id": case, "protein_id": pid, "go_id": int(go), "go_column": bank[go]}
             for case, (pid, go) in enumerate((pid, go) for pid, row in zip(pids, candidate_go_ids) for go in row)]
    model = retriever.model
    with LocalEvidenceCapture(model, pids, cases, len(bank)) as observer:
        raw = score_batch(retriever, batch).float().cpu().numpy()
    _require(observer.offset == len(pids) and observer.results.keys() == set(range(len(cases))),
             "Ranked window replay missed candidate cases")
    _require(raw.shape == archived_raw.shape and np.allclose(raw, archived_raw, atol=retriever.parity["raw_atol"], rtol=0),
             "Ranked window replay differs from archived RAW scores")
    # RAW tolerance alone cannot establish that candidates on the cutoff retain their ranks.
    k = candidate_go_ids.shape[1]
    columns = np.argsort(-raw, axis=1, kind="stable")[:, :k]
    _require(np.array_equal(np.asarray(retriever.bank.go_ids)[columns], candidate_go_ids),
             "Ranked window replay changed natural candidate order")
    masks = batch["prot_attn_mask"].cpu().numpy()
    starts = [ranked_starts(case["protein_id"], case["go_id"], observer.results[i], masks[i // k],
                           model.window_length, model.window_stride, count) for i, case in enumerate(cases)]
    return np.asarray(starts).reshape(*candidate_go_ids.shape, count)
