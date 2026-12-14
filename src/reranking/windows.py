"""Select score-sensitive B3-FA windows on the original padded batch."""

from __future__ import annotations

from dataclasses import dataclass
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
