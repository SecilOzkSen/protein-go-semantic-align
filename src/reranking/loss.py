"""Protein-balanced BCE for natural MF candidate pairs."""

from __future__ import annotations

import torch
from torch import nn


_PAIR_BCE = nn.BCEWithLogitsLoss(reduction="none")


def _protein_bce_from_denominators(
    logits: torch.Tensor, targets: torch.Tensor, denominators: torch.Tensor, n_proteins: int,
) -> torch.Tensor:
    """Apply the shared reduction with validated optimizer-step denominators."""
    dtype = torch.promote_types(logits.dtype, torch.float32)
    per_pair_loss = _PAIR_BCE(logits.to(dtype), targets.to(device=logits.device, dtype=dtype))
    return (per_pair_loss / denominators.to(device=logits.device, dtype=dtype)).sum() / n_proteins


def _group_counts(
    protein_indices: torch.Tensor, n_proteins: int, valid_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if type(n_proteins) is not int or n_proteins < 1:
        raise ValueError("An optimizer step must contain at least one protein")
    if protein_indices.ndim != 1 or protein_indices.dtype != torch.long:
        raise ValueError("Expected one int64 protein index per candidate")
    groups = protein_indices
    if valid_mask is not None:
        if valid_mask.shape != groups.shape or valid_mask.dtype != torch.bool:
            raise ValueError("Expected a boolean valid-candidate mask aligned with protein indices")
        groups = groups[valid_mask.to(groups.device)]
    if groups.numel() == 0:
        raise ValueError("Expected at least one valid candidate")
    if bool(((groups < 0) | (groups >= n_proteins)).any()):
        raise ValueError("A valid candidate has a protein index outside the optimizer step")
    return groups, torch.bincount(groups, minlength=n_proteins)


def protein_candidate_counts(
    protein_indices: torch.Tensor, n_proteins: int, *, valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Count valid pairs for every protein in the complete optimizer step."""
    _, counts = _group_counts(protein_indices, n_proteins, valid_mask)
    if bool((counts == 0).any()):
        raise ValueError("Every protein in the optimizer step must have at least one valid candidate")
    return counts


def protein_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    protein_indices: torch.Tensor,
    *,
    candidate_counts: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the supplied pairs' additive contribution to the step loss.

    Compute `candidate_counts` once over the complete optimizer step, using
    its actual protein count. If the step spans several batches, offset the
    batch-local MF10 protein indices into one step-wide index. Reuse the
    counts for every chunk and sum the losses or backpropagate each chunk
    before the optimizer step. Each protein receives the same total weight.

    Targets come from effective annotations. An unannotated natural candidate
    is an operational zero for BCE. Proteins with only zero targets are kept.
    A validity mask excludes padding before BCE and before counting.
    """
    if (logits.ndim != 1 or not logits.is_floating_point()
            or targets.shape != logits.shape or protein_indices.shape != logits.shape):
        raise ValueError("Expected aligned logits, targets, and protein indices with shape [N]")
    if candidate_counts.ndim != 1 or candidate_counts.dtype != torch.long or bool((candidate_counts <= 0).any()):
        raise ValueError("Expected positive int64 candidate counts for the complete optimizer step")

    groups, chunk_counts = _group_counts(protein_indices, candidate_counts.numel(), valid_mask)
    step_counts = candidate_counts.to(groups.device)
    if bool((chunk_counts > step_counts).any()):
        raise ValueError("A protein has more candidates in this chunk than in the complete optimizer step")
    if valid_mask is not None:
        logits = logits[valid_mask.to(logits.device)]
        targets = targets[valid_mask.to(targets.device)]
    if bool(((targets != 0) & (targets != 1)).any()):
        raise ValueError("Valid candidates must have binary annotation targets")

    return _protein_bce_from_denominators(logits, targets, step_counts[groups], step_counts.numel())
