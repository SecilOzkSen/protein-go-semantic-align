"""Shared window reranker for RA mean readout and RB residue attention."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:
    from src.reranking.config import ResolvedVariant
    from src.reranking.dataset import ModelInputs


class WindowReranker(nn.Module):
    """Score frozen residue and GO token inputs with one shared parameter layout."""

    def __init__(self, residue_dim: int, go_dim: int, run: ResolvedVariant) -> None:
        super().__init__()
        if run.model is None or run.pooling not in ("mean", "attention"):
            raise ValueError("WindowReranker requires a learned variant")
        if min(residue_dim, go_dim) < 1:
            raise ValueError("Residue and GO token dimensions must be positive")

        width = run.model.hidden_dim
        self.pooling = run.pooling
        self.window_aggregation = run.window_aggregation
        if self.window_aggregation == "go_attention" and self.pooling != "mean":
            raise ValueError("GO window attention requires mean residue pooling")
        self.residue_projection = nn.Linear(residue_dim, width)
        self.go_projection = nn.Linear(go_dim, width)
        self.head = nn.Sequential(
            nn.Linear(2 * 3 * width + 1, width),
            nn.ReLU(),
            nn.Dropout(run.model.dropout),
            nn.Linear(width, 1),
        )

    def forward(self, inputs: ModelInputs, *, window_mask_checked: bool = False) -> torch.Tensor:
        """Return one logit per pair; the device batch loader can validate masks before upload."""
        residue, go = inputs.residue, inputs.go_tokens
        window_mask, token_mask = inputs.residue_mask, inputs.go_token_mask
        present, raw = inputs.segment_present, inputs.raw_scores
        multi = residue.ndim == 4
        if self.window_aggregation == "go_attention" and not multi:
            raise ValueError("GO window attention requires a separate window axis")
        if (residue.ndim not in (3, 4) or (multi and self.pooling != "mean")
                or go.ndim != 4 or residue.shape[0] == 0 or go.shape[2] == 0
                or go.shape[:2] != (residue.shape[0], 2) or raw.shape != (residue.shape[0],)
                or residue.shape[-1] != self.residue_projection.in_features
                or go.shape[-1] != self.go_projection.in_features):
            raise ValueError("Expected aligned residue windows, GO [N,2,L,Dg], and RAW [N] tensors")
        if (window_mask.shape != residue.shape[:-1] or token_mask.shape != go.shape[:3]
                or present.shape != go.shape[:2]
                or any(mask.dtype != torch.bool for mask in (window_mask, token_mask, present))):
            raise ValueError("Expected aligned boolean residue, GO token, and segment masks")
        if not window_mask_checked and not bool(window_mask.flatten(1).any(dim=1).all()):
            raise ValueError("Every candidate window must contain at least one valid residue")

        token_mask = token_mask & present.unsqueeze(-1)
        valid_residues = window_mask.unsqueeze(-1)
        valid_tokens = token_mask.unsqueeze(-1)
        h = self.residue_projection(residue.masked_fill(~valid_residues, 0)).masked_fill(~valid_residues, 0)
        q = self.go_projection(go.masked_fill(~valid_tokens, 0))
        queries = q.flatten(1, 2)
        read_dtype = torch.promote_types(h.dtype, torch.float32)

        # Both paths accumulate the same projected residue values in float32
        # under mixed precision, including the attention weights and readout.
        with torch.autocast(device_type=h.device.type, enabled=False):
            values = h.to(read_dtype)
            if self.pooling == "mean":
                lengths = window_mask.sum(dim=-1, keepdim=True)
                context = values.sum(dim=-2) / lengths.clamp_min(1)
                if self.window_aggregation == "go_attention":
                    valid_windows = lengths.squeeze(-1) > 0
                    scores = torch.bmm(queries.to(read_dtype), context.transpose(1, 2)) / math.sqrt(h.shape[-1])
                    attention = scores.masked_fill(~valid_windows.unsqueeze(1), -torch.inf).softmax(dim=-1)
                    context = torch.bmm(attention, context)
                else:
                    if multi:
                        context = context.sum(dim=1) / (lengths > 0).sum(dim=1)
                    context = context.unsqueeze(1).expand_as(queries)
            else:
                scores = torch.bmm(queries.to(read_dtype), values.transpose(1, 2)) / math.sqrt(h.shape[-1])
                attention = scores.masked_fill(~window_mask.unsqueeze(1), -torch.inf).softmax(dim=-1)
                context = torch.bmm(attention, values)

        context = context.reshape_as(q).to(q.dtype)
        token_features = torch.cat((q, context, q * context), dim=-1).masked_fill(~valid_tokens, 0)
        sums = token_features.sum(dim=2, dtype=read_dtype)
        segment_features = sums / token_mask.sum(dim=2).clamp_min(1).unsqueeze(-1)
        features = torch.cat((segment_features.flatten(1), raw.to(read_dtype).unsqueeze(-1)), dim=1)
        return self.head(features.to(self.head[0].weight.dtype)).squeeze(-1)
