"""Keep frozen GO tokens and deduplicated candidate windows on the reranker device."""

from __future__ import annotations

from collections.abc import Iterator

import torch

from src.reranking.dataset import CandidateBatch, CandidateChunk, ModelInputs, PairMetadata, gather_windows
from src.reranking.go_tokens import GoTokenBank
from src.reranking.protocol import _require


class DeviceTokenBank:
    """One exact copy of the input token bank per active reranker device."""

    def __init__(self, bank: GoTokenBank, device: torch.device) -> None:
        self.source = bank
        source = bank._embeddings
        self.embeddings = torch.empty(source.shape, dtype=torch.float32, device=device)
        # Bound the writable host buffer even when the source is a read-only memmap.
        rows_per_copy = max(1, (64 << 20) // source[0].nbytes)
        for start in range(0, len(source), rows_per_copy):
            rows = slice(start, start + rows_per_copy)
            self.embeddings[rows].copy_(torch.from_numpy(source[rows].copy()))
        tokens = bank._tokens
        mask = tokens["attention_mask"] & ~tokens["special_tokens_mask"] & tokens["segment_present"][..., None]
        self.mask = torch.from_numpy(mask).to(device)
        self.present = torch.from_numpy(tokens["segment_present"]).to(device)
        self.device = self.embeddings.device

    def iter_chunks(self, batch: CandidateBatch) -> Iterator[CandidateChunk]:
        """Upload one packed batch, then gather the original contiguous chunks on device."""
        _require(self.source.directory == batch.token_bank_path, "Batch and GO token bank identities differ")
        _require(bool(batch.window_masks.any(dim=1).all()), "Every candidate window must contain at least one valid residue")
        if batch.window_indices.ndim == 2:
            _require(bool((batch.window_indices >= 0).any(dim=1).all()),
                     "Every candidate must contain at least one valid residue window")
        try:
            token_rows = [self.source._rows[go] for go in batch.pairs.go_ids.tolist()]
        except KeyError as error:
            raise KeyError(f"GO:{error.args[0]:07d} is absent from the token bank") from error
        device = self.device
        token_indices = torch.tensor(token_rows, dtype=torch.long).to(device, non_blocking=True)
        window_bank = batch.window_bank.to(device, non_blocking=True)
        window_masks = batch.window_masks.to(device, non_blocking=True)
        window_indices = batch.window_indices.to(device, non_blocking=True)
        raw = batch.raw_scores.to(device, non_blocking=True)
        pairs = batch.pairs
        for start in range(0, len(token_rows), batch.chunk_size):
            rows = slice(start, start + batch.chunk_size)
            windows, tokens = window_indices[rows], token_indices[rows]
            residue, residue_mask = gather_windows(window_bank, window_masks, windows)
            yield CandidateChunk(ModelInputs(
                residue, residue_mask,
                self.embeddings.index_select(0, tokens), self.mask.index_select(0, tokens),
                self.present.index_select(0, tokens), raw[rows],
            ), PairMetadata(pairs.protein_indices[rows], pairs.go_ids[rows], pairs.ranks[rows], pairs.labels[rows]))


def stage_cuda_tokens(bank: GoTokenBank, device: torch.device) -> DeviceTokenBank | None:
    """Keep the streaming path available on devices with limited free memory."""
    if device.type != "cuda":
        return None
    free_bytes, _ = torch.cuda.mem_get_info(device)
    # Allow at least as much free space for model activations and the allocator.
    size = bank._embeddings.nbytes + bank._tokens["attention_mask"].nbytes + bank._tokens["segment_present"].nbytes
    if size > free_bytes // 2:
        print(f"[MF CUDA] {device}: insufficient headroom for resident GO tokens; streaming from CPU", flush=True)
        return None
    staged = DeviceTokenBank(bank, device)
    print(f"[MF CUDA] {staged.device}: {len(bank.go_ids)} GO terms resident ({size / (1 << 30):.2f} GiB)", flush=True)
    return staged
