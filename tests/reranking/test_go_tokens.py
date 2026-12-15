"""MF09 cache rejection tests with a small on-disk token bank fixture."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.reranking.go_tokens import _open_bank
from src.reranking.protocol import _digest


class TokenCacheTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.ids = (10, 20)
        self.identity = {"segment_max_length": 2, "encoder_revision": "fixture"}
        shape = (2, 2, 2)
        self.embeddings = self.directory / "embeddings.npy"
        tokens = self.directory / "tokens.npz"
        np.save(self.embeddings, np.ones((*shape, 2), dtype=np.float32), allow_pickle=False)
        np.savez(tokens, input_ids=np.ones(shape, dtype=np.int64), attention_mask=np.ones(shape, dtype=bool),
                 special_tokens_mask=np.zeros(shape, dtype=bool), segment_present=np.ones(shape[:2], dtype=bool))
        manifest = {"identity": self.identity, "go_ids": self.ids, "go_id_to_row": {"10": 0, "20": 1},
                    "audit": {"shape": [*shape, 2]},
                    "files": {path.name: _digest(path) for path in (self.embeddings, tokens)}}
        (self.directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        self.assertTrue(_open_bank(self.directory, self.identity, self.ids, verify=True).cache_hit)

    def test_incompatible_encoder_identity_is_rejected(self):
        different = {**self.identity, "encoder_revision": "other"}
        with self.assertRaisesRegex(ValueError, "Incompatible GO token bank"):
            _open_bank(self.directory, different, self.ids, verify=True)

    def test_modified_embedding_payload_is_rejected(self):
        with self.embeddings.open("ab") as handle:
            handle.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "GO token cache file SHA256 mismatch"):
            _open_bank(self.directory, self.identity, self.ids, verify=True)
