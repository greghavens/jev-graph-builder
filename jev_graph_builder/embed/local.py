"""Local `sentence-transformers` embeddings (the §21 Q1 default)."""

from __future__ import annotations

import asyncio
from typing import Any


class SentenceTransformersEmbedder:
    def __init__(self, profile: dict[str, Any], device: str = "auto") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_id = profile["model_id"]
        self.batch_size = profile["batch_size"]
        self.normalize = profile["normalize"]
        self._model = SentenceTransformer(self.model_id, device=None if device == "auto" else device)
        self.dim = int(self._model.get_sentence_embedding_dimension())
        if self.dim != profile["dim"]:
            raise ValueError(f"profile says dim {profile['dim']} but {self.model_id} produces {self.dim}")
        self.max_tokens = min(profile["max_tokens"], int(self._model.max_seq_length))

    async def embed(self, texts: list[str]) -> list[list[float]]:
        def _run() -> list[list[float]]:
            try:
                vecs = self._encode(texts)
            except RuntimeError as exc:
                # A GPU another process has filled: finish on the CPU (same model, same vectors) rather than fail.
                if "out of memory" not in str(exc) or str(self._model.device) == "cpu":
                    raise
                import torch

                torch.cuda.empty_cache()
                self._model.to("cpu")
                vecs = self._encode(texts)
            return [v.tolist() for v in vecs]

        return await asyncio.to_thread(_run)

    def _encode(self, texts: list[str]):
        return self._model.encode(texts, batch_size=self.batch_size, normalize_embeddings=self.normalize, show_progress_bar=False)
