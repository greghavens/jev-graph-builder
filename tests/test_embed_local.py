"""The local embedder finishes on the CPU when another process has filled the GPU."""

import asyncio

import numpy as np
import pytest

from jev_graph_builder.embed.local import SentenceTransformersEmbedder


class _Model:
    def __init__(self, device: str) -> None:
        self.device = device

    def to(self, device: str) -> None:
        self.device = device

    def encode(self, texts, **_kw):
        if self.device != "cpu":
            raise RuntimeError("CUDA out of memory. Tried to allocate 192.00 MiB")
        return [np.ones(3) for _ in texts]


def _embedder(device: str) -> SentenceTransformersEmbedder:
    e = SentenceTransformersEmbedder.__new__(SentenceTransformersEmbedder)
    e._model, e.batch_size, e.normalize = _Model(device), 8, True
    return e


def test_gpu_out_of_memory_falls_back_to_cpu() -> None:
    e = _embedder("cuda:0")
    assert asyncio.run(e.embed(["a", "b"])) == [[1.0, 1.0, 1.0]] * 2
    assert e._model.device == "cpu"


def test_out_of_memory_on_cpu_still_raises() -> None:
    e = _embedder("cpu")
    e._model.encode = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("out of memory"))
    with pytest.raises(RuntimeError):
        asyncio.run(e.embed(["a"]))
