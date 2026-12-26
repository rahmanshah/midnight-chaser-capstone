"""agent/embedding.py pooling and normalisation with a stand-in model (the real weights are checked by notebook 05)."""
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from agent import embedding  # noqa: E402


def test_mean_pooling_ignores_padding_and_normalises(monkeypatch):
    class Tokenizer:
        def encode(self, text):
            return SimpleNamespace(ids=[1, 2, 3], attention_mask=[1, 1, 0])

    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name="input_ids"), SimpleNamespace(name="attention_mask")]

        def run(self, outputs, feeds):
            assert set(feeds) == {"input_ids", "attention_mask"}  # only what the model declares
            return [np.array([[[1.0, 0.0], [0.0, 1.0], [100.0, 100.0]]], dtype=np.float32)]

    monkeypatch.setattr(embedding, "_model", lambda: (Tokenizer(), Session()))
    assert embedding.embed("hello") == pytest.approx([2 ** -0.5, 2 ** -0.5])
