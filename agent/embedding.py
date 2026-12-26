"""Query embeddings. Must be the same model that built city_tradition_chunks (notebook 03).

Notebook 03 uses sentence-transformers. That needs PyTorch, which was too big to install in a Databricks App, so queries run
the ONNX export published in the same model repository with ONNX Runtime: same weights, mean pooling over the tokens,
then L2 normalisation. Notebook 05 checks the two agree on stored passages."""
from functools import lru_cache

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # 384 dimensions
MAX_TOKENS = 256  # the model's sequence limit in sentence-transformers


@lru_cache(maxsize=1)
def _model():
    import onnxruntime
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(hf_hub_download(MODEL_NAME, "tokenizer.json"))
    tokenizer.enable_truncation(max_length=MAX_TOKENS)
    tokenizer.no_padding()
    session = onnxruntime.InferenceSession(hf_hub_download(MODEL_NAME, "onnx/model.onnx"),
                                           providers=["CPUExecutionProvider"])
    return tokenizer, session


def embed(text):
    """Normalised 384-dim vector as a list of floats. The model loads once per process."""
    tokenizer, session = _model()
    enc = tokenizer.encode(text)
    ids = np.array([enc.ids], dtype=np.int64)
    mask = np.array([enc.attention_mask], dtype=np.int64)
    feeds = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
    wanted = {i.name for i in session.get_inputs()}
    hidden = session.run(None, {k: v for k, v in feeds.items() if k in wanted})[0]  # (1, tokens, 384)
    weights = mask[..., None].astype(np.float32)
    pooled = (hidden * weights).sum(axis=1) / np.clip(weights.sum(axis=1), 1e-9, None)
    pooled /= np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None)
    return pooled[0].tolist()
