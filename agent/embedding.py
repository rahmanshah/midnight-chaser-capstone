"""Query embeddings. Must be the same model that built city_tradition_chunks (notebook 03)."""
from functools import lru_cache

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # 384 dimensions


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


def embed(text):
    """Normalised 384-dim vector as a list of floats. The model loads once per process."""
    return _model().encode([text], normalize_embeddings=True)[0].tolist()
