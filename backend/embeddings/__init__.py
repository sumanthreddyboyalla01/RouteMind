"""Local semantic embedding providers and persistent content-hash caching."""

from backend.embeddings.cache import PersistentEmbeddingCache
from backend.embeddings.provider import (
    BaseEmbeddingProvider,
    EmbeddingBatchResult,
    SentenceTransformerEmbeddingProvider,
    TfidfSvdEmbeddingProvider,
    compute_text_hash,
)

__all__ = [
    "BaseEmbeddingProvider",
    "EmbeddingBatchResult",
    "PersistentEmbeddingCache",
    "SentenceTransformerEmbeddingProvider",
    "TfidfSvdEmbeddingProvider",
    "compute_text_hash",
]
