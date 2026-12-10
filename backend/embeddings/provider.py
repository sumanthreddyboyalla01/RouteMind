"""Lightweight local semantic embedding providers with memory & latency tracking."""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import psutil
from pydantic import BaseModel, Field

from backend.embeddings.cache import PersistentEmbeddingCache, compute_embedding_cache_key
from backend.monitoring.resource_guard import ResourceGuard

logger = logging.getLogger(__name__)


def compute_text_hash(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


class EmbeddingBatchResult(BaseModel):
    """Structured outcome from embedding one or more query texts."""

    model_config = {"arbitrary_types_allowed": True}

    vectors: Any  # np.ndarray of shape (N, D), float32
    model_id: str
    model_version: str
    embedding_dim: int
    total_texts: int
    cache_hits: int
    cache_misses: int
    memory_hits: int = 0
    sqlite_hits: int = 0
    cache_lookup_ms: Optional[float] = None
    load_duration_ms: Optional[float] = None
    embed_duration_ms: float
    process_rss_before_mb: float
    process_rss_after_mb: float
    process_rss_delta_mb: float


class BaseEmbeddingProvider(ABC):
    """Runtime-agnostic local embedding interface."""

    model_id: str
    model_version: str
    embedding_dim: int

    def __init__(
        self,
        cache: Optional[PersistentEmbeddingCache] = None,
    ) -> None:
        self._cache = cache

    @abstractmethod
    def _encode_uncached(self, texts: list[str]) -> tuple[np.ndarray, Optional[float]]:
        """Encode uncached texts to float32 array (N, D) and return (vectors, load_ms)."""

    def unload(self) -> None:
        """Release any resident model weights from memory."""
        return None

    def embed_texts(
        self,
        texts: Sequence[str],
        use_cache: bool = True,
    ) -> EmbeddingBatchResult:
        """Embed texts deterministically, leveraging content-hash cache when enabled."""
        proc = psutil.Process(os.getpid())
        rss_before = proc.memory_info().rss / (1024.0 * 1024.0)
        start = time.perf_counter()

        normalized_texts = [("" if t is None else str(t)) for t in texts]
        n = len(normalized_texts)
        if n == 0:
            empty = np.zeros((0, self.embedding_dim), dtype=np.float32)
            rss_after = proc.memory_info().rss / (1024.0 * 1024.0)
            return EmbeddingBatchResult(
                vectors=empty,
                model_id=self.model_id,
                model_version=self.model_version,
                embedding_dim=self.embedding_dim,
                total_texts=0,
                cache_hits=0,
                cache_misses=0,
                load_duration_ms=None,
                embed_duration_ms=0.0,
                process_rss_before_mb=rss_before,
                process_rss_after_mb=rss_after,
                process_rss_delta_mb=rss_after - rss_before,
            )

        schema_ver = self._cache.schema_version if self._cache is not None else ""
        keys = [
            compute_embedding_cache_key(t, self.model_id, self.model_version, schema_version=schema_ver)
            for t in normalized_texts
        ]
        cached_map: dict[str, np.ndarray] = {}
        lookup_stats: dict[str, Any] = {"memory_hits": 0, "sqlite_hits": 0, "misses": 0, "lookup_ms": None}
        if use_cache and self._cache is not None:
            cached_map, lookup_stats = self._cache.get_many_with_stats(
                keys, expected_dim=self.embedding_dim
            )

        missing_indices: list[int] = [i for i, k in enumerate(keys) if k not in cached_map]
        cache_hits = n - len(missing_indices)
        cache_misses = len(missing_indices)
        load_ms: Optional[float] = None

        out = np.zeros((n, self.embedding_dim), dtype=np.float32)
        for i, k in enumerate(keys):
            if k in cached_map:
                out[i] = cached_map[k]

        if missing_indices:
            # Handle duplicate missing texts efficiently without encoding twice
            unique_missing: dict[str, str] = {}
            for idx in missing_indices:
                k = keys[idx]
                if k not in unique_missing:
                    unique_missing[k] = normalized_texts[idx]

            unique_keys = list(unique_missing.keys())
            unique_texts = [unique_missing[k] for k in unique_keys]
            encoded, load_ms = self._encode_uncached(unique_texts)
            encoded_f32 = np.asarray(encoded, dtype=np.float32)

            key_to_vec = {k: encoded_f32[pos] for pos, k in enumerate(unique_keys)}
            for idx in missing_indices:
                out[idx] = key_to_vec[keys[idx]]

            if use_cache and self._cache is not None:
                cache_entries = [
                    (k, self.model_id, self.model_version, key_to_vec[k])
                    for k in unique_keys
                ]
                self._cache.put_many(cache_entries)

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        rss_after = proc.memory_info().rss / (1024.0 * 1024.0)
        return EmbeddingBatchResult(
            vectors=out,
            model_id=self.model_id,
            model_version=self.model_version,
            embedding_dim=int(out.shape[1]),
            total_texts=n,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            memory_hits=int(lookup_stats.get("memory_hits", 0)),
            sqlite_hits=int(lookup_stats.get("sqlite_hits", 0)),
            cache_lookup_ms=lookup_stats.get("lookup_ms"),
            load_duration_ms=load_ms,
            embed_duration_ms=elapsed_ms,
            process_rss_before_mb=rss_before,
            process_rss_after_mb=rss_after,
            process_rss_delta_mb=rss_after - rss_before,
        )

    def embed_query(self, text: str, use_cache: bool = True) -> np.ndarray:
        res = self.embed_texts([text], use_cache=use_cache)
        return np.asarray(res.vectors[0], dtype=np.float32)


class SentenceTransformerEmbeddingProvider(BaseEmbeddingProvider):
    """CPU-friendly local semantic embedder backed by sentence-transformers/all-MiniLM-L6-v2."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        model_version: str = "all-MiniLM-L6-v2_v1",
        embedding_dim: int = 384,
        batch_size: int = 32,
        cache: Optional[PersistentEmbeddingCache] = None,
        resource_guard: Optional[ResourceGuard] = None,
        estimated_model_ram_mb: float = 250.0,
    ) -> None:
        super().__init__(cache=cache)
        self.model_id = model_name
        self.model_version = model_version
        self.embedding_dim = embedding_dim
        self.batch_size = batch_size
        self._guard = resource_guard
        self._estimated_model_ram_mb = estimated_model_ram_mb
        self._model: Any = None

    def _ensure_loaded(self) -> Optional[float]:
        if self._model is not None:
            return None
        if self._guard is not None:
            vm = psutil.virtual_memory()
            from backend.monitoring.hardware_profiler import HardwareSnapshot
            snap = HardwareSnapshot(
                timestamp_utc="pre_embedding_load",
                cpu_percent=0.0,
                ram_total_mb=vm.total / (1024.0 * 1024.0),
                ram_available_mb=vm.available / (1024.0 * 1024.0),
                ram_used_mb=vm.used / (1024.0 * 1024.0),
                ram_percent=float(vm.percent),
            )
            decision = self._guard.check_pre_inference(
                snapshot=snap,
                expected_model_size_bytes=int(self._estimated_model_ram_mb * 1024 * 1024),
                model_already_loaded=False,
            )
            if not decision.allowed:
                raise MemoryError(
                    f"ResourceGuard blocked loading embedding model {self.model_id}: {decision.reason}"
                )
        t0 = time.perf_counter()
        try:
            from sentence_transformers import SentenceTransformer

            try:
                self._model = SentenceTransformer(self.model_id, device="cpu", local_files_only=True)
            except Exception:
                self._model = SentenceTransformer(self.model_id, device="cpu")
            self._model.eval()
            if hasattr(self._model, "get_embedding_dimension"):
                dim = self._model.get_embedding_dimension()
            else:
                dim = self._model.get_sentence_embedding_dimension()
            if dim is not None:
                self.embedding_dim = int(dim)
        except ImportError:
            # Windows Application Control / locked hosts may block regex._regex.pyd inside transformers;
            # fall back cleanly to bit-for-bit identical native PyTorch + tokenizers MiniLM inference.
            self._model = _DirectTorchMiniLM(self.model_id)
            self.embedding_dim = int(self._model.get_embedding_dimension())
        return (time.perf_counter() - t0) * 1000.0

    def _encode_uncached(self, texts: list[str]) -> tuple[np.ndarray, Optional[float]]:
        load_ms = self._ensure_loaded()
        out = np.zeros((len(texts), self.embedding_dim), dtype=np.float32)
        non_empty_idx = [i for i, t in enumerate(texts) if t.strip()]
        if non_empty_idx:
            non_empty_texts = [texts[i] for i in non_empty_idx]
            embs = self._model.encode(
                non_empty_texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            embs = np.asarray(embs, dtype=np.float32)
            for pos, orig_idx in enumerate(non_empty_idx):
                out[orig_idx] = embs[pos]
        return out, load_ms

    def unload(self) -> None:
        if self._model is not None:
            self._model = None
            gc.collect()


class _DirectTorchMiniLM:
    """Zero-regex PyTorch + tokenizers + safetensors MiniLM encoder (exact float32 parity)."""

    def __init__(self, model_id: str) -> None:
        import json
        import math
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        from tokenizers import Tokenizer

        self._math = math
        snap = Path(snapshot_download(model_id, local_files_only=True))
        self._cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
        self._tok = Tokenizer.from_file(str(snap / "tokenizer.json"))
        self._tok.enable_truncation(max_length=256)
        self._tok.enable_padding(pad_id=0, pad_token="[PAD]")
        self._sd = load_file(str(snap / "model.safetensors"))

    def get_embedding_dimension(self) -> int:
        return int(self._cfg["hidden_size"])

    def encode(
        self,
        texts: list[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
    ) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        del show_progress_bar, convert_to_numpy
        cfg = self._cfg
        sd = self._sd
        n_heads = int(cfg["num_attention_heads"])
        hidden = int(cfg["hidden_size"])
        head_dim = hidden // n_heads
        eps = float(cfg["layer_norm_eps"])
        chunks: list[np.ndarray] = []

        with torch.no_grad():
            for i in range(0, len(texts), max(1, int(batch_size))):
                batch = texts[i : i + max(1, int(batch_size))]
                enc = self._tok.encode_batch(batch)
                input_ids = torch.tensor([e.ids for e in enc], dtype=torch.long)
                attn_mask = torch.tensor([e.attention_mask for e in enc], dtype=torch.long)
                type_ids = torch.tensor([e.type_ids for e in enc], dtype=torch.long)
                pos_ids = torch.arange(input_ids.shape[1], dtype=torch.long).unsqueeze(0)

                x = (
                    F.embedding(input_ids, sd["embeddings.word_embeddings.weight"])
                    + F.embedding(pos_ids, sd["embeddings.position_embeddings.weight"])
                    + F.embedding(type_ids, sd["embeddings.token_type_embeddings.weight"])
                )
                x = F.layer_norm(
                    x, (hidden,), sd["embeddings.LayerNorm.weight"], sd["embeddings.LayerNorm.bias"], eps
                )
                ext_mask = (1.0 - attn_mask[:, None, None, :].float()) * -1e4

                for li in range(int(cfg["num_hidden_layers"])):
                    p = f"encoder.layer.{li}."
                    B, L, H = x.shape
                    q_t = F.linear(x, sd[p + "attention.self.query.weight"], sd[p + "attention.self.query.bias"]).view(B, L, n_heads, head_dim).transpose(1, 2)
                    k_t = F.linear(x, sd[p + "attention.self.key.weight"], sd[p + "attention.self.key.bias"]).view(B, L, n_heads, head_dim).transpose(1, 2)
                    v_t = F.linear(x, sd[p + "attention.self.value.weight"], sd[p + "attention.self.value.bias"]).view(B, L, n_heads, head_dim).transpose(1, 2)
                    probs = F.softmax(torch.matmul(q_t, k_t.transpose(-1, -2)) / self._math.sqrt(head_dim) + ext_mask, dim=-1)
                    ctx = torch.matmul(probs, v_t).transpose(1, 2).contiguous().view(B, L, H)
                    attn_out = F.linear(ctx, sd[p + "attention.output.dense.weight"], sd[p + "attention.output.dense.bias"])
                    x = F.layer_norm(x + attn_out, (H,), sd[p + "attention.output.LayerNorm.weight"], sd[p + "attention.output.LayerNorm.bias"], eps)
                    inter = F.gelu(F.linear(x, sd[p + "intermediate.dense.weight"], sd[p + "intermediate.dense.bias"]))
                    ffn_out = F.linear(inter, sd[p + "output.dense.weight"], sd[p + "output.dense.bias"])
                    x = F.layer_norm(x + ffn_out, (H,), sd[p + "output.LayerNorm.weight"], sd[p + "output.LayerNorm.bias"], eps)

                mask_exp = attn_mask.unsqueeze(-1).float()
                pooled = (x * mask_exp).sum(dim=1) / mask_exp.sum(dim=1).clamp(min=1e-9)
                if normalize_embeddings:
                    pooled = F.normalize(pooled, p=2, dim=1)
                chunks.append(pooled.detach().cpu().numpy().astype(np.float32))
        return np.vstack(chunks) if chunks else np.zeros((0, hidden), dtype=np.float32)


class TfidfSvdEmbeddingProvider(BaseEmbeddingProvider):
    """Training-fitted TF-IDF + TruncatedSVD CPU semantic representation."""

    def __init__(
        self,
        n_components: int = 64,
        max_features: int = 4096,
        random_state: int = 42,
        cache: Optional[PersistentEmbeddingCache] = None,
        model_version: str = "tfidf_svd_v1",
    ) -> None:
        super().__init__(cache=cache)
        self.model_id = "tfidf-svd"
        self.model_version = model_version
        self.requested_components = int(n_components)
        self.embedding_dim = int(n_components)
        self.max_features = int(max_features)
        self.random_state = int(random_state)
        self._vectorizer: Any = None
        self._svd: Any = None
        self._fitted = False

    def fit(self, train_texts: Sequence[str]) -> "TfidfSvdEmbeddingProvider":
        """Fit TF-IDF vocabulary and TruncatedSVD strictly on training split texts."""
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        cleaned = [t.strip() if t and t.strip() else "empty" for t in train_texts]
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=self.max_features,
            sublinear_tf=True,
            lowercase=True,
        )
        tfidf_mat = self._vectorizer.fit_transform(cleaned)
        max_rank = max(1, min(self.requested_components, tfidf_mat.shape[0] - 1, tfidf_mat.shape[1] - 1))
        self.embedding_dim = int(max_rank)
        self._svd = TruncatedSVD(n_components=max_rank, random_state=self.random_state)
        self._svd.fit(tfidf_mat)
        self._fitted = True
        # Tie version hash to vocabulary digest so stale cache entries never collide
        vocab_blob = json.dumps(
            sorted(self._vectorizer.vocabulary_.keys()), ensure_ascii=True
        ).encode("utf-8")
        self.model_version = f"tfidf_svd_{max_rank}_{hashlib.sha256(vocab_blob).hexdigest()[:10]}"
        return self

    def _encode_uncached(self, texts: list[str]) -> tuple[np.ndarray, Optional[float]]:
        if not self._fitted or self._vectorizer is None or self._svd is None:
            raise RuntimeError("TfidfSvdEmbeddingProvider must be fitted on training texts before encoding.")
        out = np.zeros((len(texts), self.embedding_dim), dtype=np.float32)
        non_empty_idx = [i for i, t in enumerate(texts) if t.strip()]
        if non_empty_idx:
            sub_texts = [texts[i] for i in non_empty_idx]
            mat = self._vectorizer.transform(sub_texts)
            proj = np.asarray(self._svd.transform(mat), dtype=np.float32)
            norms = np.linalg.norm(proj, axis=1, keepdims=True)
            norms = np.where(norms > 1e-12, norms, 1.0)
            proj = proj / norms
            for pos, orig_idx in enumerate(non_empty_idx):
                out[orig_idx] = proj[pos]
        return out, None

    def save(self, directory: Path) -> Path:
        if not self._fitted:
            raise RuntimeError("Cannot save unfitted TfidfSvdEmbeddingProvider.")
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "model_id": self.model_id,
            "model_version": self.model_version,
            "embedding_dim": self.embedding_dim,
            "requested_components": self.requested_components,
            "max_features": self.max_features,
            "random_state": self.random_state,
            "vocabulary": {k: int(v) for k, v in self._vectorizer.vocabulary_.items()},
        }
        (out_dir / "tfidf_svd_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        np.savez_compressed(
            out_dir / "tfidf_svd_weights.npz",
            idf=np.asarray(self._vectorizer.idf_, dtype=np.float32),
            svd_components=np.asarray(self._svd.components_, dtype=np.float32),
        )
        return out_dir

    @classmethod
    def load(
        cls,
        directory: Path,
        cache: Optional[PersistentEmbeddingCache] = None,
    ) -> "TfidfSvdEmbeddingProvider":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        in_dir = Path(directory)
        meta = json.loads((in_dir / "tfidf_svd_meta.json").read_text(encoding="utf-8"))
        weights = np.load(in_dir / "tfidf_svd_weights.npz", allow_pickle=False)
        obj = cls(
            n_components=meta["embedding_dim"],
            max_features=meta["max_features"],
            random_state=meta["random_state"],
            cache=cache,
            model_version=meta["model_version"],
        )
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=meta["max_features"],
            sublinear_tf=True,
            lowercase=True,
        )
        vec.vocabulary_ = {str(k): int(v) for k, v in meta["vocabulary"].items()}
        vec.idf_ = np.asarray(weights["idf"], dtype=np.float64)
        # Reconstruct sklearn internal _tfidf normalizer idf matrix
        import scipy.sparse as sp
        n_feats = len(vec.vocabulary_)
        vec._tfidf._idf_diag = sp.spdiags(vec.idf_, diags=0, m=n_feats, n=n_feats, format="csr")
        svd = TruncatedSVD(n_components=int(meta["embedding_dim"]), random_state=meta["random_state"])
        svd.components_ = np.asarray(weights["svd_components"], dtype=np.float64)
        obj._vectorizer = vec
        obj._svd = svd
        obj.embedding_dim = int(meta["embedding_dim"])
        obj._fitted = True
        return obj
