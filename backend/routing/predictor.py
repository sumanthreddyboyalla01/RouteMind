"""Standalone exported router prediction interface (no PyTorch dependency required)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from backend.embeddings.cache import PersistentEmbeddingCache
from backend.embeddings.provider import (
    BaseEmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
    TfidfSvdEmbeddingProvider,
)
from backend.features.extractor import CandidateModelMetadata, HardwareContext
from backend.features.preprocessing import FeaturePreprocessor
from backend.monitoring.hardware_profiler import HardwareSnapshot
from backend.monitoring.resource_guard import ResourceGuard
from backend.routing.live_policy import verify_router_bundle_integrity
from backend.routing.neural_router import NumpyMultiTaskMLP
from backend.routing.policy import CandidatePrediction, RoutingDecision, RoutingPolicy, RoutingPolicyConfig


class RouterPredictor:
    """Lightweight standalone router serving exported neural weights, preprocessor, and policy."""

    def __init__(
        self,
        mlp: NumpyMultiTaskMLP,
        preprocessor: FeaturePreprocessor,
        embedding_provider: BaseEmbeddingProvider,
        candidate_catalog: dict[str, CandidateModelMetadata],
        policy_config: RoutingPolicyConfig,
        metadata: dict[str, Any],
    ) -> None:
        self.mlp = mlp
        self.preprocessor = preprocessor
        self.embedding_provider = embedding_provider
        self.candidate_catalog = candidate_catalog
        self.policy = RoutingPolicy(policy_config)
        self.metadata = metadata

    @classmethod
    def load(
        cls,
        model_dir: Path,
        embedding_cache_path: Optional[Path] = None,
        verify_integrity: bool = False,
        resource_guard: Optional[ResourceGuard] = None,
        memory_cache_entries: int = 512,
    ) -> "RouterPredictor":
        """Load exported router artifacts cleanly from models/router/<version>."""
        m_dir = Path(model_dir)
        if verify_integrity:
            integrity = verify_router_bundle_integrity(m_dir)
            if not integrity["valid"]:
                raise ValueError(
                    f"Router artifact integrity verification failed for {m_dir}: "
                    f"{integrity['mismatched_files']}"
                )

        meta = json.loads((m_dir / "metadata.json").read_text(encoding="utf-8"))
        preprocessor = FeaturePreprocessor.load(m_dir / "feature_preprocessor.json")
        policy_cfg = RoutingPolicyConfig.model_validate(
            json.loads((m_dir / "policy_config.json").read_text(encoding="utf-8"))
        )
        cal_path = m_dir / "calibration.json"
        mlp = NumpyMultiTaskMLP.load(
            weights_npz=m_dir / "router_weights.npz",
            config_json=m_dir / "model_config.json",
            calibration_json=cal_path if cal_path.exists() else None,
        )
        cat_raw = json.loads((m_dir / "candidate_catalog.json").read_text(encoding="utf-8"))
        catalog = {
            k: CandidateModelMetadata.model_validate(v) for k, v in cat_raw.items()
        }

        cache = (
            PersistentEmbeddingCache(
                embedding_cache_path,
                memory_max_entries=memory_cache_entries,
                schema_version=preprocessor.schema.schema_version,
            )
            if embedding_cache_path
            else None
        )
        emb_kind = meta.get("embedding_provider", "tfidf-svd")
        if emb_kind == "sentence-transformers/all-MiniLM-L6-v2":
            emb_provider: BaseEmbeddingProvider = SentenceTransformerEmbeddingProvider(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_version=meta.get("embedding_model_version", "all-MiniLM-L6-v2_v1"),
                embedding_dim=int(meta.get("embedding_dim", 384)),
                cache=cache,
                resource_guard=resource_guard,
            )
        else:
            emb_provider = TfidfSvdEmbeddingProvider.load(
                m_dir / "tfidf_svd", cache=cache
            )

        if emb_provider.embedding_dim != preprocessor.schema.embedding_dim:
            raise ValueError(
                f"Incompatible embedding dimension: provider has {emb_provider.embedding_dim}, "
                f"router preprocessor expects {preprocessor.schema.embedding_dim}."
            )

        return cls(
            mlp=mlp,
            preprocessor=preprocessor,
            embedding_provider=emb_provider,
            candidate_catalog=catalog,
            policy_config=policy_cfg,
            metadata=meta,
        )

    def _coerce_hardware_context(
        self, hardware_state: HardwareContext | HardwareSnapshot | dict[str, Any]
    ) -> HardwareContext:
        if isinstance(hardware_state, HardwareContext):
            return hardware_state
        if isinstance(hardware_state, HardwareSnapshot):
            return HardwareContext.from_snapshot(hardware_state)
        return HardwareContext.model_validate(hardware_state)

    def score_candidates(
        self,
        query: str,
        hardware_state: HardwareContext | HardwareSnapshot | dict[str, Any],
        candidates: Optional[Sequence[str]] = None,
        use_embedding_cache: bool = True,
    ) -> tuple[list[CandidatePrediction], dict[str, Any]]:
        """Score candidate pool with exported Multi-Task MLP and return telemetry stats."""
        t0 = time.perf_counter()
        hw_ctx = self._coerce_hardware_context(hardware_state)
        cand_ids = list(candidates) if candidates is not None else sorted(self.candidate_catalog.keys())
        unknown = [c for c in cand_ids if c not in self.candidate_catalog]
        if unknown:
            raise ValueError(f"Unsupported candidate model(s) requested: {unknown}")

        emb_stats: dict[str, Any] = {
            "cache_status": "not_used",
            "embedding_duration_ms": 0.0,
            "embedding_memory_delta_mb": 0.0,
            "cache_lookup_ms": None,
        }
        if "semantic" in self.preprocessor.schema.active_groups:
            if self.embedding_provider.embedding_dim != self.preprocessor.schema.embedding_dim:
                raise ValueError(
                    f"Refusing incompatible embedding dim {self.embedding_provider.embedding_dim} "
                    f"(expected {self.preprocessor.schema.embedding_dim})."
                )
            batch = self.embedding_provider.embed_texts([query], use_cache=use_embedding_cache)
            emb_vec = np.asarray(batch.vectors[0], dtype=np.float32)
            if emb_vec.shape[0] != self.preprocessor.schema.embedding_dim:
                raise ValueError(
                    f"Encoded vector dim mismatch: {emb_vec.shape[0]} != {self.preprocessor.schema.embedding_dim}"
                )
            if batch.memory_hits > 0:
                c_stat = "memory_hit"
            elif batch.sqlite_hits > 0:
                c_stat = "sqlite_hit"
            else:
                c_stat = "miss" if use_embedding_cache else "bypassed"
            emb_stats = {
                "cache_status": c_stat,
                "embedding_duration_ms": batch.embed_duration_ms,
                "embedding_load_ms": batch.load_duration_ms,
                "embedding_memory_delta_mb": batch.process_rss_delta_mb,
                "cache_lookup_ms": batch.cache_lookup_ms,
            }
        else:
            emb_vec = np.zeros((self.preprocessor.schema.embedding_dim,), dtype=np.float32)

        embs = np.repeat(emb_vec[None, :], len(cand_ids), axis=0)
        prompts = [query] * len(cand_ids)
        hw_list = [hw_ctx] * len(cand_ids)
        c_metas = [self.candidate_catalog[c] for c in cand_ids]

        X_raw = self.preprocessor.build_raw_matrix(prompts, embs, hw_list, c_metas)
        X_norm = self.preprocessor.transform(X_raw).X
        preds = self.mlp.predict_candidates(X_norm, cand_ids)
        emb_stats["feature_and_mlp_ms"] = (time.perf_counter() - t0) * 1000.0
        return preds, emb_stats

    def predict(
        self,
        query: str,
        hardware_state: HardwareContext | HardwareSnapshot | dict[str, Any],
        candidates: Optional[Sequence[str]] = None,
        use_embedding_cache: bool = True,
    ) -> RoutingDecision:
        """Predict candidate quality/latency/memory and return constrained routing decision."""
        t0 = time.perf_counter()
        hw_ctx = self._coerce_hardware_context(hardware_state)
        preds, _ = self.score_candidates(
            query=query,
            hardware_state=hw_ctx,
            candidates=candidates,
            use_embedding_cache=use_embedding_cache,
        )
        decision = self.policy.select(preds, hw_ctx, self.candidate_catalog)
        decision.routing_overhead_ms = (time.perf_counter() - t0) * 1000.0
        return decision
