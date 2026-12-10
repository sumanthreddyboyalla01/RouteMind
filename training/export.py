"""Portable router export (NumPy, PyTorch, optional ONNX, preprocessor, checksums)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from backend.embeddings.provider import BaseEmbeddingProvider, TfidfSvdEmbeddingProvider
from backend.features.extractor import CandidateModelMetadata
from backend.features.preprocessing import FeaturePreprocessor
from backend.routing.calibration import TemperatureScaler
from backend.routing.policy import RoutingPolicyConfig
from training.model import MultiTaskRouterNet


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            h.update(chunk)
    return h.hexdigest()


def export_router_bundle(
    export_dir: Path,
    model: MultiTaskRouterNet,
    preprocessor: FeaturePreprocessor,
    embedding_provider: BaseEmbeddingProvider,
    scaler: TemperatureScaler,
    policy_config: RoutingPolicyConfig,
    candidate_catalog: dict[str, CandidateModelMetadata],
    training_metadata: dict[str, Any],
    dataset_version: str,
    export_onnx: bool = True,
) -> dict[str, Any]:
    """Export all router weights, schemas, scalers, configs, and checksums to export_dir."""
    out = Path(export_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Portable NumPy weights (zero-PyTorch inference!)
    np_weights = model.export_numpy_weights()
    npz_path = out / "router_weights.npz"
    np.savez_compressed(npz_path, **np_weights)

    # 2. Native PyTorch state dict checkpoint
    pt_path = out / "router_weights.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_config": model.config,
            "param_counts": model.count_parameters(),
        },
        pt_path,
    )

    # 3. Optional ONNX export when supported
    onnx_exported = False
    onnx_error: Optional[str] = None
    onnx_path = out / "router.onnx"
    if export_onnx:
        try:
            model_cpu = model.eval()
            dummy = torch.zeros((1, int(model.config["input_dim"])), dtype=torch.float32)
            torch.onnx.export(
                model_cpu,
                dummy,
                str(onnx_path),
                input_names=["features"],
                output_names=["quality_logit", "log_latency", "memory_mb"],
                dynamic_axes={"features": {0: "batch"}, "quality_logit": {0: "batch"}, "log_latency": {0: "batch"}, "memory_mb": {0: "batch"}},
                opset_version=17,
            )
            onnx_exported = onnx_path.exists()
        except Exception as exc:  # pragma: no cover - optional export fallback
            onnx_error = str(exc)

    # 4. Configuration, preprocessor, calibration, policy, catalog
    (out / "model_config.json").write_text(json.dumps(model.config, indent=2), encoding="utf-8")
    preprocessor.save(out / "feature_preprocessor.json")
    (out / "calibration.json").write_text(json.dumps(scaler.to_dict(), indent=2), encoding="utf-8")
    (out / "policy_config.json").write_text(policy_config.model_dump_json(indent=2), encoding="utf-8")
    (out / "candidate_catalog.json").write_text(
        json.dumps({k: v.model_dump() for k, v in candidate_catalog.items()}, indent=2),
        encoding="utf-8",
    )

    if isinstance(embedding_provider, TfidfSvdEmbeddingProvider):
        embedding_provider.save(out / "tfidf_svd")

    # 5. Compute SHA-256 checksums for all exported artifact files
    checksums: dict[str, str] = {}
    for file_path in sorted(out.rglob("*")):
        if file_path.is_file() and file_path.name != "metadata.json":
            rel = str(file_path.relative_to(out)).replace("\\", "/")
            checksums[rel] = _sha256_file(file_path)

    metadata = {
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": dataset_version,
        "supported_candidates": sorted(candidate_catalog.keys()),
        "embedding_provider": embedding_provider.model_id,
        "embedding_model_version": embedding_provider.model_version,
        "embedding_dim": embedding_provider.embedding_dim,
        "param_counts": model.count_parameters(),
        "onnx_exported": onnx_exported,
        "onnx_error": onnx_error,
        "training_metadata": training_metadata,
        "artifact_checksums_sha256": checksums,
    }
    meta_path = out / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
