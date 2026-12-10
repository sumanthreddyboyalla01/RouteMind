"""Step 1 security & release integrity regression tests (RM-16, RM-18, RM-22)."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api.main import create_app
from backend.inference.base import (
    BaseInferenceEngine,
    InferenceMetrics,
    InferenceRequest,
    InferenceResponse,
    ModelInfo,
    RunningModelInfo,
)
from backend.monitoring.hardware_profiler import HardwareInfo, HardwareProfiler, HardwareSnapshot
from backend.orchestration.orchestrator import InferenceOrchestrator
from backend.registry.model_registry import VERIFIED_TRAINING_DIGESTS
from backend.routing.live_policy import verify_router_bundle_integrity


class _Step1DummyEngine(BaseInferenceEngine):
    @property
    def runtime_name(self) -> str:
        return "dummy_step1"

    def health_check(self) -> bool:
        return True

    def get_runtime_version(self) -> str:
        return "0.40.21"

    def list_models(self) -> list[ModelInfo]:
        return [
            ModelInfo(
                name="qwen2.5:0.5b",
                size_bytes=400_000_000,
                parameter_size="494M",
                quantization_level="Q4_K_M",
                digest=VERIFIED_TRAINING_DIGESTS["qwen2.5:0.5b"],
            ),
            ModelInfo(
                name="qwen2.5:1.5b",
                size_bytes=980_000_000,
                parameter_size="1.5B",
                quantization_level="Q4_K_M",
                digest=VERIFIED_TRAINING_DIGESTS["qwen2.5:1.5b"],
            ),
        ]

    def get_running_models(self) -> list[RunningModelInfo]:
        return [RunningModelInfo(name="qwen2.5:0.5b")]

    def is_model_available(self, model_name: str) -> bool:
        return model_name in ("qwen2.5:0.5b", "qwen2.5:1.5b")

    def cancel_active_request(self) -> bool:
        return True

    def load_model(self, model_name: str, num_ctx: int = 2048, keep_alive: str | int = "5m") -> dict[str, str]:
        return {}

    def unload_model(self, model_name: str) -> bool:
        return True

    def generate(self, request: InferenceRequest, on_chunk=None) -> InferenceResponse:
        return InferenceResponse(
            request_id=request.request_id,
            model=request.model,
            runtime=self.runtime_name,
            runtime_version="0.40.21",
            text="4",
            done_reason="stop",
            success=True,
            metrics=InferenceMetrics(
                total_duration_ms=5.0,
                eval_duration_ms=4.0,
                eval_count=1,
                tokens_per_second=100.0,
                end_to_end_latency_ms=5.0,
            ),
        )


def _dummy_profiler() -> HardwareProfiler:
    prof = HardwareProfiler(sample_interval_ms=50.0)
    hw_info = HardwareInfo(
        os_name="Windows",
        os_version="11",
        machine="AMD64",
        cpu_model="test",
        physical_cores=10,
        logical_processors=16,
        total_ram_mb=16076.0,
        gpu_available=False,
        acceleration_info="CPU-only",
    )
    snap = HardwareSnapshot(
        timestamp_utc="2026-12-10T00:00:00Z",
        cpu_percent=10.0,
        ram_total_mb=16076.0,
        ram_available_mb=8500.0,
        ram_used_mb=7576.0,
        ram_percent=47.1,
        ollama_server_rss_mb=50.0,
        ollama_runner_rss_mb=400.0,
        process_tree_rss_mb=450.0,
        process_tree_private_mb=420.0,
    )
    prof.get_hardware_info = lambda: hw_info  # type: ignore[method-assign]
    prof.take_snapshot = lambda **kw: snap  # type: ignore[method-assign]
    return prof


def test_rm18_frozen_bundle_rejects_path_escape_and_circular_tampering(tmp_path: Path) -> None:
    dst = tmp_path / "router_v1_copy"
    shutil.copytree(Path("models/router/v1"), dst)

    # 1. Valid frozen bundle passes
    assert verify_router_bundle_integrity(dst)["valid"] is True

    # 2. Path traversal key in artifact_checksums_sha256 rejected
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    meta = json.loads((dst / "metadata.json").read_text(encoding="utf-8"))
    meta["artifact_checksums_sha256"]["../outside.json"] = hashlib.sha256(outside.read_bytes()).hexdigest()
    (dst / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    res_escape = verify_router_bundle_integrity(dst)
    assert res_escape["valid"] is False
    assert any("path_escape" in m or "trust_anchor_mismatch" in m for m in res_escape["mismatched_files"])

    # 3. Circular metadata + lock re-signing detected by trust anchor
    shutil.rmtree(dst)
    shutil.copytree(Path("models/router/v1"), dst)
    pol = json.loads((dst / "policy_config.json").read_bytes().decode("utf-8"))
    pol["min_confidence_threshold"] = 0.01
    (dst / "policy_config.json").write_text(json.dumps(pol, indent=2), encoding="utf-8")
    meta2 = json.loads((dst / "metadata.json").read_bytes().decode("utf-8"))
    meta2["artifact_checksums_sha256"]["policy_config.json"] = hashlib.sha256(
        (dst / "policy_config.json").read_bytes()
    ).hexdigest()
    (dst / "metadata.json").write_text(json.dumps(meta2, indent=2), encoding="utf-8")
    lock2 = json.loads((dst / "frozen_eval_config.json").read_bytes().decode("utf-8"))
    lock2["confidence_threshold"] = 0.01
    lock2["metadata_sha256"] = hashlib.sha256((dst / "metadata.json").read_bytes()).hexdigest()
    (dst / "frozen_eval_config.json").write_text(json.dumps(lock2, indent=2), encoding="utf-8")
    res_circ = verify_router_bundle_integrity(dst)
    assert res_circ["valid"] is False
    assert "frozen_eval_config.json:trust_anchor_mismatch" in res_circ["mismatched_files"]


def test_rm22_all_dataset_and_recorded_manifests_match_byte_hashes() -> None:
    ds_manifest = json.loads(Path("datasets/processed/dataset_manifest.json").read_bytes().decode("utf-8"))
    for rel_key, meta_entry in ds_manifest["files"].items():
        p = Path("datasets/processed") / rel_key
        assert p.exists(), f"Missing dataset file {p}"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == meta_entry["sha256"], f"Hash mismatch for {p}"

    v5 = json.loads(Path("datasets/benchmarks/adaptive_v5_manifest.json").read_bytes().decode("utf-8"))
    for key, path_str in [
        ("corpus", "datasets/benchmarks/adaptive_v5_corpus.jsonl"),
        ("dev", "datasets/benchmarks/adaptive_v5_dev.jsonl"),
        ("eval", "datasets/benchmarks/adaptive_v5_eval.jsonl"),
    ]:
        assert hashlib.sha256(Path(path_str).read_bytes()).hexdigest() == v5["sha256"][key]

    v7 = json.loads(Path("datasets/benchmarks/routemind_final_v7_manifest.json").read_bytes().decode("utf-8"))
    for key, path_str in [
        ("corpus", "datasets/benchmarks/routemind_final_v7_corpus.jsonl"),
        ("dev", "datasets/benchmarks/routemind_final_v7_dev.jsonl"),
        ("eval", "datasets/benchmarks/routemind_final_v7_eval.jsonl"),
    ]:
        assert hashlib.sha256(Path(path_str).read_bytes()).hexdigest() == v7["sha256"][key]

    rec_manifest = json.loads(
        Path("datasets/benchmarks/recorded_experiments/manifest.sha256.json").read_bytes().decode("utf-8")
    )
    assert len(rec_manifest) >= 50
    for rel_key, expected in rec_manifest.items():
        p = Path("datasets/benchmarks/recorded_experiments") / rel_key
        assert p.exists(), f"Missing recorded snapshot file {p}"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == expected, f"Hash mismatch for {p}"


def test_rm16_explicit_neural_and_lean_runtime_modes(tmp_path: Path) -> None:
    # Lean runtime explicitly skips neural weights and reports lean_heuristic cleanly
    orch_lean = InferenceOrchestrator(
        engine=_Step1DummyEngine(),
        router_dir=Path("models/router/v1"),
        telemetry_path=tmp_path / "lean_tel.jsonl",
        performance_registry_path=tmp_path / "lean_perf.json",
        exact_cache_path=tmp_path / "lean_exact.sqlite",
        semantic_cache_path=tmp_path / "lean_sem.sqlite",
        profiler=_dummy_profiler(),
        runtime_mode="lean",
    )
    try:
        assert orch_lean.predictor is None
        app = create_app(orchestrator_override=orch_lean, frontend_dist_dir=None)
        with TestClient(app) as client:
            h = client.get("/api/v1/health").json()
            assert h["runtime_mode"] == "lean"
            assert h["routing_backend_default"] == "lean_heuristic"
    finally:
        orch_lean.shutdown()

    # Neural mode fails loudly instead of silently downgrading to heuristics when bundle missing/tampered
    with pytest.raises(RuntimeError, match="Neural runtime_mode"):
        InferenceOrchestrator(
            engine=_Step1DummyEngine(),
            router_dir=tmp_path / "missing_router",
            telemetry_path=tmp_path / "neu_tel.jsonl",
            performance_registry_path=tmp_path / "neu_perf.json",
            exact_cache_path=tmp_path / "neu_exact.sqlite",
            semantic_cache_path=tmp_path / "neu_sem.sqlite",
            profiler=_dummy_profiler(),
            runtime_mode="neural",
        )


def test_rm16_recorded_experiments_routes_work_via_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.api.routes import experiments as exp_mod

    # Simulate clean clone with non-existent live results/ subdirs
    monkeypatch.setattr(exp_mod, "_REPO_ROOT", Path(".").resolve())
    orig_resolve = exp_mod._resolve_exp_dir

    def _force_archive(rel_dir: Path) -> Path:
        san = exp_mod._SANITISED_ARCHIVE_ROOT / rel_dir.name
        return san if san.exists() else orig_resolve(rel_dir)

    monkeypatch.setattr(exp_mod, "_resolve_exp_dir", _force_archive)

    orch = InferenceOrchestrator(
        engine=_Step1DummyEngine(),
        router_dir=None,
        runtime_mode="lean",
        telemetry_path=tmp_path / "t.jsonl",
        performance_registry_path=tmp_path / "p.json",
        exact_cache_path=tmp_path / "e.sqlite",
        semantic_cache_path=tmp_path / "s.sqlite",
        profiler=_dummy_profiler(),
    )
    try:
        app = create_app(orchestrator_override=orch, frontend_dist_dir=None)
        with TestClient(app) as client:
            bundle = client.get("/api/v1/experiments/demo-bundle")
            assert bundle.status_code == 200
            assert bundle.json()["phase7_final_eval"] is not None

            lst = client.get("/api/v1/experiments").json()["experiments"]
            assert all(x["available"] is True for x in lst)

            m = client.get("/api/v1/experiments/phase7_final_eval/metrics")
            assert m.status_code == 200

            p = client.get("/api/v1/experiments/phase7_final_eval/plots/01_final_accuracy_comparison.png")
            assert p.status_code == 200
    finally:
        orch.shutdown()
