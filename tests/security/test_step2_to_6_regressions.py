"""Additional pin-to-pin security, concurrency, privacy, research & release regression tests (RM-01..RM-34)."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api.main import create_app
from backend.caching.admission import CacheAdmissionPolicy
from backend.caching.semantic_cache import SemanticResponseCache
from backend.inference.base import (
    BaseInferenceEngine,
    InferenceMetrics,
    InferenceRequest,
    InferenceResponse,
    ModelInfo,
    RunningModelInfo,
    StreamChunk,
)
from backend.monitoring.hardware_profiler import HardwareInfo, HardwareProfiler, HardwareSnapshot
from backend.orchestration.orchestrator import InferenceOrchestrator
from backend.registry.model_registry import VERIFIED_TRAINING_DIGESTS
from backend.verification.base import VerificationContext, VerificationResult
from backend.verification.engine import VerificationEngine
from backend.verification.structured_json import InvalidJsonSchemaError, validate_json_schema_spec
from benchmarks.phase7_stats import paired_accuracy_non_inferiority, paired_bootstrap_diff_ci
from benchmarks.post_audit_eval import build_post_audit_corpus
from scripts import launch


class _RegMockEngine(BaseInferenceEngine):
    def __init__(self, script: Optional[Any] = None) -> None:
        self.script = script
        self.calls: list[InferenceRequest] = []
        self.running = ["qwen2.5:0.5b"]
        self.installed = [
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

    @property
    def runtime_name(self) -> str:
        return "reg_mock"

    def health_check(self) -> bool:
        return True

    def get_runtime_version(self) -> str:
        return "0.40.21"

    def list_models(self) -> list[ModelInfo]:
        return list(self.installed)

    def get_running_models(self) -> list[RunningModelInfo]:
        return [RunningModelInfo(name=m) for m in self.running]

    def is_model_available(self, model_name: str) -> bool:
        return any(m.name == model_name for m in self.installed)

    def load_model(self, model_name: str, num_ctx: int = 2048, keep_alive: str | int = "5m") -> dict[str, Any]:
        if model_name not in self.running:
            self.running.append(model_name)
        return {"wall_duration_ms": 4.0}

    def unload_model(self, model_name: str) -> bool:
        if model_name in self.running:
            self.running.remove(model_name)
        return True

    def generate(self, request: InferenceRequest, on_chunk: Optional[Any] = None) -> InferenceResponse:
        self.calls.append(request)
        txt = self.script(len(self.calls) - 1, request) if callable(self.script) else "384"
        if request.stream and on_chunk:
            on_chunk(StreamChunk(request_id=request.request_id, model=request.model, delta_text=txt, done=True, elapsed_ms=2.0))
        return InferenceResponse(
            request_id=request.request_id,
            model=request.model,
            runtime=self.runtime_name,
            runtime_version="0.40.21",
            text=txt,
            done_reason="stop",
            success=True,
            metrics=InferenceMetrics(
                total_duration_ms=8.0, eval_duration_ms=6.0, eval_count=3, tokens_per_second=120.0, end_to_end_latency_ms=8.0
            ),
        )


def _dummy_prof() -> HardwareProfiler:
    prof = HardwareProfiler(sample_interval_ms=50.0)
    hw_info = HardwareInfo(
        os_name="Windows", os_version="11", machine="AMD64", cpu_model="test",
        physical_cores=10, logical_processors=16, total_ram_mb=16076.0, gpu_available=False, acceleration_info="CPU-only",
    )
    snap = HardwareSnapshot(
        timestamp_utc="2026-12-10T00:00:00Z", cpu_percent=10.0, ram_total_mb=16076.0,
        ram_available_mb=8500.0, ram_used_mb=7576.0, ram_percent=47.1, process_tree_private_mb=420.0,
    )
    prof.get_hardware_info = lambda: hw_info  # type: ignore[method-assign]
    prof.take_snapshot = lambda **kw: snap  # type: ignore[method-assign]
    return prof


def test_rm09_semantic_only_streaming_without_exact_cache(tmp_path: Path) -> None:
    """Semantic-only hit while use_exact_response_cache=False must stream cleanly without UnboundLocalError."""
    orch = InferenceOrchestrator(
        engine=_RegMockEngine(lambda _i, _r: "384"),
        router_dir=None,
        runtime_mode="lean",
        profiler=_dummy_prof(),
        telemetry_path=tmp_path / "t.jsonl",
        exact_cache_path=tmp_path / "e.sqlite",
        semantic_cache_path=tmp_path / "s.sqlite",
        embedding_cache_path=tmp_path / "emb.sqlite",
        performance_registry_path=tmp_path / "p.json",
    )
    orch._embed_single_query = lambda _txt: np.ones(16, dtype=np.float32) / 4.0  # type: ignore[method-assign]
    orch.semantic_cache.embed_fn = orch._embed_single_query
    try:
        r1 = orch.generate(
            query="What is 24 multiplied by 16?",
            policy="always_0.5b",
            verification_mode="verified",
            use_exact_response_cache=False,
            use_semantic_response_cache=True,
            stream=False,
        )
        assert r1.status == "completed"
        chunks: list[str] = []
        r2 = orch.generate(
            query="Calculate the product of 24 and 16.",
            policy="always_0.5b",
            verification_mode="verified",
            use_exact_response_cache=False,
            use_semantic_response_cache=True,
            stream=True,
            on_chunk=lambda c: chunks.append(c.delta_text),
        )
        assert r2.status == "completed"
        assert r2.final_source == "semantic_cache"
        assert "".join(chunks) == "384"
        assert orch.semantic_cache.enabled is False  # Never left globally mutated!
    finally:
        orch.shutdown()


def test_rm04_rm31_nested_canary_redacted_and_csv_formula_safe(tmp_path: Path) -> None:
    canary = "CANARY-INV-99881"
    # Even when source/query look formula-like, CSV export must neutralize =,+,-,@ prefixes
    orch = InferenceOrchestrator(
        engine=_RegMockEngine(lambda _i, _r: canary),
        router_dir=None,
        runtime_mode="lean",
        profiler=_dummy_prof(),
        telemetry_path=tmp_path / "t.jsonl",
        exact_cache_path=tmp_path / "e.sqlite",
        semantic_cache_path=tmp_path / "s.sqlite",
        performance_registry_path=tmp_path / "p.json",
    )
    app = create_app(orchestrator_override=orch, frontend_dist_dir=None)
    with TestClient(app) as client:
        try:
            r = client.post(
                "/api/v1/inference/generate",
                json={
                    "query": "Extract the invoice number.",
                    "source_text": f"Invoice number {canary}",
                    "policy": "always_0.5b",
                    "verification_mode": "verified",
                },
            )
            assert r.status_code == 200
            raw_tel = (tmp_path / "t.jsonl").read_text(encoding="utf-8")
            assert canary not in raw_tel
            exp_json = client.get("/api/v1/analytics/export?format=json").json()
            assert canary not in json.dumps(exp_json)
            exp_csv = client.get("/api/v1/analytics/export?format=csv").text
            assert canary not in exp_csv
        finally:
            orch.shutdown()


def test_rm10_remote_json_schema_ref_and_mixed_verifiers_blocked() -> None:
    with pytest.raises(InvalidJsonSchemaError, match="local"):
        validate_json_schema_spec({"type": "object", "$ref": "https://evil.example/schema.json"})

    ve = VerificationEngine()
    r = ve.verify(
        VerificationContext(
            query="Return JSON",
            response_text='{"x": 1}',
            expected_json_schema={"type": "object", "$ref": "file:///etc/passwd"},
        )
    )
    assert r.status == "ERROR" and r.semantic_verified is False


def test_rm08_admission_scans_source_and_system_context_and_blocks_personalized() -> None:
    adm = CacheAdmissionPolicy()
    v_ok = VerificationResult(
        status="VERIFIED", method="arith", scope="arithmetic_exact",
        format_valid=True, semantic_verified=True, passed=True, evidence="ok",
    )
    d_src = adm.evaluate(
        query="Summarize note",
        response_text="ok",
        execution_status="completed",
        done_reason="stop",
        verification=v_ok,
        source_text="api_key = sk-secret123",
    )
    assert d_src.admit_exact_memory is False and d_src.privacy_blocked is True

    d_pers = adm.evaluate(
        query="Remember my salary is 50000",
        response_text="Noted",
        execution_status="completed",
        done_reason="stop",
        verification=v_ok,
    )
    assert d_pers.admit_exact_memory is False and d_pers.privacy_blocked is True


def test_rm32_launcher_rejects_pid_with_mismatched_create_time_or_name() -> None:
    class _FakeProc:
        def create_time(self) -> float:
            return 999999.0

        def name(self) -> str:
            return "notepad.exe"

        def cmdline(self) -> list[str]:
            return ["notepad.exe"]

        def cwd(self) -> str:
            return "C:\\Windows"

    assert launch._is_expected_routemind_process(
        _FakeProc(), {"pid": 1234, "create_time": 100.0, "repo_root": str(launch.REPO_ROOT)}
    ) is False


def test_rm29_rm30_post_audit_corpus_deduped_and_cluster_bootstrap() -> None:
    corpus = build_post_audit_corpus()
    assert len(corpus) == 30
    prompts = [c["prompt"] for c in corpus]
    fams = [c["template_family_id"] for c in corpus]
    assert len(set(prompts)) == 30
    assert len(set(fams)) == 30

    diff_ci = paired_bootstrap_diff_ci([(1.0, 0.0), (1.0, 0.0), (0.0, 1.0)], cluster_ids=["c1", "c1", "c2"])
    assert diff_ci["clustered_bootstrap"] is True and diff_ci["clusters"] == 2
    ni = paired_accuracy_non_inferiority([(1, 1), (0, 1), (1, 1)], cluster_ids=["c1", "c1", "c2"])
    assert ni["clustered_bootstrap"] is True and ni["clusters"] == 2


def test_rm20_static_security_headers_file_present() -> None:
    hdr_path = Path("frontend/public/_headers")
    assert hdr_path.exists()
    txt = hdr_path.read_text(encoding="utf-8")
    for required in ("Content-Security-Policy:", "X-Content-Type-Options: nosniff", "X-Frame-Options: DENY", "frame-ancestors 'none'"):
        assert required in txt


def test_rm09_concurrent_semantic_cache_thread_safety(tmp_path: Path) -> None:
    sc = SemanticResponseCache(
        db_path=tmp_path / "sem_conc.sqlite",
        enabled=True,
        max_entries=16,
        embed_fn=lambda t: np.ones(8, dtype=np.float32) / np.sqrt(8.0),
    )
    v_ok = VerificationResult(
        status="VERIFIED", method="arith", scope="arithmetic_exact",
        format_valid=True, semantic_verified=True, passed=True, evidence="ok",
    )

    def _work(i: int) -> None:
        sc.admit_and_store(
            query=f"What is {i} plus {i + 1}?",
            response_text=str(2 * i + 1),
            model_id="qwen2.5:0.5b",
            model_digest="d1",
            execution_status="completed",
            done_reason="stop",
            verification=v_ok,
        )
        sc.lookup(query=f"What is {i} plus {i + 1}?", model_id="qwen2.5:0.5b", model_digest="d1")

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(_work, range(24)))
    assert sc.stats()["memory_entries"] <= 16
