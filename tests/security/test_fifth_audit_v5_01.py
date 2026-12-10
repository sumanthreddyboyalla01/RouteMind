"""Fifth audit regression suite (V5-01 numerical precision, exact/rational contracts, evaluator, and strict cache)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.api.main import create_app
from backend.evaluation.dataset import BenchmarkItem
from backend.evaluation.evaluator import evaluate_response
from backend.orchestration.orchestrator import InferenceOrchestrator
from backend.verification.arithmetic import ArithmeticVerifier, safe_eval_arithmetic_expr_exact
from backend.verification.base import VerificationContext
from tests.security.test_third_audit_probes import _StubEngine


def test_v5_01_zero_vs_small_nonzero_and_solver_precision() -> None:
    av = ArithmeticVerifier()

    # Correct & incorrect zero answers
    r_z_ok = av.verify(VerificationContext(query="What is 2 - 2?", response_text="0"))
    r_z_bad = av.verify(VerificationContext(query="What is 2 - 2?", response_text="1"))
    assert r_z_ok.status == "VERIFIED" and r_z_ok.deterministic_answer == 0
    assert r_z_bad.status == "INVALID"

    # Primary V5-01 case: 1/10000000000 != 0, deterministic_answer must NEVER round to 0.0
    r_zero_wrong = av.verify(VerificationContext(query="What is 1/10000000000?", response_text="0"))
    assert r_zero_wrong.status == "INVALID"
    assert r_zero_wrong.passed is False
    assert str(r_zero_wrong.deterministic_answer) == "0.0000000001"

    r_tiny_dec = av.verify(VerificationContext(query="What is 1/10000000000?", response_text="0.0000000001"))
    assert r_tiny_dec.status == "VERIFIED" and str(r_tiny_dec.deterministic_answer) == "0.0000000001"

    r_tiny_sci = av.verify(VerificationContext(query="What is 1/10000000000?", response_text="1e-10"))
    assert r_tiny_sci.status == "VERIFIED"

    # Small negative nonzero & wrong sign
    r_neg_ok = av.verify(VerificationContext(query="What is -1/10000000000?", response_text="-0.0000000001"))
    r_neg_zero = av.verify(VerificationContext(query="What is -1/10000000000?", response_text="0"))
    r_neg_sign = av.verify(VerificationContext(query="What is -1/10000000000?", response_text="0.0000000001"))
    assert r_neg_ok.status == "VERIFIED" and str(r_neg_ok.deterministic_answer) == "-0.0000000001"
    assert r_neg_zero.status == "INVALID"
    assert r_neg_sign.status == "INVALID"


def test_v5_01_exact_large_integers_terminating_decimals_and_nonterminating_rationals() -> None:
    av = ArithmeticVerifier()

    # Exact integer & exact 53-bit boundary precision
    assert av.verify(VerificationContext(query="What is 2+3?", response_text="5")).status == "VERIFIED"
    r_big_ok = av.verify(VerificationContext(query="What is 9007199254740992 + 1?", response_text="9007199254740993"))
    r_big_bad = av.verify(VerificationContext(query="What is 9007199254740992 + 1?", response_text="9007199254740992"))
    assert r_big_ok.status == "VERIFIED" and r_big_ok.deterministic_answer == 9007199254740993
    assert r_big_bad.status == "INVALID"

    # Terminating decimals exact (0.1 + 0.2 == 0.3, 1/8 == 0.125)
    assert safe_eval_arithmetic_expr_exact("0.1 + 0.2") == safe_eval_arithmetic_expr_exact("3 / 10")
    assert av.verify(VerificationContext(query="What is 0.1 + 0.2?", response_text="0.3")).status == "VERIFIED"
    assert av.verify(VerificationContext(query="What is 1/8?", response_text="0.125")).status == "VERIFIED"

    # Nonterminating rational under exact vs approximate contract
    r_rat_exact = av.verify(VerificationContext(query="What is 1/3?", response_text="1/3"))
    assert r_rat_exact.status == "VERIFIED" and str(r_rat_exact.deterministic_answer) == "1/3"

    r_rat_approx_unauth = av.verify(VerificationContext(query="What is 1/3?", response_text="0.3333"))
    assert r_rat_approx_unauth.status == "UNCERTAIN" and r_rat_approx_unauth.passed is None

    r_rat_wrong = av.verify(VerificationContext(query="What is 1/3?", response_text="0"))
    assert r_rat_wrong.status == "INVALID"

    r_rat_approx_ok = av.verify(
        VerificationContext(
            query="What is 1/3?",
            response_text="0.3333",
            constraints={"approximate_tolerance": 0.01},
        )
    )
    assert r_rat_approx_ok.status == "VERIFIED" and r_rat_approx_ok.scope == "arithmetic_approximate"

    r_rat_approx_zero = av.verify(
        VerificationContext(
            query="What is 1/3?",
            response_text="0",
            constraints={"approximate_tolerance": 0.5},
        )
    )
    assert r_rat_approx_zero.status == "INVALID"


def test_v5_01_evaluator_consistency_for_small_nonzero_and_large_int() -> None:
    it_small = BenchmarkItem(
        id="V5-EVAL-01",
        category="arithmetic",
        prompt="What is 1/10000000000?",
        reference_answer="0.0000000001",
        verification_spec={},
        evaluation_method="numeric",
        difficulty="medium",
        dataset_version="audit-v5",
    )
    assert evaluate_response(it_small, "0").status == "incorrect"
    assert evaluate_response(it_small, "0.0000000001").status == "correct"
    assert evaluate_response(it_small, "1e-10").status == "correct"

    it_neg = BenchmarkItem(
        id="V5-EVAL-02",
        category="arithmetic",
        prompt="What is -1/10000000000?",
        reference_answer=-1e-10,
        verification_spec={},
        evaluation_method="numeric",
        difficulty="medium",
        dataset_version="audit-v5",
    )
    assert evaluate_response(it_neg, "0").status == "incorrect"
    assert evaluate_response(it_neg, "-0.0000000001").status == "correct"

    it_big = BenchmarkItem(
        id="V5-EVAL-03",
        category="arithmetic",
        prompt="What is 9007199254740992 + 1?",
        reference_answer=9007199254740993,
        verification_spec={},
        evaluation_method="numeric",
        difficulty="medium",
        dataset_version="audit-v5",
    )
    assert evaluate_response(it_big, "9007199254740992").status == "incorrect"
    assert evaluate_response(it_big, "9007199254740993").status == "correct"


def test_v5_01_strict_api_and_cache_reject_zero_and_cache_valid_decimal(tmp_path: Path) -> None:
    eng_bad = _StubEngine(reply_text="0")
    orch_bad = InferenceOrchestrator(
        engine=eng_bad,
        router_dir=Path("models/router/v1"),
        exact_cache_path=tmp_path / "ex_bad.sqlite",
        semantic_cache_path=tmp_path / "sem_bad.sqlite",
        telemetry_path=tmp_path / "tel_bad.jsonl",
        runtime_mode="lean",
    )
    with TestClient(create_app(orchestrator_override=orch_bad, frontend_dist_dir=None)) as c:
        body = {
            "query": "What is 1/10000000000?",
            "policy": "always_0.5b",
            "verification_mode": "strict",
            "recovery_profile": "balanced",
            "use_exact_response_cache": True,
        }
        r1 = c.post("/api/v1/inference/generate", json=body).json()
        r2 = c.post("/api/v1/inference/generate", json=body).json()
    orch_bad.shutdown(unload_models=False)
    assert (r1.get("final_verification") or {}).get("status") != "VERIFIED"
    assert (r2.get("final_verification") or {}).get("status") != "VERIFIED"
    assert r2.get("final_source") != "exact_cache"
    assert str((r1.get("final_verification") or {}).get("deterministic_answer")) == "0.0000000001"
    assert eng_bad.calls >= 2

    # Positive control: exact terminating decimal 0.0000000001 verifies & hits exact cache
    eng_ok = _StubEngine(reply_text="0.0000000001")
    orch_ok = InferenceOrchestrator(
        engine=eng_ok,
        router_dir=Path("models/router/v1"),
        exact_cache_path=tmp_path / "ex_ok.sqlite",
        semantic_cache_path=tmp_path / "sem_ok.sqlite",
        telemetry_path=tmp_path / "tel_ok.jsonl",
        runtime_mode="lean",
    )
    with TestClient(create_app(orchestrator_override=orch_ok, frontend_dist_dir=None)) as c:
        body = {
            "query": "What is 1/10000000000?",
            "policy": "always_0.5b",
            "verification_mode": "strict",
            "recovery_profile": "balanced",
            "use_exact_response_cache": True,
        }
        ok1 = c.post("/api/v1/inference/generate", json=body).json()
        ok2 = c.post("/api/v1/inference/generate", json=body).json()
    orch_ok.shutdown(unload_models=False)
    assert (ok1.get("final_verification") or {}).get("status") == "VERIFIED"
    assert (ok2.get("final_verification") or {}).get("status") == "VERIFIED"
    assert ok2.get("final_source") == "exact_cache"
    assert eng_ok.calls == 1
