"""Deterministic pre-inference feature extraction for query, hardware, and candidates."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any, Optional, Sequence

from pydantic import BaseModel, Field

from backend.evaluation.labels import ModelPerformanceLabel
from backend.monitoring.hardware_profiler import HardwareSnapshot

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_NUMERIC_TOKEN_RE = re.compile(r"^(?:[-+]?\d+(?:\.\d+)?%?|\$?\d+(?:,\d{3})*(?:\.\d+)?)$")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+(?:\s|$)")
_CODE_PATTERN_RE = re.compile(
    r"(?:\bdef\b|\breturn\b|\bfor\b|\bwhile\b|\bif\b|\belif\b|\belse\b|"
    r"\blambda\b|\bimport\b|\bprint\b|==|!=|<=|>=|```|\[\]|\(\)|:=)",
)
_JSON_PATTERN_RE = re.compile(
    r"(?:\bjson\b|\bschema\b|\bkeys?\b|\bobject\b|\bfields?\b|\":|{\s*\"|\"\s*:)",
    re.IGNORECASE,
)
_WH_START_RE = re.compile(
    r"^\s*(?:what|which|who|whom|whose|when|where|why|how|calculate|compute|"
    r"find|determine|solve|classify|extract|predict|return|output)\b",
    re.IGNORECASE,
)
_MC_OPTION_RE = re.compile(r"(?:^|\s|\n)(?:\(?[A-E]\)|[A-E]\.)\s+\S")
_STRICT_INSTR_RE = re.compile(
    r"(?:\breply\s+only\b|\bonly\s+(?:the|with)\b|\brespond\s+with\s+only\b|"
    r"\bstrictly\b|\bvalid\s+json\b|\bexact(?:ly)?\b|\bno\s+explanation\b)",
    re.IGNORECASE,
)
_STRUCTURED_CONTEXT_RE = re.compile(
    r"(?:\bpremise\s*:|\bhypothesis\s*:|\bpassage\s*:|\bcontext\s*:|\bquestion\s*:|\blog\s*:)",
    re.IGNORECASE,
)
_ARITH_OP_RE = re.compile(r"[+\-*/=%]")


class QueryFeatures(BaseModel):
    """Serializable container for pre-inference lexical query features."""

    values: dict[str, float]


class HardwareContext(BaseModel):
    """Pre-inference hardware state and request budget available at routing time."""

    available_ram_mb: float
    total_ram_mb: float
    cpu_utilization_percent: float = 0.0
    cpu_physical_cores: int = 1
    cpu_logical_cores: int = 1
    available_gpu_vram_mb: Optional[float] = None
    configured_num_ctx: int = 1024
    requested_max_output_tokens: int = 64
    resident_models: list[str] = Field(default_factory=list)

    @classmethod
    def from_snapshot(
        cls,
        snapshot: HardwareSnapshot,
        cpu_physical_cores: int = 10,
        cpu_logical_cores: int = 16,
        configured_num_ctx: int = 1024,
        requested_max_output_tokens: int = 64,
        resident_models: Optional[Sequence[str]] = None,
    ) -> "HardwareContext":
        avail_vram: Optional[float] = None
        if (
            snapshot.gpu_vram_total_mb is not None
            and snapshot.gpu_vram_used_mb is not None
        ):
            avail_vram = max(0.0, float(snapshot.gpu_vram_total_mb) - float(snapshot.gpu_vram_used_mb))
        return cls(
            available_ram_mb=float(snapshot.ram_available_mb),
            total_ram_mb=float(snapshot.ram_total_mb),
            cpu_utilization_percent=float(snapshot.cpu_percent),
            cpu_physical_cores=int(cpu_physical_cores),
            cpu_logical_cores=int(cpu_logical_cores),
            available_gpu_vram_mb=avail_vram,
            configured_num_ctx=int(configured_num_ctx),
            requested_max_output_tokens=int(requested_max_output_tokens),
            resident_models=list(resident_models or []),
        )


class CandidateModelMetadata(BaseModel):
    """Static + training-prior metadata describing a local candidate LLM."""

    model_id: str
    parameter_billions: float
    file_size_mb: float
    quantization_level: str = "Q4_K_M"
    estimated_runtime_ram_mb: float
    hist_accuracy: float = 0.5
    hist_completion_rate: float = 1.0
    hist_mean_latency_ms: float = 2000.0
    hist_mean_private_mb: float = 1000.0


def parse_param_count_billions(param_str: Optional[str], fallback: float = 1.0) -> float:
    if not param_str:
        return fallback
    text = str(param_str).strip().upper()
    try:
        if text.endswith("B"):
            return float(text[:-1])
        if text.endswith("M"):
            return float(text[:-1]) / 1000.0
        return float(text)
    except ValueError:
        return fallback


def default_candidate_catalog() -> dict[str, CandidateModelMetadata]:
    """Conservative default metadata for the verified RouteMind local candidate pool."""
    return {
        "qwen2.5:0.5b": CandidateModelMetadata(
            model_id="qwen2.5:0.5b",
            parameter_billions=0.494,
            file_size_mb=397_821_319 / (1024.0 * 1024.0),
            quantization_level="Q4_K_M",
            estimated_runtime_ram_mb=860.0,
            hist_accuracy=0.33,
            hist_completion_rate=1.0,
            hist_mean_latency_ms=4500.0,
            hist_mean_private_mb=860.0,
        ),
        "qwen2.5:1.5b": CandidateModelMetadata(
            model_id="qwen2.5:1.5b",
            parameter_billions=1.54,
            file_size_mb=986_061_892 / (1024.0 * 1024.0),
            quantization_level="Q4_K_M",
            estimated_runtime_ram_mb=1575.0,
            hist_accuracy=0.52,
            hist_completion_rate=1.0,
            hist_mean_latency_ms=2650.0,
            hist_mean_private_mb=1575.0,
        ),
    }


def compute_candidate_training_priors(
    train_labels: Sequence[ModelPerformanceLabel],
    base_catalog: Optional[dict[str, CandidateModelMetadata]] = None,
) -> dict[str, CandidateModelMetadata]:
    """Update candidate runtime priors strictly from TRAINING split observations."""
    catalog = {
        k: v.model_copy(deep=True)
        for k, v in (base_catalog or default_candidate_catalog()).items()
    }
    by_model: dict[str, list[ModelPerformanceLabel]] = defaultdict(list)
    for lbl in train_labels:
        if lbl.split == "train":
            by_model[lbl.model_id].append(lbl)

    for model_id, obs in by_model.items():
        if model_id not in catalog:
            catalog[model_id] = CandidateModelMetadata(
                model_id=model_id,
                parameter_billions=1.0,
                file_size_mb=500.0,
                estimated_runtime_ram_mb=1000.0,
            )
        meta = catalog[model_id]
        completed = [o for o in obs if o.response_status == "completed"]
        eval_scores = [float(o.correctness_score) for o in completed if o.correctness_score is not None]
        lats = [float(o.inference_latency_ms) for o in completed if o.inference_latency_ms is not None]
        privs = [
            float(o.sampled_peak_process_tree_private_mb)
            for o in obs
            if o.sampled_peak_process_tree_private_mb is not None
        ]
        meta.hist_completion_rate = len(completed) / len(obs) if obs else meta.hist_completion_rate
        if eval_scores:
            meta.hist_accuracy = sum(eval_scores) / len(eval_scores)
        if lats:
            meta.hist_mean_latency_ms = sum(lats) / len(lats)
        if privs:
            mean_priv = sum(privs) / len(privs)
            meta.hist_mean_private_mb = mean_priv
            meta.estimated_runtime_ram_mb = max(privs)
    return catalog


def extract_lexical_features(prompt: str) -> dict[str, float]:
    """Extract deterministic lexical and structural indicators from a raw input prompt."""
    text = "" if prompt is None else str(prompt)
    char_len = float(len(text))
    if char_len == 0.0:
        return {
            "char_length": 0.0,
            "word_count": 0.0,
            "estimated_token_count": 0.0,
            "sentence_count": 0.0,
            "line_count": 0.0,
            "avg_word_length": 0.0,
            "lexical_diversity_ttr": 0.0,
            "digit_char_ratio": 0.0,
            "numeric_token_ratio": 0.0,
            "punctuation_density": 0.0,
            "uppercase_ratio": 0.0,
            "arithmetic_operator_density": 0.0,
            "code_like_token_density": 0.0,
            "json_pattern_score": 0.0,
            "question_mark_count": 0.0,
            "starts_with_wh_word": 0.0,
            "has_multiple_choice_options": 0.0,
            "has_strict_format_instruction": 0.0,
            "has_structured_context_marker": 0.0,
        }

    raw_tokens = text.split()
    word_matches = _WORD_RE.findall(text)
    n_raw_tokens = max(1, len(raw_tokens))
    n_words = len(word_matches)
    lower_words = [w.lower() for w in word_matches]

    digits = sum(1 for ch in text if ch.isdigit())
    uppers = sum(1 for ch in text if ch.isupper())
    puncts = sum(1 for ch in text if not ch.isalnum() and not ch.isspace())
    num_tokens = sum(1 for tok in raw_tokens if _NUMERIC_TOKEN_RE.match(tok.strip(".,;:()")))

    sentences = [s for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]
    lines = text.splitlines() or [text]
    code_hits = len(_CODE_PATTERN_RE.findall(text))
    json_hits = len(_JSON_PATTERN_RE.findall(text))
    arith_hits = len(_ARITH_OP_RE.findall(text))

    return {
        "char_length": char_len,
        "word_count": float(n_words),
        "estimated_token_count": max(1.0, round(char_len / 4.0, 2)),
        "sentence_count": float(max(1, len(sentences))),
        "line_count": float(len(lines)),
        "avg_word_length": (sum(len(w) for w in word_matches) / n_words) if n_words else 0.0,
        "lexical_diversity_ttr": (len(set(lower_words)) / n_words) if n_words else 0.0,
        "digit_char_ratio": digits / char_len,
        "numeric_token_ratio": num_tokens / n_raw_tokens,
        "punctuation_density": puncts / char_len,
        "uppercase_ratio": uppers / char_len,
        "arithmetic_operator_density": arith_hits / n_raw_tokens,
        "code_like_token_density": code_hits / n_raw_tokens,
        "json_pattern_score": min(1.0, json_hits / 3.0),
        "question_mark_count": float(text.count("?")),
        "starts_with_wh_word": 1.0 if _WH_START_RE.search(text) else 0.0,
        "has_multiple_choice_options": 1.0 if _MC_OPTION_RE.search(text) else 0.0,
        "has_strict_format_instruction": 1.0 if _STRICT_INSTR_RE.search(text) else 0.0,
        "has_structured_context_marker": 1.0 if _STRUCTURED_CONTEXT_RE.search(text) else 0.0,
    }


def extract_hardware_feature_dict(ctx: HardwareContext) -> dict[str, float]:
    """Convert pre-inference hardware snapshot into numeric features."""
    total_ram = max(1.0, float(ctx.total_ram_mb))
    has_gpu = 1.0 if ctx.available_gpu_vram_mb is not None else 0.0
    gpu_vram = float(ctx.available_gpu_vram_mb) if ctx.available_gpu_vram_mb is not None else 0.0
    return {
        "available_ram_mb": float(ctx.available_ram_mb),
        "total_ram_mb": total_ram,
        "available_ram_ratio": float(ctx.available_ram_mb) / total_ram,
        "cpu_utilization_percent": float(ctx.cpu_utilization_percent),
        "cpu_physical_cores": float(ctx.cpu_physical_cores),
        "cpu_logical_cores": float(ctx.cpu_logical_cores),
        "has_gpu_vram": has_gpu,
        "available_gpu_vram_mb": gpu_vram,
        "configured_num_ctx": float(ctx.configured_num_ctx),
        "requested_max_output_tokens": float(ctx.requested_max_output_tokens),
    }


def extract_candidate_feature_dict(
    candidate: CandidateModelMetadata,
    hardware_ctx: HardwareContext,
) -> dict[str, float]:
    """Convert candidate-model static & training-prior metadata into numeric features."""
    is_resident = 1.0 if candidate.model_id in hardware_ctx.resident_models else 0.0
    is_q4 = 1.0 if "Q4" in candidate.quantization_level.upper() else 0.0
    headroom = float(hardware_ctx.available_ram_mb) - float(candidate.estimated_runtime_ram_mb)
    return {
        "candidate_param_billions": float(candidate.parameter_billions),
        "candidate_log_params": math.log1p(max(0.0, float(candidate.parameter_billions))),
        "candidate_file_size_mb": float(candidate.file_size_mb),
        "candidate_is_quantized_q4": is_q4,
        "candidate_is_resident": is_resident,
        "candidate_est_runtime_ram_mb": float(candidate.estimated_runtime_ram_mb),
        "candidate_ram_headroom_mb": headroom,
        "candidate_hist_accuracy": float(candidate.hist_accuracy),
        "candidate_hist_completion_rate": float(candidate.hist_completion_rate),
        "candidate_hist_mean_latency_ms": float(candidate.hist_mean_latency_ms),
        "candidate_hist_mean_private_mb": float(candidate.hist_mean_private_mb),
    }
