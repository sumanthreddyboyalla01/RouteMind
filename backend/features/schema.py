"""Versioned feature schema and anti-leakage validation for RouteMind."""

from __future__ import annotations

from typing import Literal, Sequence

from pydantic import BaseModel, Field

FEATURE_SCHEMA_VERSION = "routemind_features_v1.0.0"

FeatureGroup = Literal["lexical", "semantic", "hardware", "candidate"]

# Explicitly disallowed pre-inference leakage or shortcut fields
FORBIDDEN_LEAKAGE_FIELDS: frozenset[str] = frozenset(
    {
        "sample_id",
        "item_id",
        "reference_answer",
        "extracted_answer",
        "response_text",
        "thinking_text",
        "observed_correctness",
        "correctness_score",
        "evaluation_status",
        "task_success",
        "output_tokens",
        "eval_count",
        "prompt_eval_count",
        "inference_latency_ms",
        "end_to_end_latency_ms",
        "time_to_first_token_ms",
        "tokens_per_second",
        "sampled_peak_ram_mb",
        "sampled_peak_process_tree_private_mb",
        "sampled_peak_process_tree_rss_mb",
        "fastest_correct_model",
        "lowest_resource_correct_model",
        "pareto_frontier_candidates",
        "target_status",
        "source",
        "source_sample_id",
        "difficulty_annotation",
        "task_category",
        "task_subcategory",
        "split",
    }
)

LEXICAL_FEATURE_NAMES: tuple[str, ...] = (
    "char_length",
    "word_count",
    "estimated_token_count",
    "sentence_count",
    "line_count",
    "avg_word_length",
    "lexical_diversity_ttr",
    "digit_char_ratio",
    "numeric_token_ratio",
    "punctuation_density",
    "uppercase_ratio",
    "arithmetic_operator_density",
    "code_like_token_density",
    "json_pattern_score",
    "question_mark_count",
    "starts_with_wh_word",
    "has_multiple_choice_options",
    "has_strict_format_instruction",
    "has_structured_context_marker",
)

HARDWARE_FEATURE_NAMES: tuple[str, ...] = (
    "available_ram_mb",
    "total_ram_mb",
    "available_ram_ratio",
    "cpu_utilization_percent",
    "cpu_physical_cores",
    "cpu_logical_cores",
    "has_gpu_vram",
    "available_gpu_vram_mb",
    "configured_num_ctx",
    "requested_max_output_tokens",
)

CANDIDATE_FEATURE_NAMES: tuple[str, ...] = (
    "candidate_param_billions",
    "candidate_log_params",
    "candidate_file_size_mb",
    "candidate_is_quantized_q4",
    "candidate_is_resident",
    "candidate_est_runtime_ram_mb",
    "candidate_ram_headroom_mb",
    "candidate_hist_accuracy",
    "candidate_hist_completion_rate",
    "candidate_hist_mean_latency_ms",
    "candidate_hist_mean_private_mb",
)


def validate_no_leakage_features(feature_names: Sequence[str]) -> None:
    """Reject any forbidden post-inference, target, or dataset-shortcut feature."""
    bad = [name for name in feature_names if name in FORBIDDEN_LEAKAGE_FIELDS]
    if bad:
        raise ValueError(
            f"Data leakage violation: forbidden features present in schema: {bad}"
        )


class FeatureSchema(BaseModel):
    """Serializable schema describing all pre-inference router input columns."""

    schema_version: str = FEATURE_SCHEMA_VERSION
    embedding_model_id: str
    embedding_model_version: str
    embedding_dim: int
    lexical_features: list[str] = Field(default_factory=lambda: list(LEXICAL_FEATURE_NAMES))
    semantic_features: list[str] = Field(default_factory=list)
    hardware_features: list[str] = Field(default_factory=lambda: list(HARDWARE_FEATURE_NAMES))
    candidate_features: list[str] = Field(default_factory=lambda: list(CANDIDATE_FEATURE_NAMES))
    active_groups: list[FeatureGroup] = Field(
        default_factory=lambda: ["lexical", "semantic", "hardware", "candidate"]
    )

    @classmethod
    def build(
        cls,
        embedding_model_id: str,
        embedding_model_version: str,
        embedding_dim: int,
        active_groups: Sequence[FeatureGroup] = (
            "lexical",
            "semantic",
            "hardware",
            "candidate",
        ),
    ) -> "FeatureSchema":
        sem_names = [f"emb_{i:03d}" for i in range(embedding_dim)]
        schema = cls(
            embedding_model_id=embedding_model_id,
            embedding_model_version=embedding_model_version,
            embedding_dim=embedding_dim,
            semantic_features=sem_names,
            active_groups=list(active_groups),
        )
        validate_no_leakage_features(schema.all_feature_names())
        return schema

    def group_feature_names(self, group: FeatureGroup) -> list[str]:
        if group == "lexical":
            return list(self.lexical_features)
        if group == "semantic":
            return list(self.semantic_features)
        if group == "hardware":
            return list(self.hardware_features)
        if group == "candidate":
            return list(self.candidate_features)
        raise ValueError(f"Unknown feature group: {group}")

    def all_feature_names(self) -> list[str]:
        names: list[str] = []
        for grp in self.active_groups:
            names.extend(self.group_feature_names(grp))
        validate_no_leakage_features(names)
        return names

    def group_slices(self) -> dict[FeatureGroup, tuple[int, int]]:
        slices: dict[FeatureGroup, tuple[int, int]] = {}
        cursor = 0
        for grp in self.active_groups:
            cols = self.group_feature_names(grp)
            slices[grp] = (cursor, cursor + len(cols))
            cursor += len(cols)
        return slices
