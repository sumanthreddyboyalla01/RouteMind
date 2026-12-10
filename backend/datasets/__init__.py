"""Dataset engineering pipeline: schema, sources, quality/dedup, and grouped splitting."""

from backend.datasets.generators import generate_all_synthetic_samples
from backend.datasets.public_sources import PUBLIC_DATASET_SPECS, load_all_public_samples
from backend.datasets.quality import (
    DatasetQualityReport,
    deduplicate_and_group_samples,
    normalize_prompt_text,
    validate_no_split_leakage,
)
from backend.datasets.schema import (
    DatasetSample,
    SplitName,
    load_dataset_samples,
    save_dataset_samples,
)
from backend.datasets.splitter import split_dataset_grouped

__all__ = [
    "DatasetQualityReport",
    "DatasetSample",
    "PUBLIC_DATASET_SPECS",
    "SplitName",
    "deduplicate_and_group_samples",
    "generate_all_synthetic_samples",
    "load_all_public_samples",
    "load_dataset_samples",
    "normalize_prompt_text",
    "save_dataset_samples",
    "split_dataset_grouped",
    "validate_no_split_leakage",
]
