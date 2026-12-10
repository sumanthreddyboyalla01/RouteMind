"""Pre-inference feature extraction and leakage-safe preprocessing for RouteMind."""

from backend.features.extractor import (
    CandidateModelMetadata,
    HardwareContext,
    QueryFeatures,
    compute_candidate_training_priors,
    default_candidate_catalog,
    extract_candidate_feature_dict,
    extract_hardware_feature_dict,
    extract_lexical_features,
    parse_param_count_billions,
)
from backend.features.preprocessing import (
    FeatureMatrixBundle,
    FeaturePreprocessor,
)
from backend.features.schema import (
    CANDIDATE_FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    FORBIDDEN_LEAKAGE_FIELDS,
    HARDWARE_FEATURE_NAMES,
    LEXICAL_FEATURE_NAMES,
    FeatureGroup,
    FeatureSchema,
    validate_no_leakage_features,
)

__all__ = [
    "CANDIDATE_FEATURE_NAMES",
    "CandidateModelMetadata",
    "FEATURE_SCHEMA_VERSION",
    "FORBIDDEN_LEAKAGE_FIELDS",
    "FeatureGroup",
    "FeatureMatrixBundle",
    "FeaturePreprocessor",
    "FeatureSchema",
    "HARDWARE_FEATURE_NAMES",
    "HardwareContext",
    "LEXICAL_FEATURE_NAMES",
    "QueryFeatures",
    "compute_candidate_training_priors",
    "default_candidate_catalog",
    "extract_candidate_feature_dict",
    "extract_hardware_feature_dict",
    "extract_lexical_features",
    "parse_param_count_billions",
    "validate_no_leakage_features",
]
