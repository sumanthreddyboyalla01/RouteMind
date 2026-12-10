"""Dataset quality checks, exact/near-duplicate detection, and leakage prevention."""

from __future__ import annotations

import hashlib
import math
import re
import statistics
from collections import Counter, defaultdict
from typing import Any

from pydantic import BaseModel

from backend.datasets.schema import DatasetSample
from backend.evaluation.dataset import BenchmarkItem

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]")


def normalize_prompt_text(text: str) -> str:
    """Normalize prompt text for exact/normalized duplicate detection."""
    lowered = text.lower().strip()
    no_punct = _PUNCT_RE.sub(" ", lowered)
    return _WS_RE.sub(" ", no_punct).strip()


def prompt_hash(normalized_text: str) -> str:
    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()[:16]


def char_shingles(text: str, k: int = 5) -> set[str]:
    """Generate character k-shingles over normalized text for Jaccard similarity."""
    norm = normalize_prompt_text(text)
    if len(norm) <= k:
        return {norm} if norm else set()
    return {norm[i : i + k] for i in range(len(norm) - k + 1)}


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a | b))


class UnionFind:
    """Disjoint-set structure for grouping near-duplicate and template-linked items."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


class DatasetQualityReport(BaseModel):
    """Summary of deduplication, reference checks, distribution, and leakage audits."""

    raw_count: int
    unique_count: int
    exact_duplicates_removed: int
    normalized_duplicates_removed: int
    near_duplicate_groups: int
    near_duplicate_pairs_detected: int
    dev_corpus_overlaps_detected: int
    category_distribution: dict[str, int]
    source_distribution: dict[str, int]
    difficulty_distribution: dict[str, int]
    prompt_length_stats: dict[str, float]


def deduplicate_and_group_samples(
    samples: list[DatasetSample],
    near_duplicate_threshold: float = 0.88,
    dev_items: list[BenchmarkItem] | None = None,
) -> tuple[list[DatasetSample], DatasetQualityReport]:
    """Remove exact/normalized duplicates, group near-duplicates, and flag dev_v1 overlap.

    Returns (cleaned_samples, quality_report).
    """
    raw_count = len(samples)
    seen_exact: set[str] = set()
    seen_norm: set[str] = set()
    exact_removed = 0
    norm_removed = 0
    unique_samples: list[DatasetSample] = []

    for sample in samples:
        if sample.prompt in seen_exact:
            exact_removed += 1
            continue
        seen_exact.add(sample.prompt)

        norm = normalize_prompt_text(sample.prompt)
        if norm in seen_norm:
            norm_removed += 1
            continue
        seen_norm.add(norm)
        unique_samples.append(sample)

    # Near-duplicate clustering using inverted index over discriminative 6-char shingles
    n = len(unique_samples)
    uf = UnionFind(n)
    shingles_list = [char_shingles(s.prompt, k=6) for s in unique_samples]
    shingle_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, sh in enumerate(shingles_list):
        for gram in sh:
            shingle_to_indices[gram].append(idx)

    # Candidate pairs sharing >= threshold * min(|A|, |B|) shingles
    pair_hits: Counter[tuple[int, int]] = Counter()
    for indices in shingle_to_indices.values():
        if len(indices) > 15:
            # Skip boilerplate n-grams shared across instruction templates
            continue
        for i_pos in range(len(indices)):
            i = indices[i_pos]
            for j_pos in range(i_pos + 1, len(indices)):
                j = indices[j_pos]
                pair_hits[(i, j)] += 1

    near_dup_pairs = 0
    for (i, j), shared in pair_hits.items():
        # Fast upper-bound filter before exact Jaccard
        len_i = len(shingles_list[i])
        len_j = len(shingles_list[j])
        if len_i == 0 or len_j == 0:
            continue
        if shared / float(max(len_i, len_j)) < (near_duplicate_threshold * 0.6):
            continue
        sim = jaccard_similarity(shingles_list[i], shingles_list[j])
        if sim >= near_duplicate_threshold:
            uf.union(i, j)
            near_dup_pairs += 1

    # Also union items sharing an explicit duplicate_group_id
    dup_id_first: dict[str, int] = {}
    for idx, s in enumerate(unique_samples):
        if s.duplicate_group_id in dup_id_first:
            uf.union(idx, dup_id_first[s.duplicate_group_id])
        else:
            dup_id_first[s.duplicate_group_id] = idx

    # Assign unified duplicate_group_id per connected component
    comp_members: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        comp_members[uf.find(idx)].append(idx)

    near_dup_groups = sum(1 for members in comp_members.values() if len(members) > 1)
    updated_samples: list[DatasetSample] = []
    dev_overlaps = 0

    dev_norm_set: set[str] = set()
    dev_shingles: list[set[str]] = []
    if dev_items:
        for d in dev_items:
            dev_norm_set.add(normalize_prompt_text(d.prompt))
            dev_shingles.append(char_shingles(d.prompt, k=6))

    for idx, sample in enumerate(unique_samples):
        root = uf.find(idx)
        unified_dup_id = f"dg_{root:05d}"
        overlaps_dev = False
        if dev_items:
            norm = normalize_prompt_text(sample.prompt)
            if norm in dev_norm_set:
                overlaps_dev = True
            else:
                sh = shingles_list[idx]
                for d_sh in dev_shingles:
                    if jaccard_similarity(sh, d_sh) >= near_duplicate_threshold:
                        overlaps_dev = True
                        break
        if overlaps_dev:
            dev_overlaps += 1
        new_meta = dict(sample.metadata)
        if overlaps_dev:
            new_meta["overlaps_dev_v1"] = True
        updated_samples.append(
            sample.model_copy(
                update={"duplicate_group_id": unified_dup_id, "metadata": new_meta}
            )
        )

    lengths = [float(s.prompt_length) for s in updated_samples]
    sorted_lengths = sorted(lengths)
    p95_idx = min(len(sorted_lengths) - 1, int(math.floor(0.95 * (len(sorted_lengths) - 1)))) if sorted_lengths else 0
    length_stats = (
        {
            "min": min(lengths),
            "max": max(lengths),
            "mean": statistics.mean(lengths),
            "median": statistics.median(lengths),
            "p95": sorted_lengths[p95_idx],
        }
        if lengths
        else {"min": 0.0, "max": 0.0, "mean": 0.0, "median": 0.0, "p95": 0.0}
    )

    report = DatasetQualityReport(
        raw_count=raw_count,
        unique_count=len(updated_samples),
        exact_duplicates_removed=exact_removed,
        normalized_duplicates_removed=norm_removed,
        near_duplicate_groups=near_dup_groups,
        near_duplicate_pairs_detected=near_dup_pairs,
        dev_corpus_overlaps_detected=dev_overlaps,
        category_distribution=dict(sorted(Counter(s.task_category for s in updated_samples).items())),
        source_distribution=dict(sorted(Counter(s.source for s in updated_samples).items())),
        difficulty_distribution=dict(sorted(Counter(s.difficulty_annotation for s in updated_samples).items())),
        prompt_length_stats=length_stats,
    )
    return updated_samples, report


def validate_no_split_leakage(
    samples: list[DatasetSample],
    dev_items: list[BenchmarkItem] | None = None,
    near_duplicate_threshold: float = 0.88,
) -> dict[str, Any]:
    """Verify zero template/duplicate/prompt leakage across train, validation, and test splits."""
    splits_by_prompt: dict[str, set[str]] = defaultdict(set)
    splits_by_norm: dict[str, set[str]] = defaultdict(set)
    splits_by_dup: dict[str, set[str]] = defaultdict(set)
    splits_by_template: dict[str, set[str]] = defaultdict(set)

    for s in samples:
        if s.split == "unassigned":
            raise ValueError(f"Sample '{s.sample_id}' has unassigned split")
        splits_by_prompt[s.prompt].add(s.split)
        splits_by_norm[normalize_prompt_text(s.prompt)].add(s.split)
        splits_by_dup[s.duplicate_group_id].add(s.split)
        splits_by_template[s.template_family_id].add(s.split)

    leaked_prompts = [p for p, sp in splits_by_prompt.items() if len(sp) > 1]
    leaked_norm = [p for p, sp in splits_by_norm.items() if len(sp) > 1]
    leaked_dup_groups = [g for g, sp in splits_by_dup.items() if len(sp) > 1]
    leaked_templates = [t for t, sp in splits_by_template.items() if len(sp) > 1]

    dev_test_overlaps: list[str] = []
    if dev_items:
        dev_norms = {normalize_prompt_text(d.prompt) for d in dev_items}
        dev_shingles = [char_shingles(d.prompt, k=6) for d in dev_items]
        for s in samples:
            if s.split != "test":
                continue
            norm = normalize_prompt_text(s.prompt)
            if norm in dev_norms:
                dev_test_overlaps.append(s.sample_id)
                continue
            s_sh = char_shingles(s.prompt, k=5)
            if any(jaccard_similarity(s_sh, d_sh) >= near_duplicate_threshold for d_sh in dev_shingles):
                dev_test_overlaps.append(s.sample_id)

    passed = (
        not leaked_prompts
        and not leaked_norm
        and not leaked_dup_groups
        and not leaked_templates
        and not dev_test_overlaps
    )
    return {
        "passed": passed,
        "leaked_exact_prompts": len(leaked_prompts),
        "leaked_normalized_prompts": len(leaked_norm),
        "leaked_duplicate_groups": len(leaked_dup_groups),
        "leaked_template_families": len(leaked_templates),
        "dev_v1_test_overlaps": dev_test_overlaps,
    }
