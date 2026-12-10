"""Reproducible grouped train/validation/test dataset splitting."""

from __future__ import annotations

import random
from collections import Counter, defaultdict

from backend.datasets.quality import UnionFind
from backend.datasets.schema import DatasetSample, SplitName


def split_dataset_grouped(
    samples: list[DatasetSample],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> list[DatasetSample]:
    """Assign train/validation/test splits while keeping template & duplicate groups intact.

    Items flagged with `metadata['overlaps_dev_v1'] == True` are pinned out of `test`
    so the held-out test split remains strictly disjoint from the Phase 1 dev corpus.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    n = len(samples)
    if n == 0:
        return []

    uf = UnionFind(n)
    by_template: dict[str, int] = {}
    by_dup: dict[str, int] = {}
    for idx, s in enumerate(samples):
        if s.template_family_id in by_template:
            uf.union(idx, by_template[s.template_family_id])
        else:
            by_template[s.template_family_id] = idx

        if s.duplicate_group_id in by_dup:
            uf.union(idx, by_dup[s.duplicate_group_id])
        else:
            by_dup[s.duplicate_group_id] = idx

    groups: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        groups[uf.find(idx)].append(idx)

    group_list = list(groups.values())
    rng = random.Random(seed)
    rng.shuffle(group_list)
    # Sort descending by group size (stable after shuffle) for balanced greedy packing
    group_list.sort(key=lambda g: len(g), reverse=True)

    target_counts: dict[str, float] = {
        "train": n * train_ratio,
        "validation": n * val_ratio,
        "test": n * test_ratio,
    }
    cat_totals = Counter(s.task_category for s in samples)
    split_ratios = {"train": train_ratio, "validation": val_ratio, "test": test_ratio}

    split_counts: dict[str, int] = {"train": 0, "validation": 0, "test": 0}
    split_cat_counts: dict[str, Counter[str]] = {
        "train": Counter(),
        "validation": Counter(),
        "test": Counter(),
    }
    assigned_split_by_idx: dict[int, SplitName] = {}

    # Pin groups overlapping dev_v1 away from 'test' first
    pinned_groups: list[list[int]] = []
    free_groups: list[list[int]] = []
    for grp in group_list:
        if any(bool(samples[i].metadata.get("overlaps_dev_v1")) for i in grp):
            pinned_groups.append(grp)
        else:
            free_groups.append(grp)

    def _choose_best_split(grp: list[int], allowed_splits: list[SplitName]) -> SplitName:
        grp_cats = Counter(samples[i].task_category for i in grp)
        best_split: SplitName = allowed_splits[0]
        best_score = float("inf")
        for sp in allowed_splits:
            # Fill ratio after adding grp: stays balanced at target 70/15/15 proportions
            fill_after = (split_counts[sp] + len(grp)) / max(target_counts[sp], 1.0)
            cat_fill_terms = []
            for cat, cnt in grp_cats.items():
                target_cat = max(cat_totals[cat] * split_ratios[sp], 1.0)
                cat_fill_terms.append((split_cat_counts[sp][cat] + cnt) / target_cat)
            mean_cat_fill = sum(cat_fill_terms) / max(len(cat_fill_terms), 1)
            # Penalize overshooting 1.0 heavily while keeping fill ratios balanced
            overshoot = max(0.0, fill_after - 1.0) * 5.0
            score = fill_after + 0.35 * mean_cat_fill + overshoot
            if score < best_score:
                best_score = score
                best_split = sp
        return best_split

    for grp in pinned_groups:
        chosen = _choose_best_split(grp, ["train", "validation"])
        split_counts[chosen] += len(grp)
        for i in grp:
            split_cat_counts[chosen][samples[i].task_category] += 1
            assigned_split_by_idx[i] = chosen

    for grp in free_groups:
        chosen = _choose_best_split(grp, ["train", "validation", "test"])
        split_counts[chosen] += len(grp)
        for i in grp:
            split_cat_counts[chosen][samples[i].task_category] += 1
            assigned_split_by_idx[i] = chosen

    return [
        samples[i].model_copy(update={"split": assigned_split_by_idx[i]})
        for i in range(n)
    ]
