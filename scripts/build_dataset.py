"""Build the RouteMind Phase 2 corpus (public + deterministic synthetic), deduplicate, split, and audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.datasets.generators import generate_all_synthetic_samples
from backend.datasets.public_sources import load_all_public_samples
from backend.datasets.quality import (
    deduplicate_and_group_samples,
    validate_no_split_leakage,
)
from backend.datasets.schema import DatasetSample, save_dataset_samples
from backend.datasets.splitter import split_dataset_grouped
from backend.evaluation.dataset import load_benchmark_dataset

DATASET_VERSION = "routemind_v2.0.0"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _render_dataset_card(
    dataset_version: str,
    quality_report: dict[str, Any],
    leakage_report: dict[str, Any],
    public_metas: list[dict[str, Any]],
    split_counts: dict[str, int],
    split_cat_counts: dict[str, dict[str, int]],
) -> str:
    lines = [
        f"# RouteMind Phase 2 Dataset Card (`{dataset_version}`)",
        "",
        "## 1. Overview & Intended Use",
        "- **Purpose**: Empirical corpus for benchmarking local open-weight LLMs and collecting observed quality, latency, and hardware-cost labels to train a future hardware-aware router (Phase 3+).",
        "- **Scope**: 10 objectively evaluable task categories combining verified ungated public datasets and deterministic, independently computed synthetic generators.",
        "- **Leakage Separation**: Strictly disjoint from the Phase 1 60-question development/regression benchmark (`datasets/benchmarks/dev_v1.jsonl`).",
        "- **Feature Hygiene**: Reference answers, evaluation outcomes, dataset source shortcuts, and post-hoc difficulty labels must NOT be leaked as inference-time router features unless explicitly computable from the raw prompt.",
        "",
        "## 2. Sources & Licensing",
        "| Source | Split & Revision | License | Raw Rows Cached |",
        "| --- | --- | --- | ---: |",
    ]
    for m in public_metas:
        lines.append(
            f"| `{m['dataset']}` | `{m['split']}@{m['sha']}` | `{m['license']}` | {m['row_count']} |"
        )
    synth_count = quality_report["source_distribution"].get(
        "synthetic_deterministic_generator", 0
    )
    lines.append(
        f"| `synthetic_deterministic_generator` | `gen_v2.0.0` | `MIT-RouteMind-Generated` | {synth_count} (unique) |"
    )

    lines.extend(
        [
            "",
            "## 3. Quality, Deduplication & Leakage Validation",
            f"- **Raw candidate samples**: {quality_report['raw_count']}",
            f"- **Unique samples after dedup**: {quality_report['unique_count']}",
            f"- **Exact duplicates removed**: {quality_report['exact_duplicates_removed']}",
            f"- **Normalized duplicates removed**: {quality_report['normalized_duplicates_removed']}",
            f"- **Near-duplicate groups detected**: {quality_report['near_duplicate_groups']} ({quality_report['near_duplicate_pairs_detected']} pairs)",
            f"- **Overlaps with `dev_v1.jsonl` pinned out of test**: {quality_report['dev_corpus_overlaps_detected']}",
            f"- **Cross-split leakage check passed**: `{leakage_report['passed']}` (leaked templates={leakage_report['leaked_template_families']}, leaked dup groups={leakage_report['leaked_duplicate_groups']}, dev_v1-in-test overlaps={len(leakage_report['dev_v1_test_overlaps'])})",
            "",
            "## 4. Split Distribution (Grouped Splitting)",
            "| Split | Count | Share |",
            "| --- | ---: | ---: |",
        ]
    )
    total = max(sum(split_counts.values()), 1)
    for sp in ("train", "validation", "test"):
        cnt = split_counts.get(sp, 0)
        lines.append(f"| `{sp}` | {cnt} | {cnt / total * 100:.1f}% |")

    lines.extend(
        [
            "",
            "### Category Distribution Across Splits",
            "| Task Category | Total | Train | Validation | Test |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for cat, cnt in sorted(quality_report["category_distribution"].items()):
        tr = split_cat_counts.get("train", {}).get(cat, 0)
        va = split_cat_counts.get("validation", {}).get(cat, 0)
        te = split_cat_counts.get("test", {}).get(cat, 0)
        lines.append(f"| `{cat}` | {cnt} | {tr} | {va} | {te} |")

    pstats = quality_report["prompt_length_stats"]
    lines.extend(
        [
            "",
            "## 5. Prompt Length Distribution (Characters)",
            f"- Min: {pstats['min']:.0f} | Median: {pstats['median']:.1f} | Mean: {pstats['mean']:.1f} | P95: {pstats['p95']:.1f} | Max: {pstats['max']:.0f}",
            "",
            "## 6. Known Limitations & Biases",
            "- `synthetic_deterministic_generator` items cover structured templates with randomized values; grouped splitting keeps entire template families in a single split so test accuracy measures cross-template generalization rather than template memorization.",
            "- `rajpurkar/squad` items were filtered to short contexts (`<= 950` chars) and concise answers (`<= 45` chars) so they fit safely inside conservative `num_ctx=1024..2048` budgets on CPU-only hardware.",
            "- Difficulty annotations are deterministic rule-based heuristics (`difficulty_annotation_method`) rather than calibrated IRT difficulty scores.",
            "- Unbenchmarked corpus samples remain distinct from model-performance labels (`model_performance.jsonl`).",
            "",
        ]
    )
    return "\n".join(lines)


def build_phase2_dataset(
    raw_dir: Path = Path("datasets/raw"),
    processed_dir: Path = Path("datasets/processed"),
    dev_path: Path = Path("datasets/benchmarks/dev_v1.jsonl"),
    seed: int = 42,
    refresh_public: bool = False,
) -> dict[str, Any]:
    """Run the full Phase 2 dataset construction, deduplication, splitting, and manifest export."""
    public_samples, public_metas = load_all_public_samples(
        raw_dir=raw_dir,
        dataset_version=DATASET_VERSION,
        refresh=refresh_public,
    )
    synth_samples = generate_all_synthetic_samples(
        dataset_version=DATASET_VERSION,
        seed=20261209,
    )
    raw_combined: list[DatasetSample] = public_samples + synth_samples
    dev_items = load_benchmark_dataset(dev_path) if dev_path.exists() else []

    unique_samples, quality_report = deduplicate_and_group_samples(
        raw_combined,
        near_duplicate_threshold=0.85,
        dev_items=dev_items,
    )
    split_samples = split_dataset_grouped(
        unique_samples,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=seed,
    )
    leakage_report = validate_no_split_leakage(
        split_samples,
        dev_items=dev_items,
        near_duplicate_threshold=0.85,
    )
    if not leakage_report["passed"]:
        raise RuntimeError(f"Split leakage validation failed: {leakage_report}")

    processed_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = save_dataset_samples(split_samples, processed_dir / "corpus.jsonl")
    train_samples = [s for s in split_samples if s.split == "train"]
    val_samples = [s for s in split_samples if s.split == "validation"]
    test_samples = [s for s in split_samples if s.split == "test"]

    train_path = save_dataset_samples(train_samples, processed_dir / "train.jsonl")
    val_path = save_dataset_samples(val_samples, processed_dir / "validation.jsonl")
    test_path = save_dataset_samples(test_samples, processed_dir / "test.jsonl")

    split_counts = {
        "train": len(train_samples),
        "validation": len(val_samples),
        "test": len(test_samples),
    }
    split_cat_counts = {
        "train": dict(sorted(Counter(s.task_category for s in train_samples).items())),
        "validation": dict(sorted(Counter(s.task_category for s in val_samples).items())),
        "test": dict(sorted(Counter(s.task_category for s in test_samples).items())),
    }

    q_dict = quality_report.model_dump()
    card_text = _render_dataset_card(
        dataset_version=DATASET_VERSION,
        quality_report=q_dict,
        leakage_report=leakage_report,
        public_metas=public_metas,
        split_counts=split_counts,
        split_cat_counts=split_cat_counts,
    )
    card_path = processed_dir / "dataset_card.md"
    card_path.write_text(card_text, encoding="utf-8")

    manifest = {
        "dataset_version": DATASET_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split_seed": seed,
        "public_sources": public_metas,
        "quality_report": q_dict,
        "leakage_report": leakage_report,
        "split_counts": split_counts,
        "split_category_counts": split_cat_counts,
        "files": {
            "corpus.jsonl": {"path": str(corpus_path), "sha256": _sha256_file(corpus_path)},
            "train.jsonl": {"path": str(train_path), "sha256": _sha256_file(train_path)},
            "validation.jsonl": {"path": str(val_path), "sha256": _sha256_file(val_path)},
            "test.jsonl": {"path": str(test_path), "sha256": _sha256_file(test_path)},
            "dataset_card.md": {"path": str(card_path), "sha256": _sha256_file(card_path)},
        },
    }
    manifest_path = processed_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Build RouteMind Phase 2 dataset corpus.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--refresh-public", action="store_true")
    args = parser.parse_args()

    manifest = build_phase2_dataset(seed=args.seed, refresh_public=args.refresh_public)
    print(
        json.dumps(
            {
                "dataset_version": manifest["dataset_version"],
                "quality_report": manifest["quality_report"],
                "leakage_report": manifest["leakage_report"],
                "split_counts": manifest["split_counts"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
