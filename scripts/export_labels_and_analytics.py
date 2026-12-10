"""Export Phase 2 model performance labels, routing targets, and empirical analytics."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Optional

from backend.datasets.schema import load_dataset_samples
from backend.evaluation.labels import export_labels_and_targets
from backend.evaluation.labels import ModelPerformanceLabel, RoutingTargetRecord
from benchmarks.analytics import write_analytics_report


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_export_and_analytics(
    experiment_dirs: list[Path],
    corpus_path: Path,
    processed_dir: Path,
    analytics_dir: Path,
    candidate_models: list[str],
    min_available_ram_mb: Optional[float] = 2048.0,
    max_sampled_ram_mb: Optional[float] = None,
) -> dict:
    export_res = export_labels_and_targets(
        experiment_dirs=experiment_dirs,
        corpus_path=corpus_path,
        processed_dir=processed_dir,
        candidate_models=candidate_models,
        min_available_ram_mb=min_available_ram_mb,
        max_sampled_ram_mb=max_sampled_ram_mb,
    )

    samples = load_dataset_samples(corpus_path)
    samples_by_id = {s.sample_id: s for s in samples}

    labels = [
        ModelPerformanceLabel.model_validate_json(line)
        for line in Path(export_res["model_performance_path"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    targets = [
        RoutingTargetRecord.model_validate_json(line)
        for line in Path(export_res["routing_targets_path"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    analytics_res = write_analytics_report(
        labels=labels,
        targets=targets,
        samples_by_id=samples_by_id,
        output_dir=analytics_dir,
    )

    # Update dataset_manifest.json with label checksums & benchmark coverage
    manifest_path = processed_dir / "dataset_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["benchmark_labels_summary"] = {
            "experiment_dirs": [str(d) for d in experiment_dirs],
            "candidate_models": candidate_models,
            "benchmarked_sample_count": export_res["benchmarked_sample_count"],
            "unbenchmarked_sample_count": export_res["unbenchmarked_sample_count"],
            "model_performance_rows": export_res["model_performance_rows"],
            "routing_target_rows": export_res["routing_target_rows"],
        }
        perf_p = Path(export_res["model_performance_path"])
        tgt_p = Path(export_res["routing_targets_path"])
        manifest["files"]["model_performance.jsonl"] = {
            "path": str(perf_p),
            "sha256": _sha256_file(perf_p),
        }
        manifest["files"]["routing_targets.jsonl"] = {
            "path": str(tgt_p),
            "sha256": _sha256_file(tgt_p),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {"export": export_res, "analytics": analytics_res}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export Phase 2 training labels, routing targets, and cross-model analytics."
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        type=Path,
        required=True,
        help="One or more experiment directories under results/.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Candidate models expected for comparable routing targets.",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("datasets/processed/corpus.jsonl"),
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("datasets/processed"),
    )
    parser.add_argument(
        "--analytics-dir",
        type=Path,
        default=Path("results/analytics_latest"),
    )
    parser.add_argument(
        "--min-available-ram-mb",
        type=float,
        default=2048.0,
    )
    parser.add_argument(
        "--max-sampled-ram-mb",
        type=float,
        default=None,
    )
    args = parser.parse_args()

    out = run_export_and_analytics(
        experiment_dirs=args.experiments,
        corpus_path=args.corpus,
        processed_dir=args.processed_dir,
        analytics_dir=args.analytics_dir,
        candidate_models=args.models,
        min_available_ram_mb=args.min_available_ram_mb,
        max_sampled_ram_mb=args.max_sampled_ram_mb,
    )
    print(
        json.dumps(
            {
                "export": out["export"],
                "report_md": out["analytics"]["report_md"],
                "summary_json": out["analytics"]["summary_json"],
                "plots": out["analytics"]["plots"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
