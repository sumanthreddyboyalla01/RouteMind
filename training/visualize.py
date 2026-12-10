"""Real-data visualization suite for Phase 3 training, calibration, routing, and ablations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save_fig_and_data(fig: plt.Figure, png_path: Path, data_payload: dict[str, Any]) -> str:
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    data_path = png_path.with_suffix(".data.json")
    data_path.write_text(json.dumps(data_payload, indent=2), encoding="utf-8")
    return str(png_path)


def generate_phase3_plots(
    output_dir: Path,
    split_label: str,
    history: Sequence[dict[str, Any]],
    head_eval: dict[str, Any],
    strategy_results: Sequence[dict[str, Any]],
    ablation_results: Sequence[dict[str, Any]],
) -> dict[str, str]:
    """Render all Task R plots strictly from recorded experimental arrays."""
    plots_dir = Path(output_dir) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    # 1. Training vs Validation Loss
    if history:
        epochs = [h["epoch"] for h in history]
        tr_tot = [h["train_loss"] for h in history]
        va_tot = [h["val_loss"] for h in history]
        tr_q = [h["train_loss_quality"] for h in history]
        va_q = [h["val_loss_quality"] for h in history]

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        axes[0].plot(epochs, tr_tot, label="Train Total", linewidth=2)
        axes[0].plot(epochs, va_tot, label="Val Total", linewidth=2, linestyle="--")
        axes[0].set_title("Multi-Task Total Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Weighted Loss")
        axes[0].grid(alpha=0.3)
        axes[0].legend()

        axes[1].plot(epochs, tr_q, label="Train Quality BCE", linewidth=2)
        axes[1].plot(epochs, va_q, label="Val Quality BCE", linewidth=2, linestyle="--")
        axes[1].set_title("Quality Head BCE Loss")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("BCE Loss")
        axes[1].grid(alpha=0.3)
        axes[1].legend()

        paths["loss_curves"] = _save_fig_and_data(
            fig,
            plots_dir / "loss_curves.png",
            {"split": "train_vs_validation", "history": list(history)},
        )

    qh = head_eval.get("quality_head", {})
    # 2. Quality Confusion Matrix
    cm = qh.get("confusion_matrix_tn_fp_fn_tp")
    if cm:
        arr = np.asarray(cm, dtype=int)
        fig, ax = plt.subplots(figsize=(5.0, 4.4))
        im = ax.imshow(arr, cmap="Blues")
        fig.colorbar(im, ax=ax)
        ax.set_xticks([0, 1], labels=["Pred Incorrect (0)", "Pred Correct (1)"])
        ax.set_yticks([0, 1], labels=["True Incorrect (0)", "True Correct (1)"])
        ax.set_title(f"Quality Head Confusion Matrix ({split_label})")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(arr[i, j]), ha="center", va="center", color="black", fontsize=12)
        paths["confusion_matrix"] = _save_fig_and_data(
            fig,
            plots_dir / f"confusion_matrix_{split_label}.png",
            {"split": split_label, "confusion_matrix": cm},
        )

    # 3. ROC and Precision-Recall Curves
    roc = qh.get("roc_curve") or {}
    pr = qh.get("pr_curve") or {}
    if roc.get("fpr") and pr.get("recall"):
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
        axes[0].plot(roc["fpr"], roc["tpr"], label=f"AUC={qh.get('roc_auc', 0):.3f}", linewidth=2)
        axes[0].plot([0, 1], [0, 1], linestyle=":", color="gray")
        axes[0].set_title(f"Quality ROC Curve ({split_label})")
        axes[0].set_xlabel("False Positive Rate")
        axes[0].set_ylabel("True Positive Rate")
        axes[0].grid(alpha=0.3)
        axes[0].legend()

        axes[1].plot(pr["recall"], pr["precision"], label=f"PR-AUC={qh.get('pr_auc', 0):.3f}", linewidth=2, color="tab:green")
        axes[1].set_title(f"Quality Precision-Recall ({split_label})")
        axes[1].set_xlabel("Recall")
        axes[1].set_ylabel("Precision")
        axes[1].grid(alpha=0.3)
        axes[1].legend()

        paths["roc_pr_curves"] = _save_fig_and_data(
            fig,
            plots_dir / f"roc_pr_{split_label}.png",
            {"split": split_label, "roc_auc": qh.get("roc_auc"), "pr_auc": qh.get("pr_auc"), "roc": roc, "pr": pr},
        )

    # 4. Calibration Reliability Diagram (Pre vs Post Scaling)
    cal_raw = qh.get("calibration_raw") or {}
    cal_post = qh.get("calibration_calibrated") or {}
    if cal_raw.get("reliability_bins") and cal_post.get("reliability_bins"):
        fig, ax = plt.subplots(figsize=(5.8, 4.8))
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")
        for label, cal in [("Uncalibrated", cal_raw), ("Temp-Scaled", cal_post)]:
            pts = [b for b in cal["reliability_bins"] if b["count"] > 0]
            if pts:
                xs = [b["mean_confidence"] for b in pts]
                ys = [b["empirical_accuracy"] for b in pts]
                ax.plot(xs, ys, marker="o", linewidth=2, label=f"{label} (ECE={cal['ece']:.3f})")
        ax.set_title(f"Reliability Diagram ({split_label})")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Observed Empirical Accuracy")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.grid(alpha=0.3)
        ax.legend()
        paths["calibration_reliability"] = _save_fig_and_data(
            fig,
            plots_dir / f"calibration_reliability_{split_label}.png",
            {"split": split_label, "raw": cal_raw, "calibrated": cal_post},
        )

    # 5. Predicted vs Observed Latency
    lh = head_eval.get("latency_head", {})
    if lh.get("y_true_ms") and lh.get("y_pred_ms"):
        yt = np.asarray(lh["y_true_ms"], dtype=float)
        yp = np.asarray(lh["y_pred_ms"], dtype=float)
        fig, ax = plt.subplots(figsize=(5.8, 4.8))
        ax.scatter(yt, yp, alpha=0.55, s=22)
        lim = max(100.0, float(np.percentile(np.concatenate([yt, yp]), 98)))
        ax.plot([0, lim], [0, lim], linestyle="--", color="red", label="Ideal y=x")
        ax.set_xlim(0, lim * 1.05)
        ax.set_ylim(0, lim * 1.05)
        ax.set_title(f"Latency Pred vs Obs ({split_label}, MAE={lh['mae_ms']:.0f}ms)")
        ax.set_xlabel("Observed Latency (ms)")
        ax.set_ylabel("Predicted Latency (ms)")
        ax.grid(alpha=0.3)
        ax.legend()
        paths["latency_pred_vs_obs"] = _save_fig_and_data(
            fig,
            plots_dir / f"latency_pred_vs_obs_{split_label}.png",
            {"split": split_label, "mae_ms": lh["mae_ms"], "rmse_ms": lh["rmse_ms"], "y_true_ms": lh["y_true_ms"], "y_pred_ms": lh["y_pred_ms"]},
        )

    # 6. Predicted vs Observed Private Memory
    mh = head_eval.get("memory_head", {})
    if mh.get("y_true_mb") and mh.get("y_pred_mb"):
        yt = np.asarray(mh["y_true_mb"], dtype=float)
        yp = np.asarray(mh["y_pred_mb"], dtype=float)
        fig, ax = plt.subplots(figsize=(5.8, 4.8))
        ax.scatter(yt, yp, alpha=0.55, s=22, color="tab:purple")
        lo = float(min(np.min(yt), np.min(yp))) * 0.9
        hi = float(max(np.max(yt), np.max(yp))) * 1.05
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="red", label="Ideal y=x")
        ax.set_title(f"Process-Tree Private Memory Pred vs Obs ({split_label}, MAE={mh['mae_mb']:.0f}MB)")
        ax.set_xlabel("Observed Private Memory (MB)")
        ax.set_ylabel("Predicted Private Memory (MB)")
        ax.grid(alpha=0.3)
        ax.legend()
        paths["memory_pred_vs_obs"] = _save_fig_and_data(
            fig,
            plots_dir / f"memory_pred_vs_obs_{split_label}.png",
            {"split": split_label, "mae_mb": mh["mae_mb"], "rmse_mb": mh["rmse_mb"], "y_true_mb": mh["y_true_mb"], "y_pred_mb": mh["y_pred_mb"]},
        )

    # 7 & 8. Strategy Comparison, Trade-offs & Model Selections
    if strategy_results:
        names = [s["strategy"] for s in strategy_results]
        accs = [(s.get("end_to_end_accuracy") or 0.0) * 100.0 for s in strategy_results]
        lats = [s.get("mean_selected_latency_ms") or 0.0 for s in strategy_results]
        mems = [s.get("mean_selected_memory_mb") or 0.0 for s in strategy_results]
        covs = [(s.get("coverage") or 0.0) * 100.0 for s in strategy_results]

        fig, ax = plt.subplots(figsize=(9.5, 4.6))
        y_pos = np.arange(len(names))
        ax.barh(y_pos, accs, color="steelblue")
        ax.set_yticks(y_pos, labels=names)
        ax.invert_yaxis()
        ax.set_xlabel("End-to-End Correctness (%)")
        ax.set_title(f"Routing Strategy Accuracy Comparison ({split_label})")
        ax.grid(axis="x", alpha=0.3)
        paths["baseline_accuracy"] = _save_fig_and_data(
            fig,
            plots_dir / f"baseline_comparison_{split_label}.png",
            {"split": split_label, "strategies": list(strategy_results)},
        )

        # Trade-offs: Accuracy vs Latency & Accuracy vs Memory & Accuracy vs Coverage
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
        for nm, a, l, m, c in zip(names, accs, lats, mems, covs):
            axes[0].scatter(l, a, s=55)
            axes[0].annotate(nm, (l, a), fontsize=7, xytext=(4, 2), textcoords="offset points")
            axes[1].scatter(m, a, s=55, color="tab:orange")
            axes[1].annotate(nm, (m, a), fontsize=7, xytext=(4, 2), textcoords="offset points")
            axes[2].scatter(c, a, s=55, color="tab:green")
            axes[2].annotate(nm, (c, a), fontsize=7, xytext=(4, 2), textcoords="offset points")
        axes[0].set_title("Accuracy vs Mean Latency")
        axes[0].set_xlabel("Mean Selected Latency (ms)")
        axes[0].set_ylabel("E2E Accuracy (%)")
        axes[0].grid(alpha=0.3)
        axes[1].set_title("Accuracy vs Mean Private Memory")
        axes[1].set_xlabel("Mean Selected Private RAM (MB)")
        axes[1].grid(alpha=0.3)
        axes[2].set_title("Accuracy vs Query Coverage")
        axes[2].set_xlabel("Coverage (%)")
        axes[2].grid(alpha=0.3)
        paths["tradeoffs"] = _save_fig_and_data(
            fig,
            plots_dir / f"tradeoffs_{split_label}.png",
            {"split": split_label, "points": [{"strategy": n, "acc_pct": a, "lat_ms": l, "mem_mb": m, "cov_pct": c} for n, a, l, m, c in zip(names, accs, lats, mems, covs)]},
        )

        # Model selection stacked bar
        fig, ax = plt.subplots(figsize=(9.5, 4.6))
        s_05 = [s["model_selections"].get("qwen2.5:0.5b", 0) for s in strategy_results]
        s_15 = [s["model_selections"].get("qwen2.5:1.5b", 0) for s in strategy_results]
        s_ab = [s.get("abstained_queries", 0) for s in strategy_results]
        x = np.arange(len(names))
        ax.bar(x, s_05, label="qwen2.5:0.5b")
        ax.bar(x, s_15, bottom=s_05, label="qwen2.5:1.5b")
        ax.bar(x, s_ab, bottom=np.array(s_05) + np.array(s_15), label="Abstain", color="lightgray")
        ax.set_xticks(x, labels=names, rotation=30, ha="right")
        ax.set_ylabel("Query Count")
        ax.set_title(f"Model Selection Distribution ({split_label})")
        ax.legend()
        paths["selection_distribution"] = _save_fig_and_data(
            fig,
            plots_dir / f"selection_distribution_{split_label}.png",
            {"split": split_label, "qwen05": s_05, "qwen15": s_15, "abstain": s_ab, "names": names},
        )

    # 9. Ablation Comparison
    if ablation_results:
        a_names = [a["ablation"] for a in ablation_results]
        a_aucs = [a.get("roc_auc") or 0.0 for a in ablation_results]
        a_accs = [(a.get("e2e_accuracy_no_abstain") or 0.0) * 100.0 for a in ablation_results]
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
        y_pos = np.arange(len(a_names))
        axes[0].barh(y_pos, a_aucs, color="teal")
        axes[0].set_yticks(y_pos, labels=a_names)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Quality ROC-AUC")
        axes[0].set_title(f"Ablation: Quality ROC-AUC ({split_label})")
        axes[0].grid(axis="x", alpha=0.3)

        axes[1].barh(y_pos, a_accs, color="slateblue")
        axes[1].set_yticks(y_pos, labels=a_names)
        axes[1].invert_yaxis()
        axes[1].set_xlabel("Routing E2E Accuracy (%)")
        axes[1].set_title(f"Ablation: Routing Accuracy ({split_label})")
        axes[1].grid(axis="x", alpha=0.3)
        paths["ablation_comparison"] = _save_fig_and_data(
            fig,
            plots_dir / f"ablation_comparison_{split_label}.png",
            {"split": split_label, "ablations": list(ablation_results)},
        )

    return paths
