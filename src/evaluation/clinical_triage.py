"""Clinical rehabilitation evaluation metrics, Conformal 3-Zone Triage, Calibration, and DCA."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple
import os
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    recall_score,
    roc_auc_score,
)

# Avoid non-writable ~/.matplotlib warnings inside sandboxed environments
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def compute_icc_2_1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute two-way random effects, absolute agreement, single-measure ICC(2,1)."""
    data = np.column_stack([y_true, y_pred]).astype(np.float64)
    n, k = data.shape
    if n < 3:
        return float("nan")
    grand_mean = np.mean(data)
    row_means = np.mean(data, axis=1)
    col_means = np.mean(data, axis=0)

    ss_total = np.sum((data - grand_mean) ** 2)
    ss_rows = k * np.sum((row_means - grand_mean) ** 2)
    ss_cols = n * np.sum((col_means - grand_mean) ** 2)
    ss_err = ss_total - ss_rows - ss_cols

    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_err = ss_err / ((n - 1) * (k - 1))

    denom = ms_rows + (k - 1) * ms_err + (k / n) * (ms_cols - ms_err)
    return float((ms_rows - ms_err) / max(denom, 1e-12))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) for binary probabilities."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b_low, b_high in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= b_low) & (y_prob < b_high if b_high < 1.0 else y_prob <= b_high)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray, y_unc: np.ndarray) -> Dict[str, float]:
    """Compute clinical regression metrics + normalized conformal interval coverage."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    rho = float(spearmanr(y_true, y_pred).statistic)
    icc = compute_icc_2_1(y_true, y_pred)

    # Split-free cross-conformal proxy via scaled residual quantile (90% nominal coverage)
    norm_res = np.abs(y_true - y_pred) / np.maximum(y_unc, 1e-3)
    q90 = float(np.quantile(norm_res, 0.90))
    half_width = q90 * np.maximum(y_unc, 1e-3)
    picp90 = float(np.mean(np.abs(y_true - y_pred) <= half_width))
    mean_width90 = float(np.mean(2.0 * half_width))

    return {
        "MAE_MAD": round(mae, 3),
        "RMSE": round(rmse, 3),
        "Spearman_rho": round(rho, 3),
        "ICC_2_1": round(icc, 3),
        "Conformal_PICP90": round(picp90, 3),
        "Conformal_Width90": round(mean_width90, 3),
    }


def evaluate_classification(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """Compute clinical movement quality classification + calibration metrics."""
    y_hat = (y_prob >= threshold).astype(int)
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    # Treat class 0 (incorrect/compensatory movement) as the clinically high-risk event
    incorrect_recall = float(recall_score(y_true == 0, y_hat == 0, zero_division=0))
    pr_auc_incorrect = float(average_precision_score(y_true == 0, 1.0 - y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    macro_f1 = float(f1_score(y_true, y_hat, average="macro", zero_division=0))
    brier = float(brier_score_loss(y_true, y_prob))
    ece = compute_ece(y_true, y_prob)

    return {
        "ROC_AUC": round(auc, 3),
        "PR_AUC_Incorrect": round(pr_auc_incorrect, 3),
        "Macro_F1": round(macro_f1, 3),
        "Incorrect_Recall": round(incorrect_recall, 3),
        "Brier": round(brier, 3),
        "ECE": round(ece, 3),
    }


def evaluate_three_zone_triage(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_unc: np.ndarray,
    task: str = "classification",
    uncertainty_quantile: float = 0.80,
) -> Dict[str, float]:
    """Evaluate uncertainty-aware 3-zone telerehabilitation triage.

    Zone 3 (High Uncertainty / Escalate to Therapist): top (1 - uncertainty_quantile) most uncertain cases.
    Zone 1 & 2 (Auto-handled): Safe Home Continuation vs Automated Compensation Feedback.
    """
    unc_thresh = float(np.quantile(y_unc, uncertainty_quantile))
    escalated = y_unc >= unc_thresh
    auto_mask = ~escalated

    if task == "regression":
        err_all = float(mean_absolute_error(y_true, y_pred))
        err_auto = float(mean_absolute_error(y_true[auto_mask], y_pred[auto_mask]))
        err_esc = float(mean_absolute_error(y_true[escalated], y_pred[escalated]))
        return {
            "Therapist_Workload_Saved_pct": round(100.0 * float(np.mean(auto_mask)), 1),
            "MAE_All": round(err_all, 3),
            "MAE_AutoHandled": round(err_auto, 3),
            "MAE_Escalated": round(err_esc, 3),
            "Error_Reduction_pct": round(100.0 * (err_all - err_auto) / max(err_all, 1e-6), 1),
        }

    # Classification: risk of incorrect/compensatory execution = 1 - p(correct)
    p_err = 1.0 - y_pred
    y_is_err = (y_true == 0).astype(int)
    zone_auto_safe = auto_mask & (p_err < 0.35)
    zone_auto_feedback = auto_mask & (p_err >= 0.35)
    missed_comp_rate_auto_safe = float(np.mean(y_is_err[zone_auto_safe])) if np.any(zone_auto_safe) else 0.0
    overall_acc_auto = float(np.mean(((y_pred >= 0.5).astype(int) == y_true)[auto_mask]))
    overall_acc_all = float(np.mean((y_pred >= 0.5).astype(int) == y_true))

    return {
        "Zone1_SafeHome_pct": round(100.0 * float(np.mean(zone_auto_safe)), 1),
        "Zone2_AutoFeedback_pct": round(100.0 * float(np.mean(zone_auto_feedback)), 1),
        "Zone3_TherapistReview_pct": round(100.0 * float(np.mean(escalated)), 1),
        "Missed_Comp_in_SafeZone_pct": round(100.0 * missed_comp_rate_auto_safe, 2),
        "Acc_All": round(overall_acc_all, 3),
        "Acc_AutoHandled": round(overall_acc_auto, 3),
    }


def compute_decision_curve(
    y_event: np.ndarray,
    p_event: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Decision Curve Analysis (DCA) net benefit for triggering clinical intervention."""
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.70, 50)
    n = len(y_event)
    prev = float(np.mean(y_event))
    nb_model = np.zeros_like(thresholds)
    nb_all = np.zeros_like(thresholds)
    nb_none = np.zeros_like(thresholds)

    for idx, pt in enumerate(thresholds):
        w = pt / (1.0 - pt)
        pred_pos = p_event >= pt
        tp = float(np.sum(pred_pos & (y_event == 1)))
        fp = float(np.sum(pred_pos & (y_event == 0)))
        nb_model[idx] = (tp / n) - (fp / n) * w
        nb_all[idx] = prev - (1.0 - prev) * w
    return thresholds, nb_model, nb_all, nb_none


def plot_bland_altman(y_true: np.ndarray, y_pred: np.ndarray, title: str, out_path: Path) -> None:
    """Save publication-grade Bland-Altman clinical agreement plot."""
    mean_vals = 0.5 * (y_true + y_pred)
    diffs = y_pred - y_true
    bias = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1))
    loa_hi, loa_lo = bias + 1.96 * sd, bias - 1.96 * sd

    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=220)
    ax.scatter(mean_vals, diffs, alpha=0.65, s=26, color="#2563EB", edgecolors="white", linewidth=0.4)
    ax.axhline(bias, color="#111827", linestyle="-", linewidth=1.4, label=f"Mean bias = {bias:+.2f}")
    ax.axhline(loa_hi, color="#DC2626", linestyle="--", linewidth=1.2, label=f"+1.96 SD = {loa_hi:+.2f}")
    ax.axhline(loa_lo, color="#DC2626", linestyle="--", linewidth=1.2, label=f"-1.96 SD = {loa_lo:+.2f}")
    ax.set_xlabel("Mean of Clinician Score and Predicted Score")
    ax.set_ylabel("Predicted - Clinician Score")
    ax.set_title(title)
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_dca_and_calibration(
    y_event: np.ndarray,
    p_event: np.ndarray,
    title: str,
    out_path: Path,
) -> None:
    """Save side-by-side Reliability Calibration Diagram and Decision Curve Analysis (DCA)."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=220)

    # Panel A: Calibration reliability curve
    ax0 = axes[0]
    bins = np.linspace(0.0, 1.0, 9)
    bin_x, bin_y = [], []
    for b_lo, b_hi in zip(bins[:-1], bins[1:]):
        m = (p_event >= b_lo) & (p_event <= b_hi if b_hi == 1.0 else p_event < b_hi)
        if np.sum(m) >= 3:
            bin_x.append(float(np.mean(p_event[m])))
            bin_y.append(float(np.mean(y_event[m])))
    ax0.plot([0, 1], [0, 1], "k--", linewidth=1.1, label="Perfect calibration")
    ax0.plot(bin_x, bin_y, "o-", color="#2563EB", linewidth=1.8, markersize=5.5, label="Dual-Stream Model")
    ax0.set_xlabel("Predicted Probability of Compensatory Error")
    ax0.set_ylabel("Observed Frequency")
    ax0.set_title("A. Probability Calibration")
    ax0.legend(fontsize=8.5)
    ax0.grid(alpha=0.25)

    # Panel B: Decision Curve Analysis
    ax1 = axes[1]
    th, nb_m, nb_all, nb_none = compute_decision_curve(y_event, p_event)
    ax1.plot(th, nb_m, color="#059669", linewidth=2.0, label="Model-Guided Triage")
    ax1.plot(th, nb_all, color="#DC2626", linestyle="--", linewidth=1.3, label="Therapist Reviews All")
    ax1.plot(th, nb_none, color="#6B7280", linestyle=":", linewidth=1.3, label="Review None")
    ax1.set_ylim(bottom=-0.05, top=max(float(np.max(nb_m)) + 0.08, 0.35))
    ax1.set_xlabel("Clinical Risk Threshold Probability")
    ax1.set_ylabel("Net Benefit")
    ax1.set_title("B. Decision Curve Analysis (Telerehab Triage)")
    ax1.legend(fontsize=8.5)
    ax1.grid(alpha=0.25)

    fig.suptitle(title, fontsize=11, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def evaluate_multiclass(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    y_unc: np.ndarray,
    class_names: list[str],
    uncertainty_quantile: float = 0.80,
) -> Dict[str, float]:
    """Evaluate 4-class stroke compensation detection + calibration + 3-zone triage."""
    y_hat = np.argmax(y_probs, axis=1)
    macro_f1 = float(f1_score(y_true, y_hat, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_hat, average="weighted", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_hat))
    acc_all = float(np.mean(y_hat == y_true))

    # Any-compensation detection (class != 0) clinical safety AUC & calibration
    y_any_comp = (y_true != 0).astype(int)
    p_any_comp = 1.0 - y_probs[:, 0]
    any_comp_auc = float(roc_auc_score(y_any_comp, p_any_comp)) if len(np.unique(y_any_comp)) == 2 else float("nan")
    any_comp_recall = float(recall_score(y_any_comp, (y_hat != 0).astype(int), zero_division=0))
    ece_comp = compute_ece(y_any_comp, p_any_comp)
    brier_comp = float(brier_score_loss(y_any_comp, p_any_comp))

    # 3-zone triage via normalized entropy uncertainty
    unc_th = float(np.quantile(y_unc, uncertainty_quantile))
    auto_mask = y_unc < unc_th
    acc_auto = float(np.mean((y_hat == y_true)[auto_mask])) if np.any(auto_mask) else acc_all
    f1_auto = float(f1_score(y_true[auto_mask], y_hat[auto_mask], average="macro", zero_division=0)) if np.any(auto_mask) else macro_f1

    out: Dict[str, float] = {
        "Macro_F1": round(macro_f1, 3),
        "Weighted_F1": round(weighted_f1, 3),
        "Bal_Acc": round(bal_acc, 3),
        "AnyComp_AUC": round(any_comp_auc, 3),
        "AnyComp_Recall": round(any_comp_recall, 3),
        "Brier_Comp": round(brier_comp, 3),
        "ECE_Comp": round(ece_comp, 3),
        "Acc_All": round(acc_all, 3),
        "Acc_Auto80": round(acc_auto, 3),
        "MacroF1_Auto80": round(f1_auto, 3),
    }
    recalls = recall_score(y_true, y_hat, labels=list(range(len(class_names))), average=None, zero_division=0)
    for cname, rec in zip(class_names, recalls):
        out[f"Rec_{cname}"] = round(float(rec), 3)
    return out


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred_cls: np.ndarray,
    class_names: list[str],
    title: str,
    out_path: Path,
) -> None:
    """Save normalized clinical confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred_cls, labels=list(range(len(class_names))))
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(5.8, 4.8), dpi=220)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=20, ha="right")
    ax.set_yticklabels(class_names)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = cm_norm[i, j]
            cnt = cm[i, j]
            color = "white" if val > 0.55 else "#111827"
            ax.text(j, i, f"{val*100:.1f}%\n({cnt})", ha="center", va="center", color=color, fontsize=8.5)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Ground-Truth Clinical Class")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
