import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, roc_curve
from sklearn.preprocessing import label_binarize

import core

MISS_GROUPS = [(1, 2), (1, 0), (2, 1), (0, 1)]


def plot_roc_curve_fig(ename, y_test, e_probs):
    y_bin = label_binarize(y_test, classes=[0, 1, 2])
    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(3):
        fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], e_probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    fpr["micro"], tpr["micro"], _ = roc_curve(y_bin.ravel(), e_probs.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(3)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(3):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= 3.0
    fpr["macro"], tpr["macro"] = all_fpr, mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.plot(fpr["micro"], tpr["micro"], label=f"Micro-average ROC curve (AUC = {roc_auc['micro']:.3f})",
            color="deeppink", linestyle=":", linewidth=2.5)
    ax.plot(fpr["macro"], tpr["macro"], label=f"Macro-average ROC curve (AUC = {roc_auc['macro']:.3f})",
            color="navy", linestyle=":", linewidth=2.5)
    colors = ["aqua", "darkorange", "cornflowerblue"]
    labels = ["Class 0 (Normal)", "Class 1 (nTD)", "Class 2 (TD)"]
    for i, color in zip(range(3), colors):
        ax.plot(fpr[i], tpr[i], color=color, linewidth=1.8, label=f"ROC curve of {labels[i]} (AUC = {roc_auc[i]:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title(f"{ename} Receiver Operating Characteristic (ROC)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.8)
    ax.grid(alpha=0.3, linestyle="--")
    plt.tight_layout()
    fig.savefig(core.FIG_DIR / f"{ename}-RC_Mac-Micro.png", dpi=300, bbox_inches="tight")
    fig.savefig(core.FIG_DIR / f"{ename}-RC_Mac-Micro.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(ename, coef_norm, perm_mean, perm_sd):
    order = np.argsort(coef_norm)
    feats_ord = [core.FEATURES[i] for i in order]
    vals_coef = coef_norm[order]
    vals_perm = perm_mean[order] * 100.0
    errs_perm = perm_sd[order] * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw={"wspace": 0.34})
    y_pos = np.arange(len(core.FEATURES))
    ax1.barh(y_pos, vals_coef, color="#2E8B57", alpha=0.88, edgecolor="#1B4D3E", linewidth=0.6)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(feats_ord, fontsize=11)
    ax1.set_xlabel("Normalized Standardized $|\\tilde{\\beta}|$ Share", fontsize=11)
    ax1.set_title(f"{ename}: Standardized Coefficients", fontsize=11.5, fontweight="bold")
    ax1.set_xlim(0, max(vals_coef) * 1.18)
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    for i, v in enumerate(vals_coef):
        ax1.text(v + max(vals_coef) * 0.02, i, f"{v:.3f}", va="center", fontsize=9.5)

    ax2.barh(y_pos, vals_perm, xerr=errs_perm, color="#3B7A9E", alpha=0.88, edgecolor="#1F4A63", linewidth=0.6,
             capsize=3)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(feats_ord, fontsize=11)
    ax2.set_xlabel("Accuracy Drop on Permutation (%)", fontsize=11)
    ax2.set_title(f"{ename}: Permutation Importance", fontsize=11.5, fontweight="bold")
    max_x = max(np.max(vals_perm + errs_perm), 1.0) * 1.18
    ax2.set_xlim(0, max_x)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    for i, v in enumerate(vals_perm):
        ax2.text(v + errs_perm[i] + max_x * 0.015, i, f"{v:.1f}%", va="center", fontsize=9.5)

    plt.tight_layout()
    fig.savefig(core.FIG_DIR / f"{ename}-FI_green.png", dpi=300, bbox_inches="tight")
    fig.savefig(core.FIG_DIR / f"{ename}-FI_green.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix_fig(ename, cm):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
    ax.imshow(cm_pct, interpolation="nearest", cmap=plt.cm.Blues, vmin=0, vmax=100)
    ax.set_title(ename, fontsize=13, fontweight="bold", pad=8)
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(["0 (Normal)", "1 (nTD)", "2 (TD)"], fontsize=10)
    ax.set_yticklabels(["0 (Normal)", "1 (nTD)", "2 (TD)"], fontsize=10)
    ax.set_xlabel("Predicted Anemia Class", fontsize=11)
    ax.set_ylabel("True Anemia Class", fontsize=11)
    for i in range(3):
        for j in range(3):
            color = "white" if cm_pct[i, j] > 55 else "black"
            ax.text(j, i, f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)", ha="center", va="center", color=color, fontsize=11,
                    fontweight="medium")
    plt.tight_layout()
    fig.savefig(core.FIG_DIR / f"{ename}-CF_merge.png", dpi=300, bbox_inches="tight")
    fig.savefig(core.FIG_DIR / f"{ename}-CF_merge.pdf", bbox_inches="tight")
    plt.close(fig)


def ensemble_figures(s):
    fi = pd.read_csv(core.OUT_DIR / "feature_importance_inverse_brier.csv")
    for em in core.ENSEMBLE_MEMBERS:
        d = fi[fi.ensemble == em].set_index("feature").loc[core.FEATURES]
        plot_feature_importance(em, d["coef_share"].values, d["perm_acc_drop"].values, d["perm_acc_drop_sd"].values)
        p = s["ens"][em]
        plot_confusion_matrix_fig(em, np.array(core.compute_multiclass_metrics(s["y_test"], p)["confusion_matrix"]))
        plot_roc_curve_fig(em, s["y_test"], p)


def misclassified_cases(s):
    P, y, te = s["ens"]["EM1"], s["y_test"], s["test_df"]
    pred = P.argmax(1)
    cases = [i for grp in MISS_GROUPS for i in np.where((y == grp[0]) & (pred == grp[1]))[0]]
    rows = []
    for k, i in enumerate(cases, 1):
        rows.append({"case": k, "test_row": int(i + 1), "true": int(y[i]), "pred": int(pred[i]),
                     **{f: te.iloc[i][f] for f in core.FEATURES},
                     "p_Normal": P[i, 0], "p_nTD": P[i, 1], "p_TD": P[i, 2]})
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.hlines(range(3), 0, P[i] * 100, color="#B3D7F2", lw=12)
        ax.plot(P[i] * 100, range(3), "o", ms=16, color="#1A85D6")
        ax.set_yticks(range(3), [f"Class {c}" for c in range(3)], fontsize=16)
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.6, 2.4)
        ax.set_xlabel("Probability (%)", fontsize=16, color="#2C3E50")
        ax.tick_params(axis="x", labelsize=16)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        fig.savefig(core.FIG_DIR / f"MissCase{k}.png", dpi=100)
        plt.close(fig)
    core.write_csv(rows, "table_missclass_em1.csv")


def boxplot(train_df, test_df):
    plt.style.use("default")
    sns.set_style("whitegrid")
    sns.set_context("notebook", font_scale=1.1)
    colors = ["#4A90E2", "#7ED321", "#F5A623"]
    sns.set_palette(colors)
    x_data = np.vstack([train_df[core.FEATURES].values, test_df[core.FEATURES].values])
    y_data = np.hstack([train_df.Type.astype(int).values, test_df.Type.astype(int).values])
    df = pd.DataFrame(x_data, columns=core.FEATURES)
    df["Group"] = pd.Series(y_data).map({0: "Normal", 1: "nTD", 2: "TD"})

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.patch.set_facecolor("white")
    axes = axes.flatten()
    for i, param in enumerate(core.FEATURES):
        ax = axes[i]
        sns.boxplot(data=df, x="Group", y=param, hue="Group", ax=ax, palette=colors, linewidth=1.5, fliersize=3,
                    legend=False, width=0.5)
        for j, group in enumerate(["Normal", "nTD", "TD"]):
            group_data = df[df["Group"] == group][param]
            if len(group_data) > 0:
                q1, median, q3 = group_data.quantile(0.25), group_data.median(), group_data.quantile(0.75)
                ax.text(j + 0.3, median, f"{median:.1f}", ha="center", va="center", fontsize=10, color=colors[j],
                        fontweight="600", bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                                                    edgecolor=colors[j], linewidth=1, alpha=0.9))
                for q in (q1, q3):
                    ax.text(j - 0.3, q, f"{q:.1f}", ha="right", va="center", fontsize=10, color=colors[j],
                            fontweight="500", bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                                                        edgecolor=colors[j], linewidth=0.5, alpha=0.8))
        ax.set_title(f"{param}", fontsize=14, fontweight="600", color="#2C3E50", pad=15)
        ax.set_xlabel("", fontsize=14, color="#34495E")
        ax.set_ylabel(param, fontsize=11, color="#34495E")
        ax.grid(True, alpha=0.3, linestyle="-", linewidth=0.5)
        ax.set_facecolor("#FAFAFA")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#BDC3C7")
        ax.spines["bottom"].set_color("#BDC3C7")
        ax.tick_params(axis="x", labelsize=10, colors="#2C3E50")
        ax.tick_params(axis="y", labelsize=9, colors="#34495E")
    plt.suptitle("Combined Data (Train + Test)", fontsize=18, fontweight="600", color="#2C3E50", y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(core.FIG_DIR / "Boxplot.png", dpi=300, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)


def main():
    core.ensure_dirs()
    s = core.holdout_setup()
    ensemble_figures(s)
    misclassified_cases(s)
    boxplot(s["train_df"], s["test_df"])


if __name__ == "__main__":
    main()
