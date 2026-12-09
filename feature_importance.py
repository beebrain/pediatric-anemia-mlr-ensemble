import numpy as np
import pandas as pd

import core


def permutation_importance(X, y, member_weights, w, n_repeats=100, seed=42):
    rng = np.random.RandomState(seed)

    def evaluate(X_mat):
        p = np.tensordot(w, np.stack([core.predict_from_weights(X_mat, W, b) for W, b in member_weights]), axes=1)
        m = core.compute_multiclass_metrics(y, p)
        return m["overall_accuracy"], m["macro_f1"]

    base_acc, base_f1 = evaluate(X)
    out = {}
    for j, f in enumerate(core.FEATURES):
        acc_drops, f1_drops = [], []
        X_perm = X.copy()
        for _ in range(n_repeats):
            X_perm[:, j] = rng.permutation(X[:, j])
            p_acc, p_f1 = evaluate(X_perm)
            acc_drops.append(base_acc - p_acc)
            f1_drops.append(base_f1 - p_f1)
        out[f] = (float(np.mean(acc_drops)), float(np.std(acc_drops, ddof=1)),
                  float(np.mean(f1_drops)), float(np.std(f1_drops, ddof=1)))
    return out


def compute_vif(X_df):
    X = X_df.values.astype(np.float64)
    X_std = (X - X.mean(axis=0)) / X.std(axis=0)
    return np.diag(np.linalg.inv(np.corrcoef(X_std, rowvar=False)))


def importance(s):
    rows = []
    for em, members in core.ENSEMBLE_MEMBERS.items():
        w = s["ib_weights"][em]
        mw = [s["weights"][m] for m in members]
        Wc = np.tensordot(w, np.stack([W - W.mean(axis=0, keepdims=True) for W, _ in mw]), axes=1)
        share = np.abs(Wc).sum(axis=0)
        share = share / share.sum()
        perm = permutation_importance(s["X_test"], s["y_test"], mw, w)
        for j, f in enumerate(core.FEATURES):
            rows.append({"ensemble": em, "feature": f, "coef_share": share[j], "beta_Normal": Wc[0, j],
                         "beta_nTD": Wc[1, j], "beta_TD": Wc[2, j], "perm_acc_drop": perm[f][0],
                         "perm_acc_drop_sd": perm[f][1], "perm_f1_drop": perm[f][2], "perm_f1_drop_sd": perm[f][3]})
    core.write_csv(rows, "feature_importance_inverse_brier.csv")


def collinearity(train_df):
    core.write_csv({"feature": core.FEATURES, "vif": compute_vif(train_df[core.FEATURES])}, "vif_train.csv")
    train_df[core.FEATURES].corr().to_csv(core.OUT_DIR / "correlation_matrix_train.csv")


def cohort(train_df, test_df):
    full = pd.concat([train_df, test_df], ignore_index=True)
    rows = []
    for c in range(3):
        sub = full[full["Type"] == c]
        for f in core.FEATURES:
            rows.append({"class": core.CLASS_NAMES[c], "n": len(sub), "pct_of_cohort": len(sub) / len(full) * 100,
                         "feature": f, "median": float(np.median(sub[f])), "q1": float(np.percentile(sub[f], 25)),
                         "q3": float(np.percentile(sub[f], 75)), "min": float(np.min(sub[f])),
                         "max": float(np.max(sub[f]))})
    core.write_csv(rows, "table_cohort_desc.csv")
    hb = {c: full.loc[full["Type"] == c, "Hb"].values for c in range(3)}
    counts = {
        "N": len(full), "train_n": len(train_df), "test_n": len(test_df),
        "train_by_class": {core.CLASS_NAMES[c]: int(np.sum(train_df["Type"] == c)) for c in range(3)},
        "test_by_class": {core.CLASS_NAMES[c]: int(np.sum(test_df["Type"] == c)) for c in range(3)},
        "test_age_le_6": int(np.sum(test_df["Age"] <= 6.0)), "test_age_gt_6": int(np.sum(test_df["Age"] > 6.0)),
        "TD_Hb_below_7": int(np.sum(hb[2] < 7.0)), "nTD_Hb_below_9": int(np.sum(hb[1] < 9.0)),
        "nTD_Hb_at_least_11_5": int(np.sum(hb[1] >= 11.5)),
    }
    core.write_json(counts, "cohort_counts.json")


def main():
    core.ensure_dirs()
    s = core.holdout_setup()
    importance(s)
    collinearity(s["train_df"])
    cohort(s["train_df"], s["test_df"])


if __name__ == "__main__":
    main()
