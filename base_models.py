import numpy as np

import core

METRICS = ["overall_accuracy", "macro_ovr_accuracy", "macro_precision", "macro_sensitivity", "macro_specificity",
           "macro_f1", "macro_yi", "macro_ovr_mcc", "multiclass_mcc", "macro_mean_ovr_roc_auc", "micro_roc_auc",
           "brier_score"]


def main():
    core.ensure_dirs()
    _, _, X_train, y_train, X_test, y_test = core.load_data()
    weights = core.fit_members(X_train, y_train)
    boot = core.stratified_bootstrap_indices(y_test)
    rows = []
    for name, loss, opt, reg in core.MODEL_CONFIGS:
        probs = core.predict_from_weights(X_test, *weights[name])
        pt = core.compute_multiclass_metrics(y_test, probs)
        store = {k: [] for k in METRICS}
        for idx in boot:
            bm = core.compute_multiclass_metrics_fast(y_test[idx], probs[idx])
            for k in METRICS:
                store[k].append(bm[k])
        row = {"Model": name, "Loss": loss, "Optimizer": opt, "Regularization": reg, "Correct": pt["correct"],
               "Total": pt["n"], "W_L2_Norm": float(np.sqrt(np.sum(weights[name][0] ** 2)))}
        for k in METRICS:
            lo, hi = core.ci_bounds(store[k])
            row[k] = pt[k]
            row[f"{k}_ci_lo"] = lo
            row[f"{k}_ci_hi"] = hi
        rows.append(row)
    df = core.write_csv(rows, "table_M1_M12.csv")
    print(df[["Model", "Correct", "overall_accuracy", "macro_f1", "brier_score"]].to_string(index=False))


if __name__ == "__main__":
    main()
