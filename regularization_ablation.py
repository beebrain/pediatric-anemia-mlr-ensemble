import numpy as np
import pandas as pd

import core

LAMBDAS = [0.0, 5e-4, 1e-3, 5e-3, 1e-2]


def ablation_metrics(pt):
    pc = pt["per_class"]
    return {
        "Overall_Acc_Pct": round(pt["overall_accuracy"] * 100, 2),
        "Macro_Precision_Pct": round(pt["macro_precision"] * 100, 1),
        "Macro_Sensitivity_Pct": round(pt["macro_sensitivity"] * 100, 1),
        "Macro_Specificity_Pct": round(pt["macro_specificity"] * 100, 1),
        "Macro_F1_Pct": round(pt["macro_f1"] * 100, 1),
        "MCC_Pct": round(pt["multiclass_mcc"] * 100, 1),
        "Mean_OvR_AUC_Pct": round(pt["macro_mean_ovr_roc_auc"] * 100, 1),
        "nTD_Sens_Pct": round(pc[1]["sensitivity"] * 100, 1),
        "TD_Sens_Pct": round(pc[2]["sensitivity"] * 100, 1),
        "Brier": round(pt["brier_score"], 4),
    }


def best_penalized(rows, lam, loss):
    cands = [r for r in rows if r["Loss"] == loss and (lam == 0.0 or r["Reg"] != "none")]
    return sorted(cands, key=lambda r: (-r["Overall_Acc_Pct"], -r["Macro_F1_Pct"], r["Brier"]))[0]


def main():
    core.ensure_dirs()
    train_df, _, X_train, y_train, X_test, y_test = core.load_data()
    X_raw = core.raw_features(train_df)
    supp_rows, main_rows, weight_rows = [], [], []
    for lam in LAMBDAS:
        mods = core.fit_members(X_train, y_train, lam)
        probs64, probs32, base_rows = {}, {}, []
        for name, loss, opt, reg in core.MODEL_CONFIGS:
            W, b = mods[name]
            probs64[name] = core.predict_float64(X_test, W, b)
            probs32[name] = core.predict_from_weights(X_test, W, b)
            base_rows.append({"Lambda": lam, "Model": name, "Loss": loss, "Optimizer": opt, "Reg": reg,
                              **ablation_metrics(core.compute_multiclass_metrics(y_test, probs64[name])),
                              "W_L1_Norm": round(float(np.sum(np.abs(W))), 3),
                              "W_L2_Norm": round(float(np.sqrt(np.sum(W ** 2))), 3)})
        supp_rows += base_rows
        for em, members in core.ENSEMBLE_MEMBERS.items():
            p = np.mean([probs64[m] for m in members], axis=0)
            supp_rows.append({"Lambda": lam, "Model": em, "Loss": "ensemble", "Optimizer": "ensemble",
                              "Reg": "ensemble (equal weights)",
                              **ablation_metrics(core.compute_multiclass_metrics(y_test, p)),
                              "W_L1_Norm": float("nan"), "W_L2_Norm": float("nan")})
        main_rows += [best_penalized(base_rows, lam, "crossentropy"), best_penalized(base_rows, lam, "focalloss")]
        brier = {n: core.compute_multiclass_metrics(y_train, p)["brier_score"]
                 for n, p in core.oof_member_probs(X_raw, y_train, lam=lam).items()}
        for em, members in core.ENSEMBLE_MEMBERS.items():
            w = core.inverse_brier_weights(members, brier)
            p = core.combine(w, probs32, members)
            main_rows.append({"Lambda": lam, "Model": em, "Loss": "ensemble", "Optimizer": "ensemble",
                              "Reg": "ensemble (inverse Brier)",
                              **ablation_metrics(core.compute_multiclass_metrics(y_test, p)),
                              "W_L1_Norm": float("nan"), "W_L2_Norm": float("nan")})
            weight_rows += [{"Lambda": lam, "ensemble": em, "member": m, "weight": wi} for m, wi in zip(members, w)]
        print(f"  lambda {lam} done", flush=True)
    core.write_csv(supp_rows, "table_S5_regularization_ablation_equal.csv")
    core.write_csv(main_rows, "table_reg_ablation_inverse_brier.csv")
    core.write_csv(weight_rows, "reg_ablation_ib_weights.csv")
    s5, main = pd.DataFrame(supp_rows), pd.DataFrame(main_rows)
    ranges = []
    for lam in LAMBDAS[1:]:
        ce = s5[(s5.Lambda == lam) & (s5.Loss == "crossentropy") & (s5.Reg != "none")]["Overall_Acc_Pct"]
        ranges.append({"quantity": f"penalized CE base models accuracy, lambda={lam}", "min": ce.min(), "max": ce.max()})
    for em in core.ENSEMBLE_MEMBERS:
        acc = main[main.Model == em]["Overall_Acc_Pct"]
        ranges.append({"quantity": f"{em} inverse-Brier accuracy across lambda", "min": acc.min(), "max": acc.max()})
    auc = s5[(s5.Lambda == 0.0) & s5.Model.isin(["M1", "M2", "M3"])]["Mean_OvR_AUC_Pct"]
    ranges.append({"quantity": "M1-M3 mean OvR AUC, lambda=0", "min": auc.min(), "max": auc.max()})
    core.write_csv(ranges, "reg_ablation_ranges.csv")


if __name__ == "__main__":
    main()
