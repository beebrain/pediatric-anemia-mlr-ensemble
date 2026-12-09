import json
import time

import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

import core

CV_KEYS = ["overall_acc", "macro_f1", "macro_auc", "norm_sens", "ntd_sens", "td_sens"]
BOOT_KEYS = ["overall_accuracy", "macro_f1", "macro_mean_ovr_roc_auc", "brier_score"]


def fold_metrics(y, probs):
    m = core.compute_multiclass_metrics_fast(y, probs)
    return {"overall_acc": m["overall_accuracy"], "macro_f1": m["macro_f1"], "macro_auc": m["macro_mean_ovr_roc_auc"],
            "norm_sens": m["per_class"][0]["sensitivity"], "ntd_sens": m["per_class"][1]["sensitivity"],
            "td_sens": m["per_class"][2]["sensitivity"]}


def holdout(s):
    X_train, y_train, X_test, y_test = s["X_train"], s["y_train"], s["X_test"], s["y_test"]
    probs = {"EM1": s["ens"]["EM1"], "EM3": s["ens"]["EM3"]}
    for label, clf in core.sklearn_baselines().items():
        probs[label] = clf.fit(X_train, y_train).predict_proba(X_test)
    params = {}
    for label, (est, grid, factory) in core.tuned_models().items():
        params[label] = core.tune(est, grid, X_train, y_train)
        probs[label] = factory(params[label]).fit(X_train, y_train).predict_proba(X_test)
    boot = core.stratified_bootstrap_indices(y_test)
    em1_pred = probs["EM1"].argmax(1)
    rows = []
    for label, p in probs.items():
        pt = core.compute_multiclass_metrics(y_test, p)
        store = {k: [] for k in BOOT_KEYS}
        for idx in boot:
            bm = core.compute_multiclass_metrics_fast(y_test[idx], p[idx])
            for k in BOOT_KEYS:
                store[k].append(bm[k])
        mc = core.exact_mcnemar(y_test, em1_pred, p.argmax(1))
        row = {"model": label, "correct": pt["correct"], "n": pt["n"]}
        for k in BOOT_KEYS:
            row[k] = pt[k]
            row[f"{k}_ci_lo"], row[f"{k}_ci_hi"] = core.ci_bounds(store[k])
        row.update({f"{core.CLASS_NAMES[c]}_sensitivity": pt["per_class"][c]["sensitivity"] for c in range(3)})
        row.update({"TD_precision": pt["per_class"][2]["precision"], "macro_precision": pt["macro_precision"],
                    "macro_specificity": pt["macro_specificity"], "multiclass_mcc": pt["multiclass_mcc"],
                    "mcnemar_em1_only_correct": mc["a_right_b_wrong"],
                    "mcnemar_model_only_correct": mc["a_wrong_b_right"],
                    "mcnemar_vs_em1_p": mc["exact_p_value"], "hyperparameters": json.dumps(params.get(label, {}))})
        rows.append(row)
    core.write_csv(rows, "table_baselines_holdout.csv")


def inner_brier(X, y, lam):
    oof = {n: np.zeros((len(y), 3)) for n in core.MODEL_NAMES}
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=core.SEED_CV).split(X, y):
        for n, (W, b) in core.fit_members(X[tr], y[tr], lam).items():
            oof[n][va] = core.predict_from_weights(X[va], W, b)
    return {n: core.compute_multiclass_metrics(y, oof[n])["brier_score"] for n in oof}


def repeated_cv(s):
    X_raw, y = core.full_cohort(s["train_df"], s["test_df"])
    rskf = RepeatedStratifiedKFold(n_splits=10, n_repeats=5, random_state=core.SEED_CV)
    records, t0 = [], time.time()
    for k, (tr, va) in enumerate(rskf.split(X_raw, y)):
        sc = StandardScaler()
        X_tr, X_va = sc.fit_transform(X_raw[tr]), sc.transform(X_raw[va])
        y_tr, y_va = y[tr], y[va]
        for cohort, lam in (("Primary", 0.0), ("Primary + Reg (lambda=0.001)", 1e-3)):
            mods = core.fit_members(X_tr, y_tr, lam)
            pv = {n: core.predict_from_weights(X_va, W, b) for n, (W, b) in mods.items()}
            brier = inner_brier(X_tr, y_tr, lam)
            for em, members in core.ENSEMBLE_MEMBERS.items():
                p = core.combine(core.inverse_brier_weights(members, brier), pv, members)
                records.append({"fold": k, "cohort": cohort, "model": em, **fold_metrics(y_va, p)})
            if lam == 0.0:
                for n in ("M1", "M4"):
                    records.append({"fold": k, "cohort": cohort, "model": n,
                                    **fold_metrics(y_va, core.predict_float64(X_va, *mods[n]))})
        for label, clf in core.sklearn_baselines().items():
            records.append({"fold": k, "cohort": "Primary", "model": label,
                            **fold_metrics(y_va, clf.fit(X_tr, y_tr).predict_proba(X_va))})
        for label, (est, grid, factory) in core.tuned_models().items():
            params = core.tune(est, grid, X_tr, y_tr)
            records.append({"fold": k, "cohort": "Primary", "model": label, "params": json.dumps(params, sort_keys=True),
                            **fold_metrics(y_va, factory(params).fit(X_tr, y_tr).predict_proba(X_va))})
        print(f"  CV fold {k + 1}/50  {(time.time() - t0) / 60:.1f} min", flush=True)
    df = core.write_csv(records, "repeated_cv_folds.csv")
    rows = []
    for (cohort, model), g in df.groupby(["cohort", "model"], sort=False):
        row = {"cohort": cohort, "model": model, "folds": len(g)}
        for key in CV_KEYS:
            row[f"{key}_mean"] = g[key].mean()
            row[f"{key}_sd"] = g[key].std(ddof=1)
        row["acc_p025"], row["acc_p975"] = core.ci_bounds(g["overall_acc"].tolist())
        rows.append(row)
    core.write_csv(rows, "table_repeated_cv.csv")


def main():
    core.ensure_dirs()
    s = core.holdout_setup()
    holdout(s)
    repeated_cv(s)


if __name__ == "__main__":
    main()
