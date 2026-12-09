import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import core

MULTI_METRICS = ["overall_accuracy", "macro_ovr_accuracy", "macro_precision", "macro_sensitivity",
                 "macro_specificity", "macro_f1", "macro_yi", "macro_ovr_mcc", "multiclass_mcc",
                 "macro_mean_ovr_roc_auc", "micro_roc_auc", "brier_score"]
CLASS_METRICS = ["ovr_accuracy", "precision", "npv", "sensitivity", "specificity", "f1", "yi", "mcc", "roc_auc"]


def bootstrap_cis(y, probs, boot):
    store = {k: [] for k in MULTI_METRICS}
    per_class = {c: {k: [] for k in CLASS_METRICS} for c in range(3)}
    for idx in boot:
        bm = core.compute_multiclass_metrics_fast(y[idx], probs[idx])
        for k in MULTI_METRICS:
            store[k].append(bm[k])
        for c in range(3):
            for k in CLASS_METRICS:
                per_class[c][k].append(bm["per_class"][c][k])
    return ({k: core.ci_bounds(v) for k, v in store.items()},
            {c: {k: core.ci_bounds(v) for k, v in d.items()} for c, d in per_class.items()})


def ensemble_tables(s, boot):
    y = s["y_test"]
    panel_a, panel_b, per_class_rows, weight_rows, probs = [], [], [], [], {}
    for em, members in core.ENSEMBLE_MEMBERS.items():
        for scheme in core.SCHEMES:
            w = core.scheme_weights(members, s["scores"], scheme)
            p = core.combine(w, s["test_probs"], members)
            probs[(em, scheme)] = p
            pt = core.compute_multiclass_metrics(y, p)
            cis, pc_cis = bootstrap_cis(y, p, boot)
            row = {"ensemble": em, "scheme": scheme, "correct": pt["correct"], "n": pt["n"]}
            for k in MULTI_METRICS + ["macro_curve_roc_auc"]:
                row[k] = pt[k]
            for k in MULTI_METRICS:
                row[f"{k}_ci_lo"], row[f"{k}_ci_hi"] = cis[k]
            for c in range(3):
                row[f"{core.CLASS_NAMES[c]}_sensitivity"] = pt["per_class"][c]["sensitivity"]
            panel_a.append(row)
            if scheme == "Inverse Brier":
                panel_b.append(row)
                for c in range(3):
                    r = {"ensemble": em, "class": core.CLASS_NAMES[c], "support": pt["per_class"][c]["support"]}
                    for k in CLASS_METRICS:
                        r[k] = pt["per_class"][c][k]
                        r[f"{k}_ci_lo"], r[f"{k}_ci_hi"] = pc_cis[c][k]
                    per_class_rows.append(r)
                cm = np.array(pt["confusion_matrix"])
                core.write_csv(
                    [{"true": core.CLASS_NAMES[i], **{f"pred_{core.CLASS_NAMES[j]}": int(cm[i, j]) for j in range(3)}}
                     for i in range(3)], f"confusion_matrix_{em}.csv")
            for m, wi in zip(members, w):
                weight_rows.append({"ensemble": em, "scheme": scheme, "member": m, "weight": wi,
                                    "oof_mcc": s["scores"].loc[m, "oof_mcc"],
                                    "oof_brier": s["scores"].loc[m, "oof_brier"]})
    core.write_csv(panel_a, "table_EM1_EM4_panelA.csv")
    core.write_csv(panel_b, "table_EM1_EM4_panelB_inverse_brier.csv")
    core.write_csv(per_class_rows, "table_EM_each_inverse_brier.csv")
    core.write_csv(weight_rows, "ensemble_weights.csv")
    core.write_csv(s["scores"].rename_axis("member").reset_index(), "oof_member_scores.csv")
    return probs


def brier_reduction(probs, y):
    rows = []
    for em in core.ENSEMBLE_MEMBERS:
        eq = core.compute_multiclass_metrics(y, probs[(em, "Equal")])
        ib = core.compute_multiclass_metrics(y, probs[(em, "Inverse Brier")])
        rows.append({"ensemble": em, "brier_equal": eq["brier_score"], "brier_inverse_brier": ib["brier_score"],
                     "relative_reduction_pct": (eq["brier_score"] - ib["brier_score"]) / eq["brier_score"] * 100,
                     "correct_equal": eq["correct"], "correct_inverse_brier": ib["correct"]})
    core.write_csv(rows, "ib_vs_equal_brier.csv")


def comparisons(s, std_probs, boot):
    y = s["y_test"]
    ens = s["ens"]
    others = {"M4": s["test_probs"]["M4"], "M1": s["test_probs"]["M1"], "M11": s["test_probs"]["M11"],
              "EM2": ens["EM2"], "EM3": ens["EM3"], "EM4": ens["EM4"], "Standard MLR": std_probs}
    pairs = [("EM1", ens["EM1"], k, v) for k, v in others.items()] + [("EM3", ens["EM3"], "EM4", ens["EM4"])]
    rows = []
    for a_name, a, b_name, b in pairs:
        mc = core.exact_mcnemar(y, a.argmax(1), b.argmax(1))
        acc_d, f1_d, brier_d = [], [], []
        for idx in boot:
            ma = core.compute_multiclass_metrics_fast(y[idx], a[idx])
            mb = core.compute_multiclass_metrics_fast(y[idx], b[idx])
            acc_d.append(ma["overall_accuracy"] - mb["overall_accuracy"])
            f1_d.append(ma["macro_f1"] - mb["macro_f1"])
            brier_d.append(ma["brier_score"] - mb["brier_score"])
        pa = core.compute_multiclass_metrics(y, a)
        pb = core.compute_multiclass_metrics(y, b)
        rows.append({"model_a": a_name, "model_b": b_name, **mc,
                     "acc_diff": pa["overall_accuracy"] - pb["overall_accuracy"],
                     "acc_diff_ci_lo": core.ci_bounds(acc_d)[0], "acc_diff_ci_hi": core.ci_bounds(acc_d)[1],
                     "f1_diff": pa["macro_f1"] - pb["macro_f1"],
                     "f1_diff_ci_lo": core.ci_bounds(f1_d)[0], "f1_diff_ci_hi": core.ci_bounds(f1_d)[1],
                     "brier_diff": pa["brier_score"] - pb["brier_score"],
                     "brier_diff_ci_lo": core.ci_bounds(brier_d)[0], "brier_diff_ci_hi": core.ci_bounds(brier_d)[1]})
    core.write_csv(rows, "mcnemar_and_paired_bootstrap.csv")


def standard_mlr_contrast(s, std_probs):
    y = s["y_test"]
    std = core.compute_multiclass_metrics(y, std_probs)
    core.write_csv([{"model": "Standard MLR", "correct": std["correct"], "brier": std["brier_score"],
                     "macro_f1": std["macro_f1"], "mean_ovr_auc": std["macro_mean_ovr_roc_auc"],
                     **{f"{core.CLASS_NAMES[c]}_sensitivity": std["per_class"][c]["sensitivity"] for c in range(3)},
                     **{f"{core.CLASS_NAMES[c]}_precision": std["per_class"][c]["precision"] for c in range(3)},
                     **{f"true_{core.CLASS_NAMES[i]}_pred_{core.CLASS_NAMES[j]}": std["confusion_matrix"][i][j]
                        for i in range(3) for j in range(3)}}], "standard_mlr_holdout.csv")
    rows = []
    for em in ("EM1", "EM3"):
        pe, ps = s["ens"][em].argmax(1), std_probs.argmax(1)
        for i in np.where(pe != ps)[0]:
            rows.append({"ensemble": em, "test_row": int(i + 1), "true": core.CLASS_NAMES[y[i]],
                         "ensemble_pred": core.CLASS_NAMES[pe[i]], "standard_mlr_pred": core.CLASS_NAMES[ps[i]]})
        if not np.any(pe != ps):
            rows.append({"ensemble": em, "test_row": 0, "true": "", "ensemble_pred": "identical",
                         "standard_mlr_pred": "identical"})
    core.write_csv(rows, "ensemble_vs_standard_mlr_disagreements.csv")


def fairness(s):
    y, test_df = s["y_test"], s["test_df"]
    rows = []
    for em in core.ENSEMBLE_MEMBERS:
        for label, mask in (("<= 6 years", test_df["Age"].values <= 6.0), ("> 6 years", test_df["Age"].values > 6.0)):
            p, ys = s["ens"][em][mask], y[mask]
            m = core.compute_multiclass_metrics(ys, p)
            idx = core.stratified_bootstrap_indices(ys)
            acc_ci = core.ci_bounds([core.compute_multiclass_metrics_fast(ys[i], p[i])["overall_accuracy"] for i in idx])
            f1_ci = core.ci_bounds([core.compute_multiclass_metrics_fast(ys[i], p[i])["macro_f1"] for i in idx])
            rows.append({"ensemble": em, "subgroup": label, "n": int(mask.sum()),
                         **{f"n_{core.CLASS_NAMES[c]}": int(np.sum(ys == c)) for c in range(3)},
                         "overall_accuracy": m["overall_accuracy"], "acc_ci_lo": acc_ci[0], "acc_ci_hi": acc_ci[1],
                         "macro_f1": m["macro_f1"], "f1_ci_lo": f1_ci[0], "f1_ci_hi": f1_ci[1],
                         **{f"{core.CLASS_NAMES[c]}_sensitivity": m["per_class"][c]["sensitivity"] for c in range(3)},
                         "mean_ovr_auc": m["macro_mean_ovr_roc_auc"]})
    core.write_csv(rows, "table_fairness.csv")


def inner_cv(s):
    X_raw, y = core.raw_features(s["train_df"]), s["y_train"]
    member_oof = {n: np.zeros((len(y), 3)) for n in core.MODEL_NAMES}
    ens_oof = {em: np.zeros((len(y), 3)) for em in core.ENSEMBLE_MEMBERS}
    weight_rows = []
    for fold, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X_raw, y)):
        sc = StandardScaler()
        X_tr, X_va = sc.fit_transform(X_raw[tr]), sc.transform(X_raw[va])
        fold_probs = {n: core.predict_from_weights(X_va, W, b) for n, (W, b) in core.fit_members(X_tr, y[tr]).items()}
        for n in core.MODEL_NAMES:
            member_oof[n][va] = fold_probs[n]
        scores = core.member_scores(y[tr], core.oof_member_probs(X_raw[tr], y[tr]))
        for em, members in core.ENSEMBLE_MEMBERS.items():
            w = core.scheme_weights(members, scores, "Inverse Brier")
            ens_oof[em][va] = core.combine(w, fold_probs, members)
            weight_rows += [{"fold": fold, "ensemble": em, "member": m, "weight": wi} for m, wi in zip(members, w)]
        print(f"  inner fold {fold + 1}/5", flush=True)
    rows = []
    for name, probs in list(member_oof.items()) + list(ens_oof.items()):
        m = core.compute_multiclass_metrics(y, probs)
        rows.append({"model": name, "overall_accuracy": m["overall_accuracy"], "brier_score": m["brier_score"],
                     "macro_f1": m["macro_f1"]})
    core.write_csv(rows, "inner_5fold_cv_train.csv")
    core.write_csv(weight_rows, "inner_5fold_cv_weights.csv")


def scheme_selection(s):
    X_raw, y = core.raw_features(s["train_df"]), s["y_train"]
    keys = [(em, sch) for em in core.ENSEMBLE_MEMBERS for sch in core.SCHEMES]
    acc, f1, bri = ({k: [] for k in keys} for _ in range(3))
    for k, (tr, te) in enumerate(StratifiedKFold(10, shuffle=True, random_state=core.SEED_CV).split(X_raw, y), 1):
        sc = StandardScaler()
        A, T = sc.fit_transform(X_raw[tr]), sc.transform(X_raw[te])
        ya, yb = y[tr], y[te]
        inner = {n: np.zeros((len(ya), 3)) for n in core.MODEL_NAMES}
        for itr, iva in StratifiedKFold(5, shuffle=True, random_state=7).split(A, ya):
            sc2 = StandardScaler()
            A2, V2 = sc2.fit_transform(X_raw[tr][itr]), sc2.transform(X_raw[tr][iva])
            for n, (W, b) in core.fit_members(A2, ya[itr]).items():
                inner[n][iva] = core.predict_from_weights(V2, W, b)
        scores = core.member_scores(ya, inner)
        P = {n: core.predict_from_weights(T, W, b) for n, (W, b) in core.fit_members(A, ya).items()}
        for em, members in core.ENSEMBLE_MEMBERS.items():
            for sch in core.SCHEMES:
                m = core.compute_multiclass_metrics(yb, core.combine(core.scheme_weights(members, scores, sch), P, members))
                acc[(em, sch)].append(m["overall_accuracy"])
                f1[(em, sch)].append(m["macro_f1"])
                bri[(em, sch)].append(m["brier_score"])
        print(f"  outer fold {k}/10", flush=True)
    rows = [{"ensemble": em, "scheme": sch, "acc_mean": np.mean(acc[(em, sch)]),
             "acc_sd": np.std(acc[(em, sch)], ddof=1), "f1_mean": np.mean(f1[(em, sch)]),
             "f1_sd": np.std(f1[(em, sch)], ddof=1), "brier_mean": np.mean(bri[(em, sch)])} for em, sch in keys]
    core.write_csv(rows, "scheme_selection_nested_cv.csv")


def main():
    core.ensure_dirs()
    s = core.holdout_setup()
    boot = core.stratified_bootstrap_indices(s["y_test"])
    probs = ensemble_tables(s, boot)
    brier_reduction(probs, s["y_test"])
    std_probs = core.make_standard_mlr().fit(s["X_train"], s["y_train"]).predict_proba(s["X_test"])
    comparisons(s, std_probs, boot)
    standard_mlr_contrast(s, std_probs)
    fairness(s)
    inner_cv(s)
    scheme_selection(s)


if __name__ == "__main__":
    main()
