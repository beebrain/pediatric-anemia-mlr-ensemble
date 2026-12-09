import numpy as np
from sklearn.metrics import roc_curve

import core

INDEX_SPECS = [
    ("Mentzer", 13.0),
    ("Green & King", 65.0),
    ("England & Fraser", 0.0),
    ("Srivastava", 3.8),
    ("Shine & Lal", 1530.0),
    ("RDWI", 220.0),
    ("Sirdah", 27.0),
]
CI_KEYS = ["accuracy", "sensitivity", "specificity", "ppv", "npv", "yi", "roc_auc"]


def cbc_indices(df):
    mcv, rbc, rdw = df["MCV"].values.astype(np.float64), df["RBC"].values.astype(np.float64), df["RDW"].values.astype(np.float64)
    hb, mch = df["Hb"].values.astype(np.float64), df["MCH"].values.astype(np.float64)
    return {
        "Mentzer": mcv / rbc,
        "Green & King": (mcv ** 2 * rdw) / (hb * 100.0),
        "England & Fraser": mcv - rbc - (5.0 * hb) - 3.4,
        "Srivastava": mch / rbc,
        "Shine & Lal": (mcv ** 2 * mch) / 100.0,
        "RDWI": (mcv * rdw) / rbc,
        "Sirdah": mcv - rbc - (3.0 * hb),
    }


def evaluate(y_true, y_pred, score, boot):
    pt = core.compute_binary_metrics(y_true, y_pred, score)
    store = {k: [] for k in CI_KEYS}
    for idx in boot:
        bm = core.compute_binary_metrics_fast(y_true[idx], y_pred[idx], score[idx])
        for k in CI_KEYS:
            store[k].append(bm[k])
    return pt, {k: core.ci_bounds(v) for k, v in store.items()}


def row(task, method, criterion, pt, ci):
    r = {"task": task, "method": method, "criterion": criterion, "n": pt["n"], "tp": pt["tp"], "fp": pt["fp"],
         "fn": pt["fn"], "tn": pt["tn"]}
    for k in CI_KEYS:
        r[k] = pt[k]
        r[f"{k}_ci_lo"], r[f"{k}_ci_hi"] = ci[k]
    return r


def main():
    core.ensure_dirs()
    s = core.holdout_setup()
    train_df, test_df, y_train, y_test = s["train_df"], s["test_df"], s["y_train"], s["y_test"]
    std_probs = core.make_standard_mlr().fit(s["X_train"], y_train).predict_proba(s["X_test"])

    y_te_abn = (y_test != 0).astype(int)
    y_te_td = (y_test == 2).astype(int)
    y_tr_td = (y_train == 2).astype(int)
    abn = y_test != 0
    y_te_td_ntd = (y_test[abn] == 2).astype(int)
    boot = core.stratified_bootstrap_indices(y_test)
    boot_abn = core.stratified_bootstrap_indices(y_te_td_ntd)

    rows = []
    for name, probs in (("EM1", s["ens"]["EM1"]), ("EM3", s["ens"]["EM3"]), ("Standard MLR", std_probs)):
        pred = np.argmax(probs, axis=1)
        pred_abn, sc_abn = (pred != 0).astype(int), 1.0 - probs[:, 0]
        pred_td, sc_td = (pred == 2).astype(int), probs[:, 2]
        rows.append(row("Abnormal vs Normal", name, "argmax", *evaluate(y_te_abn, pred_abn, sc_abn, boot)))
        rows.append(row("TD vs nTD", name, "argmax", *evaluate(y_te_td_ntd, pred_td[abn], sc_td[abn], boot_abn)))
        rows.append(row("TD vs Rest", name, "argmax", *evaluate(y_te_td, pred_td, sc_td, boot)))

    tr_vals, te_vals = cbc_indices(train_df), cbc_indices(test_df)
    for name, cutoff in INDEX_SPECS:
        score_te, score_tr = -te_vals[name], -tr_vals[name]
        pred_pub = (te_vals[name] < cutoff).astype(int)
        rows.append(row("Abnormal vs Normal", name, f"< {cutoff}", *evaluate(y_te_abn, pred_pub, score_te, boot)))
        rows.append(row("TD vs nTD", name, f"< {cutoff}",
                        *evaluate(y_te_td_ntd, pred_pub[abn], score_te[abn], boot_abn)))
        rows.append(row("TD vs Rest", f"{name} (Published)", f"< {cutoff}", *evaluate(y_te_td, pred_pub, score_te, boot)))
        fpr, tpr, thr = roc_curve(y_tr_td, score_tr)
        best = thr[int(np.argmax(tpr - fpr))]
        pred_youden = (score_te >= best).astype(int)
        rows.append(row("TD vs Rest", f"{name} (Train Youden)", f"<= {-best:.2f}",
                        *evaluate(y_te_td, pred_youden, score_te, boot)))
    core.write_csv(rows, "table_cbc_indices.csv")


if __name__ == "__main__":
    main()
