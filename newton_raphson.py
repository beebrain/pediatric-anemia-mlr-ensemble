import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import core

SG_MODELS = ["M4", "M5", "M6", "M10", "M11", "M12"]
NR_ENSEMBLES = ["EM2", "EM3", "EM4"]


def nu_and_dnu(p, alpha, gamma):
    p = np.clip(p, 1e-10, 1 - 1e-10)
    lp = np.log(p)
    om = 1.0 - p
    nu = alpha * (om ** gamma - gamma * p * om ** (gamma - 1.0) * lp)
    dnu = alpha * (-2.0 * gamma * om ** (gamma - 1.0) - gamma * om ** (gamma - 1.0) * lp
                   + gamma * (gamma - 1.0) * p * om ** (gamma - 2.0) * lp)
    return nu, dnu


def loss_grad_hess(Theta, Xt, y, Y_oh, alpha_s, loss, want_hess, gamma=2.0):
    n, Dp = Xt.shape
    C = Theta.shape[0]
    P = core.softmax(Xt @ Theta.T)
    pt = np.clip(P[np.arange(n), y], 1e-10, 1 - 1e-10)
    if loss == "focalloss":
        nu, dnu = nu_and_dnu(pt, alpha_s, gamma)
        L = float(np.mean(-alpha_s * (1 - pt) ** gamma * np.log(pt)))
    else:
        nu, dnu = np.ones(n), np.zeros(n)
        L = float(np.mean(-np.log(pt)))
    R = P - Y_oh
    G = (nu[:, None] * R).T @ Xt / n
    H = None
    if want_hess:
        H = np.zeros((C, Dp, C, Dp))
        for i in range(n):
            A = nu[i] * (np.diag(P[i]) - np.outer(P[i], P[i])) - dnu[i] * pt[i] * np.outer(R[i], R[i])
            xx = np.outer(Xt[i], Xt[i])
            H += A[:, None, :, None] * xx[None, :, None, :]
        H /= n
    return L, G, H


def train_newton(X, y, loss, seed, max_iter=200, tol=1e-10):
    rng = np.random.RandomState(seed)
    n, D = X.shape
    C, Dp = 3, D + 1
    bound = 1.0 / np.sqrt(D)
    W0 = rng.uniform(-bound, bound, size=(C, D))
    b0 = rng.uniform(-bound, bound, size=(C,))
    Theta = np.hstack([W0, b0[:, None]])
    Xt = np.hstack([X, np.ones((n, 1))])
    Y_oh = np.eye(C)[y]
    counts = np.bincount(y, minlength=C)
    alpha_s = (n / (C * counts.astype(float)))[y] if loss == "focalloss" else np.ones(n)
    lm = 1e-8
    for _ in range(max_iter):
        L, G, H = loss_grad_hess(Theta, Xt, y, Y_oh, alpha_s, loss, True)
        g = G.reshape(-1)
        Hm = H.reshape(C * Dp, C * Dp)
        Hm = 0.5 * (Hm + Hm.T)
        if np.linalg.norm(g) < 1e-9:
            break
        for _ in range(60):
            step = -np.linalg.pinv(Hm + lm * np.eye(C * Dp), rcond=1e-10) @ g
            if float(step @ g) < 0:
                break
            lm *= 10.0
        t, ok = 1.0, False
        for _ in range(60):
            cand = Theta + t * step.reshape(C, Dp)
            Lc, _, _ = loss_grad_hess(cand, Xt, y, Y_oh, alpha_s, loss, False)
            if Lc <= L - 1e-4 * t * abs(float(step @ g)):
                ok = True
                break
            t *= 0.5
        if not ok:
            lm *= 10.0
            if lm > 1e8:
                break
            continue
        lm = max(lm * 0.5, 1e-10)
        delta = np.linalg.norm(cand - Theta)
        Theta = cand
        if delta < tol:
            break
    return Theta[:, :-1].copy(), Theta[:, -1].copy()


def fit(X, y, variant):
    out = {}
    for i, (name, loss, opt, reg) in enumerate(core.MODEL_CONFIGS):
        if opt == "adam" or variant == "sg":
            out[name] = core.train_custom_mlr_numpy(X, y, loss_type=loss, opt_type=opt, reg_type=reg, seed=99 + i)
        else:
            out[name] = train_newton(X, y, loss, seed=99 + i)
    return out


def oof_brier(X_raw, y, variant):
    oof = {m: np.zeros((len(y), 3)) for m in core.MODEL_NAMES}
    for tr, va in StratifiedKFold(10, shuffle=True, random_state=core.SEED_CV).split(X_raw, y):
        sc = StandardScaler()
        A, V = sc.fit_transform(X_raw[tr]), sc.transform(X_raw[va])
        for m, (W, b) in fit(A, y[tr], variant).items():
            oof[m][va] = core.predict_float64(V, W, b)
    return {m: core.compute_multiclass_metrics(y, oof[m])["brier_score"] for m in oof}


def summary(y, p):
    m = core.compute_multiclass_metrics(y, p)
    return {"correct": m["correct"], "accuracy": m["overall_accuracy"], "macro_f1": m["macro_f1"],
            "nTD_sensitivity": m["per_class"][1]["sensitivity"], "brier": m["brier_score"]}


def main():
    core.ensure_dirs()
    train_df, _, X_train, y_train, X_test, y_test = core.load_data()
    X_raw = core.raw_features(train_df)
    sg_mods = fit(X_train, y_train, "sg")
    nr_mods = fit(X_train, y_train, "exact")
    print("  full-data fits done", flush=True)

    base_rows, test_rows = [], []
    for m in SG_MODELS:
        p_sg = core.predict_float64(X_test, *sg_mods[m])
        p_nr = core.predict_float64(X_test, *nr_mods[m])
        mc = core.exact_mcnemar(y_test, p_sg.argmax(1), p_nr.argmax(1))
        base_rows.append({"model": m, "optimizer": "SG", **summary(y_test, p_sg)})
        base_rows.append({"model": m, "optimizer": "NR", **summary(y_test, p_nr)})
        test_rows.append({"comparison": f"{m} SG vs NR", **mc})

    b_sg = oof_brier(X_raw, y_train, "sg")
    b_nr = oof_brier(X_raw, y_train, "exact")
    print("  OOF passes done", flush=True)
    p_sg = {m: core.predict_from_weights(X_test, *sg_mods[m]) for m in core.MODEL_NAMES}
    p_nr = {m: core.predict_float64(X_test, *nr_mods[m]) for m in core.MODEL_NAMES}
    ens_rows, weight_rows = [], []
    for em in NR_ENSEMBLES:
        members = core.ENSEMBLE_MEMBERS[em]
        preds = {}
        for variant, brier, probs in (("SG", b_sg, p_sg), ("NR", b_nr, p_nr)):
            w = core.inverse_brier_weights(members, brier)
            pe = core.combine(w, probs, members)
            preds[variant] = pe.argmax(1)
            ens_rows.append({"model": em, "optimizer": variant, **summary(y_test, pe)})
            weight_rows += [{"ensemble": em, "optimizer": variant, "member": m, "weight": wi}
                            for m, wi in zip(members, w)]
        test_rows.append({"comparison": f"{em} SG vs NR",
                          **core.exact_mcnemar(y_test, preds["SG"], preds["NR"])})
    core.write_csv(base_rows + ens_rows, "table_S6_sg_vs_newton.csv")
    core.write_csv(test_rows, "table_S6_mcnemar_sg_vs_nr.csv")
    core.write_csv(weight_rows, "table_S6_ib_weights.csv")


if __name__ == "__main__":
    main()
