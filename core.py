import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, confusion_matrix, matthews_corrcoef, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
FIG_DIR = ROOT / "figures"

FEATURES = ["Age", "Hb", "Hct", "RBC", "RDW", "MCV", "MCH", "MCHC"]
CLASS_NAMES = ["Normal", "nTD", "TD"]
SEED_BOOTSTRAP = 42
SEED_CV = 42
N_BOOTSTRAP = 2000
OOF_FOLDS = 10
SCHEMES = ["Equal", "Validation MCC", "Inverse Brier"]

MODEL_CONFIGS = [
    ("M1", "crossentropy", "adam", "none"),
    ("M2", "crossentropy", "adam", "lasso"),
    ("M3", "crossentropy", "adam", "ridge"),
    ("M4", "crossentropy", "sign_gradient", "none"),
    ("M5", "crossentropy", "sign_gradient", "lasso"),
    ("M6", "crossentropy", "sign_gradient", "ridge"),
    ("M7", "focalloss", "adam", "none"),
    ("M8", "focalloss", "adam", "lasso"),
    ("M9", "focalloss", "adam", "ridge"),
    ("M10", "focalloss", "sign_gradient", "none"),
    ("M11", "focalloss", "sign_gradient", "lasso"),
    ("M12", "focalloss", "sign_gradient", "ridge"),
]
MODEL_NAMES = [m[0] for m in MODEL_CONFIGS]

ENSEMBLE_MEMBERS = {
    "EM1": ["M1", "M2", "M3", "M7", "M8", "M9"],
    "EM2": ["M4", "M5", "M6", "M10", "M11", "M12"],
    "EM3": ["M1", "M2", "M3", "M4", "M5", "M6"],
    "EM4": ["M7", "M8", "M9", "M10", "M11", "M12"],
}

KNN_GRID = {
    "n_neighbors": [1, 3, 5, 7, 9, 11, 15, 21, 31],
    "weights": ["uniform", "distance"],
    "metric": ["euclidean", "manhattan"],
}
DT_GRID = {
    "criterion": ["gini", "entropy"],
    "max_depth": [2, 3, 4, 5, 6, 8, 10, None],
    "min_samples_leaf": [1, 2, 5, 10, 20],
    "class_weight": [None, "balanced"],
}


def ensure_dirs():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[FEATURES].values.astype(np.float64))
    y_train = train_df["Type"].astype(int).values
    X_test = scaler.transform(test_df[FEATURES].values.astype(np.float64))
    y_test = test_df["Type"].astype(int).values
    return train_df, test_df, X_train, y_train, X_test, y_test


def raw_features(df):
    return df[FEATURES].values.astype(np.float64)


def full_cohort(train_df, test_df):
    full = pd.concat([train_df, test_df], ignore_index=True)
    return raw_features(full), full["Type"].astype(int).values


def write_csv(rows, name):
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(OUT_DIR / name, index=False)
    return df


def write_json(obj, name):
    with open(OUT_DIR / name, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def softmax(logits):
    z = logits - np.max(logits, axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def predict_from_weights(X_scaled, W, b):
    logits = X_scaled.astype(np.float32) @ W.T + b
    return softmax(logits.astype(np.float64))


def predict_float64(X_scaled, W, b):
    return softmax(X_scaled @ W.T + b)


def train_custom_mlr_numpy(X, y, loss_type="crossentropy", opt_type="adam", reg_type="none", epochs=2000,
                           lr=0.01, reg_lambda=0.0, seed=99, gamma=2.0, damping=1e-3, eps=1e-8):
    rng = np.random.RandomState(seed)
    N, D = X.shape
    C = 3
    bound = 1.0 / np.sqrt(D)
    W = rng.uniform(-bound, bound, size=(C, D))
    b = rng.uniform(-bound, bound, size=(C,))

    Y_oh = np.eye(C)[y]
    counts = np.bincount(y, minlength=C)
    alpha = N / (C * counts.astype(np.float64))
    alpha_sample = alpha[y]

    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    beta1, beta2 = 0.9, 0.999

    for t in range(1, epochs + 1):
        P = softmax(X @ W.T + b)
        if loss_type == "crossentropy":
            dZ = (P - Y_oh) / N
        else:
            pt = np.clip(P[np.arange(N), y], 1e-8, 1.0 - 1e-8)
            factor = alpha_sample * ((1.0 - pt) ** (gamma - 1.0)) * (gamma * pt * np.log(pt) + pt - 1.0) / N
            dZ = factor[:, None] * (Y_oh - P)

        gW = dZ.T @ X
        gb = np.sum(dZ, axis=0)

        if reg_lambda > 0.0:
            if reg_type == "ridge":
                gW = gW + 2.0 * reg_lambda * W
            elif reg_type == "lasso":
                gW = gW + reg_lambda * np.sign(W)

        if opt_type == "adam":
            mW = beta1 * mW + (1.0 - beta1) * gW
            vW = beta2 * vW + (1.0 - beta2) * (gW ** 2)
            mb = beta1 * mb + (1.0 - beta1) * gb
            vb = beta2 * vb + (1.0 - beta2) * (gb ** 2)
            mW_hat = mW / (1.0 - beta1 ** t)
            vW_hat = vW / (1.0 - beta2 ** t)
            mb_hat = mb / (1.0 - beta1 ** t)
            vb_hat = vb / (1.0 - beta2 ** t)
            W -= lr * mW_hat / (np.sqrt(vW_hat) + eps)
            b -= lr * mb_hat / (np.sqrt(vb_hat) + eps)
        else:
            W -= lr * gW / (np.abs(gW) + damping + eps)
            b -= lr * gb / (np.abs(gb) + damping + eps)

    return W, b


def fit_members(X, y, lam=0.0):
    return {
        name: train_custom_mlr_numpy(X, y, loss_type=loss, opt_type=opt, reg_type=reg, reg_lambda=lam, seed=99 + i)
        for i, (name, loss, opt, reg) in enumerate(MODEL_CONFIGS)
    }


def oof_member_probs(X_raw, y, n_folds=OOF_FOLDS, seed=SEED_CV, lam=0.0):
    oof = {name: np.zeros((len(y), 3)) for name in MODEL_NAMES}
    for tr_idx, va_idx in StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(X_raw, y):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_raw[tr_idx])
        X_va = sc.transform(X_raw[va_idx])
        for name, (W, b) in fit_members(X_tr, y[tr_idx], lam).items():
            oof[name][va_idx] = predict_from_weights(X_va, W, b)
    return oof


def member_scores(y, oof):
    rows = {}
    for name, probs in oof.items():
        m = compute_multiclass_metrics(y, probs)
        rows[name] = {"oof_mcc": m["multiclass_mcc"], "oof_acc": m["overall_accuracy"],
                      "oof_brier": m["brier_score"], "oof_f1": m["macro_f1"]}
    return pd.DataFrame(rows).T


def scheme_weights(members, scores, scheme):
    if scheme == "Equal":
        raw = np.ones(len(members))
    elif scheme == "Validation MCC":
        raw = np.array([max(scores.loc[m, "oof_mcc"], 0.0) for m in members])
    else:
        raw = np.array([1.0 / max(scores.loc[m, "oof_brier"], 1e-12) for m in members])
    return raw / raw.sum()


def inverse_brier_weights(members, brier):
    w = np.array([1.0 / brier[m] for m in members])
    return w / w.sum()


def combine(w, probs, members):
    return np.tensordot(w, np.stack([probs[m] for m in members]), axes=1)


def holdout_setup():
    train_df, test_df, X_train, y_train, X_test, y_test = load_data()
    weights = fit_members(X_train, y_train)
    test_probs = {name: predict_from_weights(X_test, W, b) for name, (W, b) in weights.items()}
    scores = member_scores(y_train, oof_member_probs(raw_features(train_df), y_train))
    ib = {em: scheme_weights(mem, scores, "Inverse Brier") for em, mem in ENSEMBLE_MEMBERS.items()}
    ens = {em: combine(ib[em], test_probs, mem) for em, mem in ENSEMBLE_MEMBERS.items()}
    return {
        "train_df": train_df, "test_df": test_df, "X_train": X_train, "y_train": y_train,
        "X_test": X_test, "y_test": y_test, "weights": weights, "test_probs": test_probs,
        "scores": scores, "ib_weights": ib, "ens": ens,
    }


def compute_multiclass_metrics(y_true, y_proba):
    y_pred = np.argmax(y_proba, axis=1)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    N = int(cm.sum())
    overall_acc = float(np.trace(cm) / N)

    ovr_accs, precs, senss, specs, npvs, f1s, yis, ovr_mccs, ovr_aucs = [], [], [], [], [], [], [], [], []
    per_class = {}
    y_bin = label_binarize(y_true, classes=[0, 1, 2])

    fpr_dict, tpr_dict = {}, {}
    for c in range(3):
        tp = int(cm[c, c])
        fn = int(cm[c, :].sum() - tp)
        fp = int(cm[:, c].sum() - tp)
        tn = int(N - tp - fn - fp)

        acc_c = (tp + tn) / N if N > 0 else 0.0
        prec_c = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        npv_c = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        sens_c = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec_c = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1_c = (2 * prec_c * sens_c / (prec_c + sens_c)) if (prec_c + sens_c) > 0 else 0.0
        yi_c = sens_c + spec_c - 1.0
        denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        mcc_c = float((tp * tn - fp * fn) / denom) if denom > 0 else 0.0

        if len(np.unique(y_bin[:, c])) == 2:
            fpr_c, tpr_c, _ = roc_curve(y_bin[:, c], y_proba[:, c])
            auc_c = float(auc(fpr_c, tpr_c))
        else:
            fpr_c, tpr_c = np.array([0.0, 1.0]), np.array([0.0, 1.0])
            auc_c = float("nan")
        fpr_dict[c], tpr_dict[c] = fpr_c, tpr_c

        ovr_accs.append(acc_c)
        precs.append(prec_c)
        npvs.append(npv_c)
        senss.append(sens_c)
        specs.append(spec_c)
        f1s.append(f1_c)
        yis.append(yi_c)
        ovr_mccs.append(mcc_c)
        ovr_aucs.append(auc_c)

        per_class[c] = {
            "class_name": CLASS_NAMES[c], "support": int(tp + fn), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "ovr_accuracy": float(acc_c), "precision": float(prec_c), "npv": float(npv_c),
            "sensitivity": float(sens_c), "specificity": float(spec_c), "f1": float(f1_c),
            "yi": float(yi_c), "mcc": float(mcc_c), "roc_auc": float(auc_c),
        }

    fpr_micro, tpr_micro, _ = roc_curve(y_bin.ravel(), y_proba.ravel())
    micro_auc = float(auc(fpr_micro, tpr_micro))

    all_fpr = np.unique(np.concatenate([fpr_dict[c] for c in range(3)]))
    mean_tpr = np.zeros_like(all_fpr)
    for c in range(3):
        mean_tpr += np.interp(all_fpr, fpr_dict[c], tpr_dict[c])
    mean_tpr /= 3.0
    macro_curve_auc = float(auc(all_fpr, mean_tpr))

    return {
        "n": N,
        "correct": int(np.trace(cm)),
        "errors": int(N - np.trace(cm)),
        "confusion_matrix": cm.tolist(),
        "overall_accuracy": overall_acc,
        "macro_ovr_accuracy": float(np.mean(ovr_accs)),
        "macro_precision": float(np.mean(precs)),
        "macro_npv": float(np.mean(npvs)),
        "macro_sensitivity": float(np.mean(senss)),
        "macro_specificity": float(np.mean(specs)),
        "macro_f1": float(np.mean(f1s)),
        "macro_yi": float(np.mean(yis)),
        "macro_ovr_mcc": float(np.mean(ovr_mccs)),
        "multiclass_mcc": float(matthews_corrcoef(y_true, y_pred)),
        "macro_curve_roc_auc": macro_curve_auc,
        "macro_mean_ovr_roc_auc": float(np.nanmean(ovr_aucs)),
        "micro_roc_auc": micro_auc,
        "brier_score": float(np.mean(np.sum((y_proba - y_bin) ** 2, axis=1))),
        "per_class": per_class,
    }


def _fast_auc(y_bin, score):
    n1 = int(np.sum(y_bin == 1))
    n0 = len(y_bin) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((np.sum(r[y_bin == 1]) - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def compute_multiclass_metrics_fast(y_true, y_proba):
    y_pred = np.argmax(y_proba, axis=1)
    cm = np.bincount(y_true * 3 + y_pred, minlength=9).reshape(3, 3)
    N = int(cm.sum())
    overall_acc = float(np.trace(cm) / N)

    ovr_accs, precs, senss, specs, npvs, f1s, yis, ovr_mccs, ovr_aucs = [], [], [], [], [], [], [], [], []
    per_class = {}
    y_bin = np.eye(3, dtype=np.int64)[y_true]

    for c in range(3):
        tp = int(cm[c, c])
        fn = int(cm[c, :].sum() - tp)
        fp = int(cm[:, c].sum() - tp)
        tn = int(N - tp - fn - fp)

        acc_c = (tp + tn) / N
        prec_c = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        npv_c = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        sens_c = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec_c = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1_c = (2 * prec_c * sens_c / (prec_c + sens_c)) if (prec_c + sens_c) > 0 else 0.0
        yi_c = sens_c + spec_c - 1.0
        denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        mcc_c = float((tp * tn - fp * fn) / denom) if denom > 0 else 0.0
        auc_c = _fast_auc(y_bin[:, c], y_proba[:, c])

        ovr_accs.append(acc_c)
        precs.append(prec_c)
        npvs.append(npv_c)
        senss.append(sens_c)
        specs.append(spec_c)
        f1s.append(f1_c)
        yis.append(yi_c)
        ovr_mccs.append(mcc_c)
        ovr_aucs.append(auc_c)
        per_class[c] = {
            "ovr_accuracy": acc_c, "precision": prec_c, "npv": npv_c, "sensitivity": sens_c,
            "specificity": spec_c, "f1": f1_c, "yi": yi_c, "mcc": mcc_c, "roc_auc": auc_c,
        }

    t_k = cm.sum(axis=1).astype(np.float64)
    p_k = cm.sum(axis=0).astype(np.float64)
    c_val = float(np.trace(cm))
    s_val = float(N)
    cov_xy = c_val * s_val - float(np.dot(t_k, p_k))
    cov_xx = s_val * s_val - float(np.dot(p_k, p_k))
    cov_yy = s_val * s_val - float(np.dot(t_k, t_k))
    mcc_denom = np.sqrt(cov_xx * cov_yy)

    return {
        "overall_accuracy": overall_acc,
        "macro_ovr_accuracy": float(np.mean(ovr_accs)),
        "macro_precision": float(np.mean(precs)),
        "macro_npv": float(np.mean(npvs)),
        "macro_sensitivity": float(np.mean(senss)),
        "macro_specificity": float(np.mean(specs)),
        "macro_f1": float(np.mean(f1s)),
        "macro_yi": float(np.mean(yis)),
        "macro_ovr_mcc": float(np.mean(ovr_mccs)),
        "multiclass_mcc": float(cov_xy / mcc_denom) if mcc_denom > 0 else 0.0,
        "macro_mean_ovr_roc_auc": float(np.nanmean(ovr_aucs)),
        "micro_roc_auc": _fast_auc(y_bin.ravel(), y_proba.ravel()),
        "brier_score": float(np.mean(np.sum((y_proba - y_bin) ** 2, axis=1))),
        "per_class": per_class,
    }


def compute_binary_metrics(y_true_bin, y_pred_bin, score=None):
    tp = int(np.sum((y_pred_bin == 1) & (y_true_bin == 1)))
    fn = int(np.sum((y_pred_bin == 0) & (y_true_bin == 1)))
    fp = int(np.sum((y_pred_bin == 1) & (y_true_bin == 0)))
    tn = int(np.sum((y_pred_bin == 0) & (y_true_bin == 0)))
    n = tp + fn + fp + tn
    acc = (tp + tn) / n if n > 0 else 0.0
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    roc_auc = float(roc_auc_score(y_true_bin, score)) if (score is not None and len(np.unique(y_true_bin)) == 2) else float("nan")
    return {
        "n": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "accuracy": float(acc), "sensitivity": float(sens),
        "specificity": float(spec), "ppv": float(ppv), "npv": float(npv), "yi": float(sens + spec - 1.0),
        "roc_auc": roc_auc,
    }


def compute_binary_metrics_fast(y_true_bin, y_pred_bin, score):
    tp = int(np.sum((y_pred_bin == 1) & (y_true_bin == 1)))
    fn = int(np.sum((y_pred_bin == 0) & (y_true_bin == 1)))
    fp = int(np.sum((y_pred_bin == 1) & (y_true_bin == 0)))
    tn = int(np.sum((y_pred_bin == 0) & (y_true_bin == 0)))
    n = tp + fn + fp + tn
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "accuracy": float((tp + tn) / n if n > 0 else 0.0), "sensitivity": float(sens), "specificity": float(spec),
        "ppv": float(tp / (tp + fp) if (tp + fp) > 0 else 0.0), "npv": float(tn / (tn + fn) if (tn + fn) > 0 else 0.0),
        "yi": float(sens + spec - 1.0), "roc_auc": _fast_auc(y_true_bin, score),
    }


def stratified_bootstrap_indices(y, n_boot=N_BOOTSTRAP, seed=SEED_BOOTSTRAP):
    rng = np.random.RandomState(seed)
    classes = np.unique(y)
    class_idx = {c: np.where(y == c)[0] for c in classes}
    boot_indices = []
    for _ in range(n_boot):
        sampled = [rng.choice(class_idx[c], size=len(class_idx[c]), replace=True) for c in classes]
        boot_indices.append(np.concatenate(sampled))
    return boot_indices


def ci_bounds(vals):
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return (float("nan"), float("nan"))
    return (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))


def exact_mcnemar(y_true, pred_a, pred_b):
    corr_a = pred_a == y_true
    corr_b = pred_b == y_true
    n10 = int(np.sum(corr_a & ~corr_b))
    n01 = int(np.sum(~corr_a & corr_b))
    n_disc = n10 + n01
    pval = float(binomtest(min(n10, n01), n=n_disc, p=0.5).pvalue) if n_disc > 0 else 1.0
    return {"a_right_b_wrong": n10, "a_wrong_b_right": n01, "discordant": n_disc, "exact_p_value": pval}


def make_standard_mlr():
    return LogisticRegression(penalty=None, solver="newton-cholesky", max_iter=1000, tol=1e-10)


def make_ridge_mlr():
    return LogisticRegression(penalty="l2", C=1.0, solver="newton-cholesky", max_iter=1000, tol=1e-10)


def make_lasso_mlr():
    return LogisticRegression(penalty="l1", C=1.0, solver="saga", max_iter=20000, tol=1e-8, random_state=42)


def sklearn_baselines():
    return {
        "Standard MLR": make_standard_mlr(),
        "Ridge MLR": make_ridge_mlr(),
        "Lasso MLR": make_lasso_mlr(),
        "Gaussian Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }


def tuned_models():
    return {
        "kNN": (KNeighborsClassifier(), KNN_GRID, lambda p: KNeighborsClassifier(**p)),
        "Decision Tree": (DecisionTreeClassifier(random_state=42), DT_GRID,
                          lambda p: DecisionTreeClassifier(random_state=42, **p)),
    }


def tune(estimator, grid, X, y):
    gs = GridSearchCV(estimator, grid, scoring="f1_macro",
                      cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED_CV), n_jobs=-1, refit=False)
    gs.fit(X, y)
    return dict(gs.best_params_)
