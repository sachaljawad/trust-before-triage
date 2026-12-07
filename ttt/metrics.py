import numpy as np
from sklearn.metrics import cohen_kappa_score, roc_auc_score

from . import config as C


def ece(p, y, n_bins=15):
    conf, correct = p.max(1), (p.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += abs(correct[m].mean() - conf[m].mean()) * m.mean()
    return total


def binary_ece(prob, target, n_bins=15):
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (prob >= lo) & (prob < hi) if hi < 1 else (prob >= lo)
        if m.any():
            total += abs(target[m].mean() - prob[m].mean()) * m.mean()
    return total


def aurc(unc, correct):
    order = np.argsort(unc, kind="stable")
    risk = np.cumsum(1 - correct[order]) / np.arange(1, len(order) + 1)
    return risk.mean()


def acc_at(unc, correct, frac):
    k = max(1, int(round(len(unc) * frac)))
    return correct[np.argsort(unc, kind="stable")[:k]].mean()


def _safe_auc(t, s):
    return roc_auc_score(t, s) if 0 < t.mean() < 1 else np.nan


# ---------------------------------------------------------------- referral policy
def p_referable(p):
    return p[:, 2:].sum(1)


def choose_thresholds(p, unc, y, target_sens=C.TARGET_SENS, extra_defer=C.EXTRA_DEFER):
    pr, is_ref = p_referable(p), y >= 2
    if not is_ref.any():
        return 0.5, float("inf")
    t_ref = float(np.quantile(pr[is_ref], 1 - target_sens))
    rest = pr < t_ref
    t_unc = float(np.quantile(unc[rest], 1 - extra_defer)) if rest.any() else float("inf")
    return t_ref, t_unc


def refer(p, unc, t_ref, t_unc):
    return (p_referable(p) >= t_ref) | (unc >= t_unc)


def referral_metrics(p, unc, y, t_ref, t_unc):
    r, is_ref = refer(p, unc, t_ref, t_unc), y >= 2
    auto = ~r
    return {
        "ReferralRate": r.mean(),
        "RefSensitivity": r[is_ref].mean() if is_ref.any() else np.nan,
        "Specificity": auto[~is_ref].mean() if (~is_ref).any() else np.nan,
        "MissedReferable": int((auto & is_ref).sum()),
        "AutoClearedNPV": (~is_ref[auto]).mean() if auto.any() else np.nan,
    }


# ---------------------------------------------------------------- all metrics for one method on one split
def all_metrics(p, unc, y, thr):
    pred = p.argmax(1)
    correct = (pred == y).astype(float)
    pr, is_ref = p_referable(p), (y >= 2).astype(float)
    m = {
        "QWK": cohen_kappa_score(y, pred, weights="quadratic"),
        "Acc": correct.mean(),
        "ECE": ece(p, y),
        "RefECE": binary_ece(pr, is_ref),
        "NLL": -np.log(p[np.arange(len(y)), y] + 1e-12).mean(),
        "Brier": np.mean(np.sum((p - np.eye(5)[y]) ** 2, 1)),
        "RefAUC": _safe_auc(is_ref, pr),
        "AURC": aurc(unc, correct),
        "ErrAUROC": _safe_auc(1 - correct, unc),
        "Acc@80%": acc_at(unc, correct, 0.8),
    }
    m.update(referral_metrics(p, unc, y, *thr))
    return m


# ---------------------------------------------------------------- conformal (stretch)
def conformal_qhat(p_cal, y_cal, alpha=0.1):
    s = 1 - p_cal[np.arange(len(y_cal)), y_cal]
    n = len(s)
    return np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")


def conformal_report(p, y, qhat):
    sets = p >= 1 - qhat
    cov = sets[np.arange(len(y)), y]
    out = {"coverage": cov.mean(), "avg_set_size": sets.sum(1).mean()}
    out.update({f"cov_grade{g}": cov[y == g].mean() for g in range(5) if (y == g).any()})
    return out
