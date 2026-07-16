"""Encoding model: RidgeCV readout on frozen CLIP features + honest eval."""
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, LeaveOneGroupOut

ALPHAS = np.logspace(-2, 4, 20)


def _fit_predict_cv(X, y, splits):
    """Pooled out-of-fold predictions across all folds."""
    y_pred = np.full(len(y), np.nan)
    for tr, te in splits:
        if len(tr) < 3 or len(te) == 0:
            continue  # degenerate fold: skip, never crash
        m = RidgeCV(alphas=ALPHAS)
        m.fit(X[tr], y[tr])
        y_pred[te] = m.predict(X[te])
    return y_pred


def _metrics(y, y_pred):
    ok = ~np.isnan(y_pred)
    if ok.sum() < 3 or np.std(y[ok]) == 0 or np.std(y_pred[ok]) == 0:
        return {"pearson_r": None, "spearman_rho": None, "n": int(ok.sum())}
    r, _ = pearsonr(y[ok], y_pred[ok])
    rho, _ = spearmanr(y[ok], y_pred[ok])
    return {"pearson_r": round(float(r), 4),
            "spearman_rho": round(float(rho), 4),
            "n": int(ok.sum())}


def eval_kfold(X, y, n_splits=5, seed=0):
    kf = KFold(n_splits=min(n_splits, len(y)), shuffle=True, random_state=seed)
    y_pred = _fit_predict_cv(X, y, kf.split(X))
    return _metrics(y, y_pred), y_pred


def eval_lobo(X, y, groups):
    """LeaveOneGroupOut by brand — the honest eval. Merges singleton groups
    into a single 'misc' group so no fold is degenerate."""
    groups = np.asarray(groups)
    uniq, counts = np.unique(groups, return_counts=True)
    singletons = set(uniq[counts == 1])
    groups = np.array(["_misc" if g in singletons else g for g in groups])
    if len(np.unique(groups)) < 2:
        return {"pearson_r": None, "spearman_rho": None, "n": 0}, np.full(len(y), np.nan)
    logo = LeaveOneGroupOut()
    y_pred = _fit_predict_cv(X, y, logo.split(X, y, groups))
    return _metrics(y, y_pred), y_pred


def fit_full(X, y) -> RidgeCV:
    m = RidgeCV(alphas=ALPHAS)
    m.fit(X, y)
    return m
