"""Nested cross-validation, holdout evaluation and Kaplan-Meier risk stratification."""
import warnings

import numpy as np
import pandas as pd
from lifelines.statistics import logrank_test
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning, FitFailedWarning
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sksurv.metrics import concordance_index_censored

from .models import describe_params, risk_score


def stratified_splits(event, n_splits, seed):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(event)), event))


def harrell_c(y, risk):
    ev, t = y.dtype.names
    return concordance_index_censored(y[ev], y[t], risk)[0]


def median_split_logrank(time, event, risk):
    """High (>= median) vs low (< median) predicted risk; returns (p, n_low, n_high)."""
    high = risk >= np.median(risk)
    if high.sum() < 2 or (~high).sum() < 2:
        return np.nan, int((~high).sum()), int(high.sum())
    p = logrank_test(time[high], time[~high], event[high], event[~high]).p_value
    return float(p), int((~high).sum()), int(high.sum())


def _grid_search(pipe, grid, X, y, cfg, n_jobs):
    ev = y[y.dtype.names[0]]
    inner = stratified_splits(ev, cfg.N_INNER_FOLDS, cfg.RANDOM_STATE)
    gs = GridSearchCV(clone(pipe), grid, cv=inner, n_jobs=n_jobs,
                      error_score=np.nan, refit=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.simplefilter("ignore", category=FitFailedWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        warnings.simplefilter("ignore", category=RuntimeWarning)
        gs.fit(X, y)
    return gs


def nested_cv(pipe, grid, X, y, outer_splits, cfg, n_jobs=1, label=""):
    """Outer folds estimate performance; inner folds pick selection + hyper-parameters."""
    rows = []
    for fold, (tr, va) in enumerate(outer_splits, 1):
        gs = _grid_search(pipe, grid, X.iloc[tr], y[tr], cfg, n_jobs)
        c = harrell_c(y[va], risk_score(gs.best_estimator_, X.iloc[va]))
        rows.append({"fold": fold, "c_index": c,
                     "inner_c_index": gs.best_score_,
                     "selected_config": describe_params(gs.best_params_)})
        print(f"    {label} fold {fold}: C = {c:.3f}  [{rows[-1]['selected_config']}]")
    return pd.DataFrame(rows)


def fit_final(pipe, grid, X_train, y_train, cfg, n_jobs=1):
    """Tune on the whole training cohort with inner CV and refit the best pipeline."""
    gs = _grid_search(pipe, grid, X_train, y_train, cfg, n_jobs)
    return gs.best_estimator_, gs.best_params_, gs.best_score_


def evaluate_holdout(model, X_hold, y_hold):
    ev, t = y_hold.dtype.names
    risk = risk_score(model, X_hold)
    c = harrell_c(y_hold, risk)
    p, n_low, n_high = median_split_logrank(y_hold[t], y_hold[ev].astype(int), risk)
    return {"holdout_c_index": c, "holdout_logrank_p": p,
            "n_low_risk": n_low, "n_high_risk": n_high}, risk
