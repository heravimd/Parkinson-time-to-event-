"""Survival-aware feature selectors usable inside scikit-learn pipelines.

* UnivariateCoxSelector - ranks features by the univariate Cox proportional-
  hazards score-test statistic and keeps the top k.
* LassoCoxSelector      - fits a LASSO-penalised Cox path and keeps the k
  features with the largest non-zero |coefficient| at the first penalty on
  the path where at least k features are active.

Both are fitted on the training fold only (they are pipeline steps).
"""
import warnings

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin
from sklearn.utils.validation import check_is_fitted, validate_data


def _event_time(y):
    event_field, time_field = y.dtype.names
    return np.asarray(y[event_field], dtype=bool), np.asarray(y[time_field], dtype=float)


def cox_score_statistics(X, event, time):
    """Univariate Cox score-test chi-square for every column of X (Breslow ties).

    U_j = sum_events (x_ij - mean_{risk set}(x_j))
    I_j = sum_events  var_{risk set}(x_j)
    chi2_j = U_j^2 / I_j
    """
    X = np.asarray(X, dtype=float)
    order = np.argsort(time, kind="mergesort")
    t, Xs = time[order], X[order]
    # suffix sums over the risk set {k : t_k >= t_i}
    s0 = np.arange(len(t), 0, -1, dtype=float)
    s1 = np.cumsum(Xs[::-1], axis=0)[::-1]
    s2 = np.cumsum(Xs[::-1] ** 2, axis=0)[::-1]

    ev_idx = np.flatnonzero(event[order])
    start = np.searchsorted(t, t[ev_idx], side="left")     # first index of the tie group
    n_risk = s0[start][:, None]
    mean = s1[start] / n_risk
    var = s2[start] / n_risk - mean ** 2

    U = (Xs[ev_idx] - mean).sum(axis=0)
    I = var.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = np.where(I > 1e-12, U ** 2 / I, 0.0)
    return np.nan_to_num(chi2)


class UnivariateCoxSelector(SelectorMixin, BaseEstimator):
    def __init__(self, k=10):
        self.k = k

    def fit(self, X, y):
        X = validate_data(self, X, reset=True)
        event, time = _event_time(y)
        self.scores_ = cox_score_statistics(X, event, time)
        k = min(self.k, X.shape[1])
        self.support_ = np.zeros(X.shape[1], dtype=bool)
        self.support_[np.argsort(-self.scores_, kind="mergesort")[:k]] = True
        return self

    def _get_support_mask(self):
        check_is_fitted(self, "support_")
        return self.support_

    def __repr__(self, N_CHAR_MAX=700):
        return f"UnivariateCox(top-{self.k})"


class LassoCoxSelector(SelectorMixin, BaseEstimator):
    def __init__(self, k=10, alpha_min_ratio=0.01, n_alphas=100, max_iter=100000):
        self.k = k
        self.alpha_min_ratio = alpha_min_ratio
        self.n_alphas = n_alphas
        self.max_iter = max_iter

    def fit(self, X, y):
        from sksurv.linear_model import CoxnetSurvivalAnalysis

        X = validate_data(self, X, reset=True)
        p = X.shape[1]
        k = min(self.k, p)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                path = CoxnetSurvivalAnalysis(
                    l1_ratio=1.0, alpha_min_ratio=self.alpha_min_ratio,
                    n_alphas=self.n_alphas, max_iter=self.max_iter,
                ).fit(X, y)
            coefs = np.abs(path.coef_)                       # (p, n_alphas)
            n_active = (coefs > 0).sum(axis=0)
            reached = np.flatnonzero(n_active >= k)
            col = reached[0] if reached.size else coefs.shape[1] - 1
            scores = coefs[:, col]
        except (ArithmeticError, ValueError):
            # numerical failure of the path: fall back to univariate Cox ranking
            event, time = _event_time(y)
            scores = np.zeros(p)
            uni = cox_score_statistics(X, event, time)
            scores[np.argsort(-uni)[:k]] = 1.0

        ranked = np.argsort(-scores, kind="mergesort")
        ranked = [j for j in ranked if scores[j] > 0][:k]
        if not ranked:                                       # nothing entered the path
            event, time = _event_time(y)
            ranked = list(np.argsort(-cox_score_statistics(X, event, time))[:1])
        self.scores_ = scores
        self.support_ = np.zeros(p, dtype=bool)
        self.support_[ranked] = True
        return self

    def _get_support_mask(self):
        check_is_fitted(self, "support_")
        return self.support_

    def __repr__(self, N_CHAR_MAX=700):
        return f"LASSO-Cox(top-{self.k})"
