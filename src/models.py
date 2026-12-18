"""Survival pipelines (pre-processing -> feature selection -> model) and their grids."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.svm import FastSurvivalSVM

from .feature_selection import LassoCoxSelector, UnivariateCoxSelector

MODEL_NAMES = ["Elastic Net", "RSF", "GBS", "SSVM"]


def make_estimator(name, random_state):
    if name == "Elastic Net":
        return CoxnetSurvivalAnalysis(l1_ratio=0.5, alphas=[0.05], max_iter=100000)
    if name == "RSF":
        return RandomSurvivalForest(n_estimators=300, min_samples_split=10, min_samples_leaf=5,
                                    max_features="sqrt", n_jobs=1, random_state=random_state)
    if name == "GBS":
        return GradientBoostingSurvivalAnalysis(n_estimators=200, learning_rate=0.05,
                                                max_depth=2, random_state=random_state)
    if name == "SSVM":
        return FastSurvivalSVM(alpha=0.1, rank_ratio=1.0, max_iter=2000, random_state=random_state)
    raise ValueError(name)


def model_param_grid(name, quick=False):
    """Hyper-parameters tuned in the inner cross-validation loop."""
    if quick:
        return {
            "Elastic Net": {"model__alphas": [[0.05], [0.2]]},
            "RSF": {"model__min_samples_leaf": [5]},
            "GBS": {"model__learning_rate": [0.1]},
            "SSVM": {"model__alpha": [0.1]},
        }[name]
    return {
        "Elastic Net": {"model__alphas": [[a] for a in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)]},
        "RSF": {"model__min_samples_leaf": [3, 5, 10], "model__max_features": ["sqrt", 0.2]},
        "GBS": {"model__learning_rate": [0.05, 0.1], "model__max_depth": [1, 2]},
        "SSVM": {"model__alpha": [0.01, 0.1, 1.0]},
    }[name]


def selection_options(ks):
    """No selection, univariate Cox top-k, LASSO-Cox top-k."""
    selectors = [UnivariateCoxSelector(k=k) for k in ks] + [LassoCoxSelector(k=k) for k in ks]
    # keep pandas output (feature names) for selectors swapped in by the grid search
    return ["passthrough"] + [s.set_output(transform="pandas") for s in selectors]


def make_pipeline(model_name, numeric_cols, categorical_cols, cfg, memory=None):
    transformers = []
    if numeric_cols:
        transformers.append(("num", SimpleImputer(strategy="median"), numeric_cols))
    if categorical_cols:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical_cols))
    pre = ColumnTransformer(transformers, verbose_feature_names_out=False)

    pipe = Pipeline([
        ("impute", pre),
        ("variance", VarianceThreshold(cfg.LOW_VARIANCE_THRESHOLD)),
        ("scale", StandardScaler()),
        ("select", "passthrough"),
        ("model", make_estimator(model_name, cfg.RANDOM_STATE)),
    ], memory=memory)
    pipe.set_output(transform="pandas")
    return pipe


def full_param_grid(model_name, cfg, quick=False):
    grid = dict(model_param_grid(model_name, quick))
    grid["select"] = selection_options(cfg.SELECTION_K if not quick else cfg.SELECTION_K[:1])
    return grid


def risk_score(model, X):
    """Higher value = higher predicted risk, for every sksurv estimator."""
    est = model[-1] if isinstance(model, Pipeline) else model
    pred = np.asarray(model.predict(X), dtype=float)
    if not getattr(est, "_predict_risk_score", True):
        pred = -pred
    return pred


def describe_params(params):
    """Compact text description of a chosen configuration."""
    sel = params.get("select", "passthrough")
    parts = ["No selection" if sel == "passthrough" else repr(sel)]
    for k, v in params.items():
        if k.startswith("model__"):
            v = v[0] if isinstance(v, list) and len(v) == 1 else v
            parts.append(f"{k[7:]}={v}")
    return "; ".join(parts)
