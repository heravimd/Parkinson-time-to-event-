"""Surrogate-model SHAP interpretation of fitted survival pipelines.

Because RSF, GBS, SSVM and penalised Cox models do not share a SHAP-compatible
prediction function, a random-forest regression surrogate is trained to
reproduce each selected model's risk scores from the features that model
actually uses (after imputation, variance filtering, scaling and selection).
SHAP values of the surrogate are then computed with TreeExplainer.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from .models import risk_score


def model_inputs(pipeline, X):
    """Features exactly as seen by the final estimator (DataFrame with names)."""
    Xt = pipeline[:-1].transform(X)
    names = pipeline[:-1].get_feature_names_out()
    return pd.DataFrame(np.asarray(Xt), columns=names)


def explain_with_surrogate(pipeline, X_train, X_holdout, cfg, display_names=None):
    Xtr = model_inputs(pipeline, X_train)
    Xho = model_inputs(pipeline, X_holdout)
    r_tr = risk_score(pipeline[-1], Xtr)
    r_ho = risk_score(pipeline[-1], Xho)

    surrogate = RandomForestRegressor(
        n_estimators=cfg.SURROGATE_TREES, min_samples_leaf=cfg.SURROGATE_MIN_LEAF,
        random_state=cfg.RANDOM_STATE, n_jobs=-1)
    surrogate.fit(Xtr, r_tr)

    fidelity = {
        "n_features_used": Xtr.shape[1],
        "surrogate_train_r2": r2_score(r_tr, surrogate.predict(Xtr)),
        "surrogate_holdout_r2": r2_score(r_ho, surrogate.predict(Xho)),
        "surrogate_holdout_mae": mean_absolute_error(r_ho, surrogate.predict(Xho)),
    }

    explainer = shap.TreeExplainer(surrogate)
    explanation = explainer(Xho)
    if display_names:
        explanation.feature_names = [display_names.get(c, c) for c in Xho.columns]

    importance = pd.DataFrame({
        "feature": Xho.columns,
        "mean_abs_shap": np.abs(explanation.values).mean(axis=0),
        "mean_shap": explanation.values.mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    return explanation, importance, fidelity


def save_beeswarm(explanation, title, path, top_n=10):
    plt.figure()
    shap.plots.beeswarm(explanation, max_display=top_n, show=False)
    plt.title(title, fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close("all")
