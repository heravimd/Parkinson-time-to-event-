"""Step 4 - nested cross-validated survival modelling for the 7 feature configurations.

For every feature configuration x algorithm (Elastic-net Cox, RSF, GBS, SSVM):
  * outer 5-fold stratified CV on the training cohort estimates performance;
  * inside each outer training fold, a 5-fold inner CV jointly chooses the
    feature-selection strategy (none / univariate Cox top-k / LASSO-Cox top-k)
    and the model hyper-parameters;
  * imputation, low-variance filtering, scaling and selection are pipeline
    steps, so they are fitted on training folds only;
  * the configuration is then re-tuned on the whole training cohort, refitted
    and evaluated once on the holdout cohort (C-index, median-split log-rank).

Outputs (in --out-dir): cv_fold_results.csv, model_summary.csv,
cv_cindex_heatmap.png, holdout_cindex_heatmap.png, km_selected_models.png,
final_models.joblib.
"""
import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("PYTHONWARNINGS", "ignore")  # silence warnings in joblib workers

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as cfg                                          # noqa: E402
from src.data_loading import build_cohort, survival_array              # noqa: E402
from src.evaluation import (evaluate_holdout, fit_final, nested_cv,     # noqa: E402
                            stratified_splits)
from src.models import MODEL_NAMES, describe_params, full_param_grid, make_pipeline  # noqa: E402
from src.plotting import cindex_heatmap, km_risk_groups                # noqa: E402


def load_data(args):
    df, groups = build_cohort(cfg, args.survival, args.clinical,
                              radiomics_csv=args.radiomics, deep_csv=args.deep)
    split = pd.read_csv(args.split, dtype={cfg.ID_COL: str})
    df = df.merge(split[[cfg.ID_COL, "split"]], on=cfg.ID_COL, how="inner")
    missing = set(split[cfg.ID_COL]) - set(df[cfg.ID_COL])
    if missing:
        print(f"Warning: {len(missing)} split patients lack imaging features and are excluded")
    return df.reset_index(drop=True), groups


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--survival", default=cfg.SURVIVAL_CSV, type=Path)
    ap.add_argument("--clinical", default=cfg.CLINICAL_CSV, type=Path)
    ap.add_argument("--radiomics", default=cfg.RADIOMICS_CSV, type=Path)
    ap.add_argument("--deep", default=cfg.DEEP_FEATURES_CSV, type=Path)
    ap.add_argument("--split", default=cfg.SPLIT_CSV, type=Path)
    ap.add_argument("--out-dir", default=cfg.OUTPUT_DIR / "survival", type=Path)
    ap.add_argument("--feature-sets", nargs="+", default=list(cfg.FEATURE_SETS),
                    choices=list(cfg.FEATURE_SETS))
    ap.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES)
    ap.add_argument("--n-jobs", type=int, default=-1, help="parallel jobs for the inner grid search")
    ap.add_argument("--quick", action="store_true", help="tiny grids, for testing the code only")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df, groups = load_data(args)
    y = survival_array(df, cfg)
    is_train = (df["split"] == "train").values
    tr_idx, ho_idx = np.flatnonzero(is_train), np.flatnonzero(~is_train)
    y_tr, y_ho = y[tr_idx], y[ho_idx]
    ev_name, t_name = y.dtype.names
    print(f"Cohort: {len(df)} patients, {int(y[ev_name].sum())} events | "
          f"train {len(tr_idx)} ({int(y_tr[ev_name].sum())} events), "
          f"holdout {len(ho_idx)} ({int(y_ho[ev_name].sum())} events)")
    print("Features: " + ", ".join(f"{k}={len(v)}" for k, v in groups.items()))

    # identical outer partitions for every feature set and algorithm
    outer = stratified_splits(y_tr[ev_name], cfg.N_OUTER_FOLDS, cfg.RANDOM_STATE)

    cv_rows, summary_rows, bundle = [], [], {}
    for fs_name in args.feature_sets:
        cols = [c for g in cfg.FEATURE_SETS[fs_name] for c in groups[g]]
        cat = [c for c in cols if c in cfg.CATEGORICAL_CLINICAL]
        num = [c for c in cols if c not in cat]
        X = df[cols]
        X_tr, X_ho = X.iloc[tr_idx].reset_index(drop=True), X.iloc[ho_idx].reset_index(drop=True)
        print(f"\n=== {fs_name}: {len(cols)} input features ===")

        for model_name in args.models:
            t0 = time.time()
            cache = tempfile.mkdtemp(prefix="pdsurv_cache_")
            try:
                pipe = make_pipeline(model_name, num, cat, cfg, memory=cache)
                grid = full_param_grid(model_name, cfg, quick=args.quick)
                folds = nested_cv(pipe, grid, X_tr, y_tr, outer, cfg, args.n_jobs, label=model_name)
                final, params, inner_c = fit_final(pipe, grid, X_tr, y_tr, cfg, args.n_jobs)
            finally:
                shutil.rmtree(cache, ignore_errors=True)
            final.set_params(memory=None)
            hold, risk = evaluate_holdout(final, X_ho, y_ho)

            cv_rows.append(folds.assign(feature_set=fs_name, model=model_name))
            summary_rows.append({
                "feature_set": fs_name, "model": model_name,
                "cv_c_index_mean": folds["c_index"].mean(),
                "cv_c_index_std": folds["c_index"].std(),
                **hold,
                "final_config": describe_params(params),
                "n_features_used": final[:-1].transform(X_ho.iloc[:1]).shape[1],
            })
            bundle[(fs_name, model_name)] = {"pipeline": final, "holdout_risk": risk,
                                             "params": params}
            print(f"  {model_name}: CV {folds['c_index'].mean():.3f} ± {folds['c_index'].std():.3f} | "
                  f"holdout C {hold['holdout_c_index']:.3f}, log-rank p {hold['holdout_logrank_p']:.3f} "
                  f"({time.time() - t0:.0f}s)")

    cv_df = pd.concat(cv_rows, ignore_index=True)
    summary = pd.DataFrame(summary_rows)
    cv_df.to_csv(args.out_dir / "cv_fold_results.csv", index=False)
    summary.to_csv(args.out_dir / "model_summary.csv", index=False)

    # selected model per feature configuration = best mean nested-CV C-index
    selected = (summary.sort_values("cv_c_index_mean", ascending=False)
                       .groupby("feature_set", sort=False).head(1)
                       .set_index("feature_set").reindex(args.feature_sets).reset_index())
    selected.to_csv(args.out_dir / "selected_models.csv", index=False)

    cindex_heatmap(summary, "cv_c_index_mean", "Nested cross-validation (mean C-index)",
                   args.out_dir / "cv_cindex_heatmap.png", args.feature_sets, args.models)
    cindex_heatmap(summary, "holdout_c_index", "Holdout cohort (C-index)",
                   args.out_dir / "holdout_cindex_heatmap.png", args.feature_sets, args.models)

    panels = [{"title": f"{r.model} - {r.feature_set}",
               "risk": bundle[(r.feature_set, r.model)]["holdout_risk"],
               "c_index": r.holdout_c_index, "p": r.holdout_logrank_p}
              for r in selected.itertuples()]
    km_risk_groups(panels, y_ho[t_name], y_ho[ev_name], args.out_dir / "km_selected_models.png")

    joblib.dump({"models": bundle, "groups": groups, "selected": selected,
                 "train_ids": df.loc[tr_idx, cfg.ID_COL].tolist(),
                 "holdout_ids": df.loc[ho_idx, cfg.ID_COL].tolist()},
                args.out_dir / "final_models.joblib")
    print("\n" + summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nResults saved in {args.out_dir}")


if __name__ == "__main__":
    main()
