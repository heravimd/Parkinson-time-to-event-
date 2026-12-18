"""Step 5 - surrogate-model SHAP interpretation of the selected survival models.

For each feature configuration, the model selected in step 4 (best nested-CV
C-index) is explained: a random-forest regressor is trained on the training
cohort to reproduce that model's risk scores, its fidelity (R^2) is reported,
and SHAP values are computed for the holdout cohort. Use --all to explain
every feature-set x model combination.
"""
import argparse
import re
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as cfg                                          # noqa: E402
from src.data_loading import build_cohort                              # noqa: E402
from src.interpretation import explain_with_surrogate, save_beeswarm   # noqa: E402

DISPLAY_NAMES = {
    "age": "Age", "mds-updrs-iii": "MDS-UPDRS-III", "scopa_aut": "SCOPA-AUT",
    "ttau": "TTAU", "ptau": "PTAU", "gds": "GDS", "abeta42": "Aβ42", "asyn": "α-synuclein",
    "uric_acid": "Uric acid", "hypertension_d": "Hypertension", "diabetes_d": "Diabetes",
    "oh_d": "Orthostatic hypotension", "rbd": "RBD", "apoe": "APOE", "gender": "Gender",
    "education": "Education", "disease_duration": "Disease duration",
    "hallucination": "Hallucinations",
}


def slug(text):
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--survival", default=cfg.SURVIVAL_CSV, type=Path)
    ap.add_argument("--clinical", default=cfg.CLINICAL_CSV, type=Path)
    ap.add_argument("--radiomics", default=cfg.RADIOMICS_CSV, type=Path)
    ap.add_argument("--deep", default=cfg.DEEP_FEATURES_CSV, type=Path)
    ap.add_argument("--results-dir", default=cfg.OUTPUT_DIR / "survival", type=Path)
    ap.add_argument("--all", action="store_true", help="explain every feature set x model")
    args = ap.parse_args()

    bundle = joblib.load(args.results_dir / "final_models.joblib")
    out_dir = args.results_dir / "shap"
    out_dir.mkdir(parents=True, exist_ok=True)

    df, groups = build_cohort(cfg, args.survival, args.clinical,
                              radiomics_csv=args.radiomics, deep_csv=args.deep)
    df = df.set_index(cfg.ID_COL)
    train, hold = df.loc[bundle["train_ids"]], df.loc[bundle["holdout_ids"]]

    targets = (list(bundle["models"]) if args.all
               else [(r.feature_set, r.model) for r in bundle["selected"].itertuples()])

    fidelity_rows = []
    for fs_name, model_name in targets:
        pipe = bundle["models"][(fs_name, model_name)]["pipeline"]
        cols = [c for g in cfg.FEATURE_SETS[fs_name] for c in groups[g]]
        X_tr, X_ho = train[cols].reset_index(drop=True), hold[cols].reset_index(drop=True)

        expl, importance, fid = explain_with_surrogate(pipe, X_tr, X_ho, cfg, DISPLAY_NAMES)
        name = slug(f"{fs_name}_{model_name}")
        importance.to_csv(out_dir / f"{name}_shap_importance.csv", index=False)
        save_beeswarm(expl, f"{model_name} - {fs_name}\nsurrogate R² (holdout) = "
                            f"{fid['surrogate_holdout_r2']:.2f}",
                      out_dir / f"{name}_beeswarm.png", cfg.SHAP_TOP_N)
        fidelity_rows.append({"feature_set": fs_name, "model": model_name, **fid})
        top = ", ".join(importance["feature"].head(5))
        print(f"{model_name} | {fs_name}: surrogate R² train {fid['surrogate_train_r2']:.2f}, "
              f"holdout {fid['surrogate_holdout_r2']:.2f} | top: {top}")

    pd.DataFrame(fidelity_rows).to_csv(out_dir / "surrogate_fidelity.csv", index=False)
    print(f"SHAP results saved in {out_dir}")


if __name__ == "__main__":
    main()
