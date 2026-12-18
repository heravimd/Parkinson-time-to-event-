"""Load, merge and split the survival, clinical and imaging-feature tables."""
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sksurv.util import Surv


def _image_number(image_id):
    """'I1144561' -> 1144561 (PPMI image IDs increase with acquisition order)."""
    m = re.search(r"\d+", str(image_id))
    return int(m.group()) if m else np.inf


def _category_label(v):
    """1.0 / '1' / 1 -> '1'; missing -> NaN."""
    if pd.isna(v):
        return np.nan
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


def load_survival(path, cfg):
    """One row per patient: the first DAT-SPECT scan, with time/event."""
    df = pd.read_csv(path)
    df[cfg.ID_COL] = df[cfg.ID_COL].astype(str)
    df[cfg.TIME_COL] = pd.to_numeric(df[cfg.TIME_COL], errors="coerce")
    df[cfg.EVENT_COL] = pd.to_numeric(df[cfg.EVENT_COL], errors="coerce")

    n0 = len(df)
    df = df.dropna(subset=[cfg.TIME_COL, cfg.EVENT_COL])
    if len(df) < n0:
        print(f"Dropped {n0 - len(df)} rows with missing time/event")

    # first scan per patient: numeric image ID, not lexicographic string order
    if cfg.PATIENT_ID_COL in df.columns:
        df = (df.assign(_order=df[cfg.ID_COL].map(_image_number))
                .sort_values([cfg.PATIENT_ID_COL, "_order"])
                .drop_duplicates(cfg.PATIENT_ID_COL, keep="first")
                .drop(columns="_order"))

    # scikit-survival needs strictly positive times
    nonpos = df[cfg.TIME_COL] <= 0
    if nonpos.any():
        eps = df.loc[~nonpos, cfg.TIME_COL].min() / 2
        print(f"Replacing {nonpos.sum()} non-positive times by {eps:g}")
        df.loc[nonpos, cfg.TIME_COL] = eps
    df[cfg.EVENT_COL] = df[cfg.EVENT_COL].astype(int)
    return df.reset_index(drop=True)


def load_clinical(path, cfg):
    df = pd.read_csv(path, na_values=cfg.MISSING_TOKENS, keep_default_na=True)
    feature_cols = [c for c in df.columns if c != cfg.PATIENT_ID_COL]
    for c in feature_cols:
        if c in cfg.CATEGORICAL_CLINICAL:
            df[c] = df[c].map(_category_label).astype(object)
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df, feature_cols


def load_feature_table(path, cfg):
    df = pd.read_csv(path)
    if cfg.ID_COL not in df.columns:            # extraction scripts write 'image_id'
        df = df.rename(columns={df.columns[0]: cfg.ID_COL})
    df[cfg.ID_COL] = df[cfg.ID_COL].astype(str)
    return df, [c for c in df.columns if c != cfg.ID_COL]


def build_cohort(cfg, survival_csv, clinical_csv, radiomics_csv=None, deep_csv=None,
                 restrict_ids=None):
    """Merge all tables (inner join on imaging, left join on clinical).

    Returns the merged DataFrame and a dict of feature-column lists by modality.
    """
    df = load_survival(survival_csv, cfg)
    groups = {}

    for name, path in [("radiomics", radiomics_csv), ("deep", deep_csv)]:
        if path is None:
            continue
        feats, cols = load_feature_table(path, cfg)
        df = df.merge(feats, on=cfg.ID_COL, how="inner")
        groups[name] = cols

    if restrict_ids is not None:
        df = df[df[cfg.ID_COL].isin({str(i) for i in restrict_ids})]

    clin, clin_cols = load_clinical(clinical_csv, cfg)
    df[cfg.PATIENT_ID_COL] = df[cfg.PATIENT_ID_COL].astype(clin[cfg.PATIENT_ID_COL].dtype)
    df = df.merge(clin, on=cfg.PATIENT_ID_COL, how="left")
    groups["clinical"] = clin_cols

    no_clin = df[clin_cols].isna().all(axis=1).sum()
    if no_clin:
        print(f"Warning: {no_clin} patients have no clinical data")
    return df.reset_index(drop=True), groups


def make_split(df, cfg):
    """Stratified (by event) train/holdout split. Returns a DataFrame of IDs."""
    idx_train, idx_hold = train_test_split(
        np.arange(len(df)), test_size=cfg.HOLDOUT_SIZE,
        random_state=cfg.RANDOM_STATE, stratify=df[cfg.EVENT_COL].values)
    split = np.where(np.isin(np.arange(len(df)), idx_train), "train", "holdout")
    return pd.DataFrame({cfg.ID_COL: df[cfg.ID_COL].values,
                         cfg.PATIENT_ID_COL: df[cfg.PATIENT_ID_COL].values,
                         "split": split})


def survival_array(df, cfg):
    return Surv.from_arrays(event=df[cfg.EVENT_COL].astype(bool).values,
                            time=df[cfg.TIME_COL].astype(float).values)
