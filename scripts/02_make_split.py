"""Step 2 - define the analysis cohort and the stratified 80:20 train/holdout split.

The split is created once and written to disk so that (i) the autoencoder in
step 3 is trained on training-cohort scans only and (ii) every feature set and
algorithm in step 4 uses exactly the same patients.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as cfg                                  # noqa: E402
from src.data_loading import build_cohort, make_split          # noqa: E402
from src.image_preprocessing import read_id_list               # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--survival", default=cfg.SURVIVAL_CSV, type=Path)
    ap.add_argument("--clinical", default=cfg.CLINICAL_CSV, type=Path)
    ap.add_argument("--radiomics", default=cfg.RADIOMICS_CSV, type=Path)
    ap.add_argument("--ids", type=Path, help="optional CSV restricting the cohort to these image IDs")
    ap.add_argument("--output", default=cfg.SPLIT_CSV, type=Path)
    args = ap.parse_args()

    restrict = read_id_list(args.ids) if args.ids else None
    df, _ = build_cohort(cfg, args.survival, args.clinical, radiomics_csv=args.radiomics,
                         restrict_ids=restrict)
    split = make_split(df, cfg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(args.output, index=False)

    ev = df[cfg.EVENT_COL].values
    for name in ("train", "holdout"):
        m = (split["split"] == name).values
        print(f"{name:8s}: {m.sum():4d} patients, {ev[m].sum():3d} events")
    print(f"Split saved -> {args.output}")


if __name__ == "__main__":
    main()
