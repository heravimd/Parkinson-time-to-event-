"""Step 1 - segment left/right putamen and extract handcrafted PyRadiomics features.

Output: one row per scan, columns `<feature>_Left` / `<feature>_Right`
(107 features per side, 214 in total).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as cfg                                     # noqa: E402
from src.image_preprocessing import (image_id_from_path, list_images,  # noqa: E402
                                     preprocess_and_segment, read_id_list,
                                     save_mask, save_qc_figure)
from src.radiomics_features import build_extractor, extract_features  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", default=cfg.IMAGE_DIR, type=Path)
    ap.add_argument("--output", default=cfg.RADIOMICS_CSV, type=Path)
    ap.add_argument("--ids", type=Path, help="optional CSV listing the image IDs to process")
    ap.add_argument("--mask-dir", type=Path, help="optional folder for the L/R putamen masks")
    ap.add_argument("--qc-dir", type=Path, help="optional folder for QC overlay PNGs")
    args = ap.parse_args()

    ids = read_id_list(args.ids) if args.ids else None
    files = list_images(args.input_dir, cfg.FILE_PATTERN, ids=ids)
    if not files:
        sys.exit(f"No NIfTI files found in {args.input_dir}")
    print(f"Processing {len(files)} scans")

    extractor = build_extractor(cfg.RADIOMICS_PARAMS)
    rows, failures = [], []
    for i, path in enumerate(files, 1):
        image_id = image_id_from_path(path)
        try:
            s = preprocess_and_segment(path, cfg, cfg.RADIOMICS_GAMMA, cfg.RADIOMICS_MASK_MARGIN)
        except ValueError as e:
            failures.append((image_id, str(e)))
            continue

        if args.qc_dir:
            save_qc_figure(s["seg_input"], s["right"], s["left"], image_id,
                           args.qc_dir / f"{image_id}_qc.png")

        row = {cfg.ID_COL: image_id}
        for side, mask in [("Right", s["right"]), ("Left", s["left"])]:
            if not mask.any():
                failures.append((image_id, f"{side} putamen not found"))
                continue
            if args.mask_dir:
                save_mask(mask, s["affine"], s["img"].header,
                          args.mask_dir / f"{image_id}_seg_{side[0]}.nii.gz")
            try:
                feats = extract_features(extractor, s["norm"], mask, s["affine"])
            except Exception as e:                      # PyRadiomics raises generic errors
                failures.append((image_id, f"{side}: {e}"))
                continue
            row.update({f"{k}_{side}": v for k, v in feats.items()})
        rows.append(row)
        if i % 50 == 0:
            print(f"  {i}/{len(files)}")

    df = pd.DataFrame(rows)
    df = df[[cfg.ID_COL] + sorted(c for c in df.columns if c != cfg.ID_COL)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Saved {len(df)} scans x {df.shape[1] - 1} features -> {args.output}")
    if failures:
        log = args.output.with_name(args.output.stem + "_failures.csv")
        pd.DataFrame(failures, columns=[cfg.ID_COL, "reason"]).to_csv(log, index=False)
        print(f"{len(failures)} problems logged -> {log}")


if __name__ == "__main__":
    main()
