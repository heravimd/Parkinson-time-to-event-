"""Step 3 - deep radiomic features from a 3-D convolutional autoencoder.

The autoencoder is trained on left and right putamen patches of the
*training cohort only* (from split.csv) and its encoder is then applied to
every scan in the cohort. Output: one row per scan, columns
`deep_feat_###_Left` / `deep_feat_###_Right` (2 x LATENT_DIM features).
"""
import argparse
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as cfg                                         # noqa: E402
from src.autoencoder import (ConvAutoencoder3D, encode_patches,          # noqa: E402
                             extract_patch, set_seed, train_autoencoder)
from src.image_preprocessing import (image_id_from_path, list_images,    # noqa: E402
                                     preprocess_and_segment, save_mask)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", default=cfg.IMAGE_DIR, type=Path)
    ap.add_argument("--split", default=cfg.SPLIT_CSV, type=Path)
    ap.add_argument("--output", default=cfg.DEEP_FEATURES_CSV, type=Path)
    ap.add_argument("--model-out", type=Path, default=None,
                    help="where to save encoder weights (default: next to --output)")
    ap.add_argument("--mask-dir", type=Path, help="optional folder for the L/R putamen masks")
    ap.add_argument("--epochs", type=int, default=cfg.AE_EPOCHS)
    ap.add_argument("--latent-dim", type=int, default=cfg.LATENT_DIM)
    args = ap.parse_args()

    set_seed(cfg.RANDOM_STATE)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    split = pd.read_csv(args.split, dtype={cfg.ID_COL: str})
    train_ids = set(split.loc[split["split"] == "train", cfg.ID_COL])
    files = list_images(args.input_dir, cfg.FILE_PATTERN, ids=split[cfg.ID_COL])
    print(f"{len(files)} scans in the cohort ({len(train_ids)} in the training cohort); device={device}")

    # -- 1. segment and crop patches ---------------------------------------
    records = []
    for path in files:
        image_id = image_id_from_path(path)
        try:
            s = preprocess_and_segment(path, cfg, cfg.DEEP_GAMMA, cfg.DEEP_MASK_MARGIN)
        except ValueError as e:
            print(f"  {image_id}: segmentation failed ({e})")
            continue
        for side, mask in [("Right", s["right"]), ("Left", s["left"])]:
            if args.mask_dir and mask.any():
                save_mask(mask, s["affine"], s["img"].header,
                          args.mask_dir / f"{image_id}_seg_{side[0]}.nii.gz")
            patch = extract_patch(s["seg_input"], mask, cfg.PATCH_SIZE)
            if patch is None:
                print(f"  {image_id}: {side} putamen not found")
                continue
            records.append({"image_id": image_id, "side": side, "patch": patch})

    patches = np.stack([r["patch"] for r in records])
    is_train = np.array([r["image_id"] in train_ids for r in records])
    print(f"{len(records)} patches; training the autoencoder on {is_train.sum()} training-cohort patches")

    # -- 2. train on the training cohort only -------------------------------
    model = ConvAutoencoder3D(args.latent_dim, cfg.PATCH_SIZE)
    model, history = train_autoencoder(model, patches[is_train], args.epochs,
                                       cfg.AE_BATCH_SIZE, cfg.AE_LR, device, cfg.RANDOM_STATE)

    # -- 3. encode every patch ---------------------------------------------
    latent = encode_patches(model, patches, device)
    names = [f"deep_feat_{i:03d}" for i in range(latent.shape[1])]
    rows = OrderedDict()
    for rec, vec in zip(records, latent):
        row = rows.setdefault(rec["image_id"], {cfg.ID_COL: rec["image_id"]})
        row.update({f"{n}_{rec['side']}": float(v) for n, v in zip(names, vec)})

    df = pd.DataFrame(list(rows.values()))
    df = df[[cfg.ID_COL] + sorted(c for c in df.columns if c != cfg.ID_COL)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    model_out = args.model_out or args.output.with_name("autoencoder.pt")
    torch.save(model.state_dict(), model_out)
    pd.DataFrame({"epoch": np.arange(1, len(history) + 1), "mse": history}).to_csv(
        args.output.with_name("autoencoder_training_loss.csv"), index=False)
    print(f"Saved {len(df)} scans x {df.shape[1] - 1} deep features -> {args.output}")
    print(f"Final training MSE: {history[-1]:.6f}; weights -> {model_out}")


if __name__ == "__main__":
    main()
