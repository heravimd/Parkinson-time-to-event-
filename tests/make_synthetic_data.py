"""Create a small synthetic dataset with the same layout as the real inputs.

Used only to check that the pipeline runs end to end; the numbers mean nothing.

    python tests/make_synthetic_data.py --out tests/toy_data --n 80
"""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd


def blob(shape, centre, radii):
    grid = np.indices(shape).astype(float)
    d = sum(((grid[i] - centre[i]) / radii[i]) ** 2 for i in range(3))
    return np.exp(-d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("tests/toy_data"))
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    (args.out / "images").mkdir(parents=True, exist_ok=True)

    shape = (91, 109, 91)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [-90, -126, -72]                    # MNI 2 mm grid, RAS+

    surv, clin = [], []
    for i in range(args.n):
        pid, iid = 3000 + i, f"I{100000 + 7 * i}"
        uptake = rng.uniform(0.4, 1.0, size=2)          # left / right putamen
        vol = (uptake[0] * blob(shape, (32, 60, 54), (4, 7, 4))
               + uptake[1] * blob(shape, (58, 60, 54), (4, 7, 4))
               + 0.05 * rng.random(shape)).astype(np.float32) * 100
        nib.save(nib.Nifti1Image(vol, affine), args.out / "images" / f"{iid}.nii")

        age = rng.normal(62, 9)
        hazard = np.exp(0.06 * (age - 62) - 1.5 * (uptake.mean() - 0.7))
        t_event, t_cens = rng.exponential(12 / hazard), rng.uniform(1, 11)
        surv.append({"patient_id": pid, "image_id": iid,
                     "time": round(min(t_event, t_cens), 3), "event": int(t_event <= t_cens)})
        clin.append({
            "patient_id": pid, "age": round(age, 1), "abeta42": rng.normal(800, 200),
            "asyn": rng.normal(1500, 400), "hallucination": int(rng.random() < 0.05),
            "mds-updrs-iii": rng.normal(20, 8), "pigd": rng.choice(["1", "2", "3", "."]),
            "ptau": rng.normal(14, 4), "ttau": rng.normal(170, 50), "uric_acid": rng.normal(300, 60),
            "disease_duration": rng.normal(3500, 500), "scopa_aut": rng.normal(9, 5),
            "gds": rng.normal(5, 2), "apoe": rng.choice([2, 3, 4, np.nan]),
            "education": rng.choice([12, 15, 18, np.nan]), "gender": rng.integers(0, 2),
            "rbd": int(rng.random() < 0.2), "oh_d": int(rng.random() < 0.05),
            "diabetes_d": int(rng.random() < 0.05), "hypertension_d": int(rng.random() < 0.2),
        })
    # an extra later scan for one patient, to exercise the first-scan rule
    surv.append({**surv[0], "image_id": "I999999"})
    pd.DataFrame(surv).to_csv(args.out / "survival.csv", index=False)
    pd.DataFrame(clin).to_csv(args.out / "clinical.csv", index=False)
    print(f"Synthetic data written to {args.out}")


if __name__ == "__main__":
    main()
