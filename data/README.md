# Input data

The data come from the Parkinson's Progression Markers Initiative (PPMI,
<https://www.ppmi-info.org>) and cannot be redistributed. Request access from
PPMI and place the files here (or pass other paths on the command line).

| File | Content |
|---|---|
| `images/<image_id>.nii` | Baseline DAT-SPECT scans (PPMI processed images, 91 × 109 × 91, 2 mm). The file name (without extension) is the PPMI image ID, e.g. `I1144561.nii`. |
| `survival.csv` | `patient_id, image_id, time, event` — `time` in years from the baseline scan to the first visit with MoCA < 21 (`event = 1`) or to the last MoCA assessment (`event = 0`, censored). If a patient has several scans, the earliest image ID is used. |
| `clinical.csv` | `patient_id` plus the 19 baseline clinical/biological variables: `age, abeta42, asyn, hallucination, mds-updrs-iii, pigd, ptau, ttau, uric_acid, disease_duration, scopa_aut, gds, apoe, education, gender, rbd, oh_d, diabetes_d, hypertension_d`. Missing values may be blank or `.`. `pigd` (motor subtype) is treated as categorical; all other variables as numeric. |

To check the code without PPMI data, generate a synthetic dataset with
`python tests/make_synthetic_data.py --out tests/toy_data` (see the main README).
