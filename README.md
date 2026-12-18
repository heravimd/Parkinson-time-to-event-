# Time-to-Cognitive-Impairment Prediction in Parkinson's Disease

Code for **"Time-to-Cognitive Impairment Prediction in Parkinson's Disease: A Survival
Machine-Learning Study Using Radiomics and Clinical Features"**
(M. M. Heravi, A. Gorji, A. Fathi Jouzdani).

The pipeline predicts time to MoCA-defined cognitive impairment (MoCA < 21) in patients
with Parkinson's disease from the PPMI cohort, using

* 19 baseline clinical and biological variables,
* 214 handcrafted PyRadiomics features (107 per putamen) from DAT-SPECT, and
* 2,000 deep features (1,000 per putamen) from a 3-D convolutional autoencoder,

combined into seven feature configurations and modelled with four survival algorithms
(elastic-net Cox, random survival forest, gradient-boosting survival analysis and
survival SVM) under nested five-fold cross-validation, with an independent 20 % holdout
cohort, Kaplan–Meier risk stratification and surrogate-model SHAP interpretation.

## Repository layout

```
├── scripts/
│   ├── 01_extract_radiomics.py        # putamen segmentation + PyRadiomics features
│   ├── 02_make_split.py               # analysis cohort + stratified 80:20 split
│   ├── 03_extract_deep_features.py    # 3-D autoencoder (trained on the training cohort only)
│   ├── 04_run_survival_analysis.py    # nested CV, holdout evaluation, heatmaps, KM curves
│   └── 05_shap_interpretation.py      # surrogate-model SHAP for the selected models
├── src/
│   ├── config.py                      # all paths and parameters
│   ├── image_preprocessing.py         # loading, normalisation, L/R putamen segmentation
│   ├── radiomics_features.py          # PyRadiomics wrapper
│   ├── autoencoder.py                 # Conv3D autoencoder, patch extraction, training
│   ├── data_loading.py                # merging tables, first scan per patient, split
│   ├── feature_selection.py           # univariate Cox and LASSO-Cox selectors
│   ├── models.py                      # pipelines and hyper-parameter grids
│   ├── evaluation.py                  # nested CV, C-index, log-rank test
│   ├── interpretation.py              # surrogate SHAP
│   └── plotting.py                    # heatmaps and Kaplan–Meier figures
├── data/README.md                     # expected input files (PPMI data not included)
├── tests/make_synthetic_data.py       # toy dataset for checking the code
├── CHANGES.md                         # corrections relative to the original notebooks
└── requirements.txt
```

## Installation

```bash
git clone https://github.com/heravimd/Parkinson-time-to-event-.git
cd Parkinson-time-to-event-
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.13, scikit-learn 1.9, scikit-survival 0.28, PyTorch 2.x and
PyRadiomics 3.1.0. A GPU is used for the autoencoder if available but is not required.

## Data

PPMI data cannot be shared. Put the files described in [`data/README.md`](data/README.md)
in `data/` (or point to them with the command-line options of each script).

## Running the pipeline

```bash
python scripts/01_extract_radiomics.py --qc-dir outputs/qc     # QC overlays are optional
python scripts/02_make_split.py
python scripts/03_extract_deep_features.py
python scripts/04_run_survival_analysis.py --n-jobs -1
python scripts/05_shap_interpretation.py
```

Every script has `--help`. Step 4 is the slow one (seven feature sets × four algorithms ×
seven feature-selection options × hyper-parameter grid × 5 inner × 6 outer fits); it can
be split across machines with `--feature-sets` and `--models`.

### Methods implemented

| Step | Implementation |
|---|---|
| Pre-processing | 20-slice axial slab, clipping to the 95th–100th intensity percentile and min–max scaling, gamma transform for contrast |
| Segmentation | Threshold at the 98th percentile of non-zero voxels, two largest components, left/right by centroid world x-coordinate, binary dilation |
| Handcrafted radiomics | PyRadiomics, original image, first-order, shape, GLCM, GLRLM, GLSZM, GLDM, NGTDM, per side |
| Deep radiomics | Three strided Conv3D blocks (16-32-64) → FC bottleneck of 1,000; 100 epochs, Adam (lr 1e-3), MSE; trained on training-cohort patches only |
| Split | 80:20 stratified by event (`RANDOM_STATE = 421`) |
| Pre-processing inside CV | median imputation (most-frequent + one-hot for PIGD), removal of features constant in the training fold, standardisation |
| Feature selection (inner CV) | none, univariate Cox score-test top-k, LASSO-Cox top-k (k = 10, 20, 50) |
| Models | `CoxnetSurvivalAnalysis` (l1_ratio 0.5), `RandomSurvivalForest`, `GradientBoostingSurvivalAnalysis`, `FastSurvivalSVM` |
| Validation | outer 5-fold CV (identical partitions for all configurations) for performance; inner 5-fold CV for selection + hyper-parameters; final model re-tuned on the full training cohort and evaluated once on the holdout |
| Metrics | Harrell's C-index; holdout median-split Kaplan–Meier curves with 95 % CI and log-rank test |
| Interpretation | random-forest regression surrogate of each selected model's risk scores, SHAP (TreeExplainer) on the holdout, surrogate R² reported |

The "selected model" of each feature configuration (used for the KM figure and SHAP) is the
algorithm with the highest mean nested-CV C-index; the holdout is never used for selection.

### Outputs

```
outputs/features/putamen_radiomics_lr.csv      outputs/features/putamen_deepfeatures_lr.csv
outputs/split.csv                              outputs/features/autoencoder.pt
outputs/survival/cv_fold_results.csv           per outer fold C-index and chosen configuration
outputs/survival/model_summary.csv             CV mean ± SD, holdout C-index, log-rank p, final configuration
outputs/survival/selected_models.csv
outputs/survival/{cv,holdout}_cindex_heatmap.png
outputs/survival/km_selected_models.png
outputs/survival/shap/*_beeswarm.png, *_shap_importance.csv, surrogate_fidelity.csv
```

## Testing the code without PPMI data

```bash
python tests/make_synthetic_data.py --out tests/toy_data --n 80
T=tests/toy_data; O=$T/out
python scripts/01_extract_radiomics.py --input-dir $T/images --output $O/radiomics.csv
python scripts/02_make_split.py --survival $T/survival.csv --clinical $T/clinical.csv --radiomics $O/radiomics.csv --output $O/split.csv
python scripts/03_extract_deep_features.py --input-dir $T/images --split $O/split.csv --output $O/deep.csv --epochs 3
python scripts/04_run_survival_analysis.py --survival $T/survival.csv --clinical $T/clinical.csv --radiomics $O/radiomics.csv --deep $O/deep.csv --split $O/split.csv --out-dir $O/survival --quick
python scripts/05_shap_interpretation.py --survival $T/survival.csv --clinical $T/clinical.csv --radiomics $O/radiomics.csv --deep $O/deep.csv --results-dir $O/survival
```

## Notes

* **Slab position.** `SLAB_CENTER = 54` reproduces the original notebooks, which centred the
  20-slice slab on `shape[1] // 2` (109 // 2) although the slab is cut along axis 2. Check the
  QC overlays (`--qc-dir`) to confirm that the slab covers the putamen in your images.
* **Different segmentation settings for the two imaging pipelines.** The handcrafted
  pipeline uses gamma 1.1 and a 5-voxel mask dilation, the deep pipeline gamma 2.0 and a
  2-voxel dilation, as in the original work (`src/config.py`).
* See [`CHANGES.md`](CHANGES.md) for the corrections made to the original notebooks.

## Data and acknowledgements

Data used in this work were obtained from the PPMI database
(<https://www.ppmi-info.org/access-data-specimens/download-data>), ClinicalTrials.gov
NCT01141023. PPMI is funded by the Michael J. Fox Foundation for Parkinson's Research and
funding partners (<https://www.ppmi-info.org/fundingpartners>).

## Citation

If you use this code, please cite the paper (citation details to be added on publication).
