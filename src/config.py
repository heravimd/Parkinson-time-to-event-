"""Central configuration for the PD time-to-cognitive-impairment pipeline.

Every script reads its defaults from here; most values can also be overridden
on the command line (see ``python scripts/<script>.py --help``).
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (relative to the repository root unless absolute)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
OUTPUT_DIR = REPO_ROOT / "outputs"

IMAGE_DIR = DATA_DIR / "images"                 # DAT-SPECT NIfTI files (<image_id>.nii[.gz])
SURVIVAL_CSV = DATA_DIR / "survival.csv"        # patient_id, image_id, time, event
CLINICAL_CSV = DATA_DIR / "clinical.csv"        # patient_id + 19 clinical/biological variables

RADIOMICS_CSV = OUTPUT_DIR / "features" / "putamen_radiomics_lr.csv"
DEEP_FEATURES_CSV = OUTPUT_DIR / "features" / "putamen_deepfeatures_lr.csv"
SPLIT_CSV = OUTPUT_DIR / "split.csv"

# ---------------------------------------------------------------------------
# Column names
# ---------------------------------------------------------------------------
ID_COL = "image_id"
PATIENT_ID_COL = "patient_id"
TIME_COL = "time"      # years to MoCA < 21 or censoring
EVENT_COL = "event"    # 1 = MoCA-defined cognitive impairment, 0 = censored

# Clinical variables that are categorical (one-hot encoded inside the CV folds).
# PIGD = tremor-dominant / PIGD / indeterminate motor subtype.
CATEGORICAL_CLINICAL = ["pigd"]
# Strings that mean "missing" in the PPMI exports.
MISSING_TOKENS = [".", "", "NA", "N/A", "nan"]

# ---------------------------------------------------------------------------
# Image pre-processing and putamen segmentation
# ---------------------------------------------------------------------------
FILE_PATTERN = "*.nii*"
SLAB_CENTER = 54          # axial slice index around which the slab is cut (see README)
SLAB_HALF_WIDTH = 10      # slab = [center - 10, center + 10) -> 20 axial slices
NORM_LOWER_PCT = 95       # intensity window used for clipping / min-max scaling
NORM_UPPER_PCT = 100
BRIGHT_PERCENTILE = 98    # threshold on non-zero voxels used for segmentation
MIN_ROI_SIZE_VOXELS = 20

# Values used to generate the published feature sets (kept separate on purpose).
RADIOMICS_GAMMA = 1.1
RADIOMICS_MASK_MARGIN = 5     # binary-dilation iterations
DEEP_GAMMA = 2.0
DEEP_MASK_MARGIN = 2

# PyRadiomics: 7 feature families, original image only.
# NOTE: images are min-max scaled to [0, 1], so a fixed bin *count* is used.
# The original notebook used binWidth=25, which put every ROI voxel into a
# single grey level and made all texture features constant.
RADIOMICS_PARAMS = {
    "imageType": {"Original": {}},
    "featureClass": {
        "firstorder": [], "shape": [], "glcm": [], "glrlm": [],
        "glszm": [], "gldm": [], "ngtdm": [],
    },
    "setting": {
        "binCount": 32,
        "resampledPixelSpacing": None,
        "label": 1,
    },
}

# ---------------------------------------------------------------------------
# Autoencoder (deep radiomics)
# ---------------------------------------------------------------------------
PATCH_SIZE = (32, 32, 16)
LATENT_DIM = 1000          # per putamen -> 2 x 1000 = 2000 deep features
AE_EPOCHS = 100
AE_BATCH_SIZE = 8
AE_LR = 1e-3

# ---------------------------------------------------------------------------
# Survival modelling
# ---------------------------------------------------------------------------
RANDOM_STATE = 421
HOLDOUT_SIZE = 0.20
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 5
LOW_VARIANCE_THRESHOLD = 0.0      # drop features that are constant in the training fold
SELECTION_K = (10, 20, 50)        # top-k for univariate Cox and LASSO-Cox selection

FEATURE_SETS = {
    "Clinical": ["clinical"],
    "Radiomics": ["radiomics"],
    "Deep radiomics": ["deep"],
    "Clinical + Radiomics": ["clinical", "radiomics"],
    "Clinical + Deep radiomics": ["clinical", "deep"],
    "Radiomics + Deep radiomics": ["radiomics", "deep"],
    "Clinical + Radiomics + Deep radiomics": ["clinical", "radiomics", "deep"],
}

# ---------------------------------------------------------------------------
# SHAP surrogate
# ---------------------------------------------------------------------------
SHAP_TOP_N = 10
SURROGATE_TREES = 500
SURROGATE_MIN_LEAF = 2
