"""
config.py -- Paths, catalogues and features, read from a single place by every module.

The data are not versioned: they live in DATA_DIR (./data by default), which can be moved with the
BLAZAR_DATA_DIR environment variable.
"""
import os
from pathlib import Path

# --- paths
ROOT = Path(__file__).resolve().parents[1]  # repository root
DATA_DIR = Path(os.environ.get("BLAZAR_DATA_DIR", ROOT / "data"))

# --- input files (all public)
FITS_4LAC_LOW = "table-4LAC-DR3-l.fits"     # 4LAC-DR3, |b| < 10 deg (Ajello et al. 2022)
FITS_4LAC_HIGH = "table-4LAC-DR3-h.fits"    # 4LAC-DR3, |b| > 10 deg
KANG_CLB_TXT = "khang_clbs.txt"             # CLB candidates (Kang et al. 2025, MRT table)
PALIYA_CSV = "paliya2021_blazars.csv"       # local cache of the VizieR table below
REFERENCE_CSV = "df_blazar_unification.csv" # Zenodo table of Oukacha & Becherini (2025): frame of the figures

# --- VizieR: black-hole masses and disk luminosities (Paliya et al. 2021, ApJS 253, 46)
PALIYA_VIZIER_ID = "J/ApJS/253/46/blazars"
VIZIER_SERVER = "vizier.cfa.harvard.edu"    # mirror; the main server is vizier.cds.unistra.fr

# --- blazar classes kept
BLAZAR_CLASSES = ["BLL", "FSRQ", "BCU"]
LABELLED_CLASSES = ["BLL", "FSRQ"]          # BCUs are the ones to classify
LABELS = {"BLL": 0, "FSRQ": 1}

# --- samples
TEST_SIZE = 0.2                             # fraction of the BLL + FSRQ kept for testing (stratified)
SEED = 42                                   # split, PCA and UMAP

# --- TabPFN and 2D projection
TABPFN_SEED = 0                             # internal seed of TabPFNClassifier (its default value)
DEVICE = os.environ.get("BLAZAR_DEVICE", "cpu")   # "mps" (Apple GPU) or "cuda": ~6x faster, but
                                                  # P_BLL changes by ~1e-2; only the CPU reproduces the paper
N_PCA = 70                                  # components kept before UMAP (4 estimators x 192 -> 70).
                                            # The paper's text says 50; the published table comes from 70.
EMBEDDING_COLUMNS = ["embeddings_0", "embeddings_1"]

# --- features: TabPFN (log10 + standardisation) and XGBoost, the baseline model (log10 only)
FEATURES = [
    "nu_syn", "PL_Index", "Pivot_Energy", "Variability_Index", "Energy_Flux100",
    "Frac_Variability", "LP_Index", "nuFnu_syn", "Highest_energy",
]
FEATURES_XGB = ["PL_Index", "nu_syn", "Pivot_Energy", "Frac_Variability", "LP_Index", "Variability_Index"]

# --- classification
CV_FOLDS = 10                               # stratified cross-validation
N_BOOTSTRAP = 50                            # resampled TabPFN models: uncertainty of P_BLL
N_OPTUNA_TRIALS = 100                       # XGBoost hyperparameter search
N_PERMUTATIONS = 10                         # repeats of the permutation importance (XGBoost)
N_PERMUTATIONS_TABPFN = 3                   # ... and for TabPFN, much slower to predict

# --- P_BLL: thresholds of the three populations (FSRQ-like < 0.2 <= transition <= 0.9 < BL Lac-like)
P_BLL_BINS = [0.0, 0.2, 0.9, 1.0]
POPULATIONS = ["FSRQ-like", "Transition", "BL Lac-like"]

# --- BCUs classified with confidence (the boxes of the paper's Fig. C.4): bootstrap uncertainty of P_BLL
#     below BCU_MAX_UNCERTAINTY, and P_BLL < 0.2 (FSRQ side, P_BLL_BINS[1]) or P_BLL > BCU_BLL_THRESHOLD.
#     As in the paper, 0.8 is looser than the 0.9 that defines the BL Lac-like population.
BCU_BLL_THRESHOLD = 0.8
BCU_MAX_UNCERTAINTY = 0.1

# --- the paper's zones in the frame of the published table: centre (x, y), width, height,
#     label position and background colour
ELLIPSES = {
    "BL Lac-like": dict(xy=(10, 5.25), width=6, height=12, label_xy=(6, 4), color="#e0f7fa"),
    "Transition": dict(xy=(4, 11), width=7, height=4, label_xy=(9.5, 12), color="#cfdaf2"),
    "FSRQ-like": dict(xy=(-2, 8), width=7, height=5, label_xy=(-4, 5), color="#f2e3cf"),
}

# --- sources highlighted on the figures (ASSOC1 names)
HIGHLIGHT_SOURCES = ["3C 273", "PKS 0736+01", "3C 66A", "PKS 2155-304", "3C 279", "PKS 1440-389", "S2 0109+22"]
