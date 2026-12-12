"""
preprocessing.py -- From the blazar DataFrame to the arrays given to TabPFN.

  * features: log10, then standardisation. Zeros and infinities become NaN, which TabPFN handles;
    a negative value (an LP_Index) also becomes NaN through the log;
  * labels: BLL -> 0, FSRQ -> 1; BCUs have no label;
  * samples: 80 / 20 % of the BLL + FSRQ, stratified by class.

Choices kept to reproduce the published results (Oukacha & Becherini 2025):
  * the log is taken of x + eps, with eps = 1 % of the smallest x > 0 over all features
    (3.6e-16, from nuFnu_syn): a shift of log10 smaller than 0.005;
  * the standardisation is fitted on the whole catalogue (BCUs and test included), not on the
    training sample alone.
"""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import FEATURES, LABELLED_CLASSES, LABELS, SEED, TEST_SIZE


def transform_features(df, features=FEATURES, standardize=True):
    """X (N, n_features), aligned with the rows of df: log10(x + eps), then standardisation
    (TabPFN; XGBoost, insensitive to scale, takes standardize=False).

    Args:
        df (pd.DataFrame): catalogue of blazars (dataframe.build_4lac).
        features (list): columns of df to transform.
        standardize (bool): standardise each column after the log10 (fitted on all the rows of df).

    Returns:
        np.ndarray: X, shape (N, n_features); NaN where the value is missing, zero, infinite or negative.
    """
    x = df[features].astype("float64").replace([0, np.inf, -np.inf], np.nan)   # the FITS columns are float32
    eps = max(x[x > 0].min().min() * 1e-2, 1e-20)
    with np.errstate(invalid="ignore"):      # log of a negative value -> NaN, on purpose
        logx = np.log10(x + eps).to_numpy()
    return StandardScaler().fit_transform(logx) if standardize else logx


def labelled_mask(df):
    """Boolean (N,): the source is a BLL or an FSRQ."""
    return df["CLASS"].isin(LABELLED_CLASSES).to_numpy()


def labels(df):
    """y: 0 (BLL) or 1 (FSRQ), for the labelled sources only (in the order of df)."""
    return df.loc[labelled_mask(df), "CLASS"].map(LABELS).to_numpy()


def split(df, X, test_size=TEST_SIZE, seed=SEED):
    """Training and test samples drawn from the BLL + FSRQ, stratified by class.

    Args:
        df (pd.DataFrame): catalogue of blazars (dataframe.build_4lac).
        X (np.ndarray): features aligned with the rows of df (transform_features), shape (N, n_features).
        test_size (float): fraction of the BLL + FSRQ kept for the test sample.
        seed (int): seed of the draw.

    Returns:
        tuple: (X_train, X_test, y_train, y_test): features (n, n_features) and labels (n,), 0 (BLL) or 1 (FSRQ).
    """
    y = labels(df)
    return train_test_split(X[labelled_mask(df)], y, test_size=test_size, stratify=y, random_state=seed)
