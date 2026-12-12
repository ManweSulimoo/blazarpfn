"""
Consistency tests (pytest tests/, ~13 s; without TabPFN). They check that each step does what it
claims, and recover the paper's numbers from the published table:
  * data: 3120 blazars (1335 BLL, 670 FSRQ, 1115 BCU), decoded text, consistent Eddington ratio;
  * preprocessing: X aligned with the catalogue, NaN where the value is missing, stratified 1604 / 401 samples;
  * frame: the Procrustes alignment recovers a known rotation (or reflection) and translation;
  * populations: the bounds 0.2 and 0.9 belong to the transition;
  * published table: mean redshift ± 1 sigma of each population and 42 CLB candidates, as in the paper;
  * classification, on synthetic data: nested cross-validation of XGBoost (the folds of cross_validate,
    hyperparameters searched on the training part only) and paired differences between two models.
The tests that read data/ are skipped if the files are missing.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from blazarpfn.analysis import population, population_stats                       # noqa: E402
from blazarpfn.config import DATA_DIR, FEATURES, FITS_4LAC_LOW, REFERENCE_CSV       # noqa: E402

needs_data = pytest.mark.skipif(not (DATA_DIR / FITS_4LAC_LOW).exists(), reason="data missing from data/")
needs_reference = pytest.mark.skipif(not (DATA_DIR / REFERENCE_CSV).exists(), reason="published table missing")


@pytest.fixture(scope="module")
def df():
    """Catalogue of the 4LAC-DR3 blazars (build_4lac), shared by the tests of the module."""
    from blazarpfn.dataframe import build_4lac
    return build_4lac()


@needs_data
def test_catalogue(df):
    """Number of blazars per class, decoded text and consistent Eddington ratio."""
    assert len(df) == 3120
    assert df["CLASS"].value_counts().to_dict() == {"BLL": 1335, "BCU": 1115, "FSRQ": 670}
    assert (df["Flags"] == 0).all() and df.index.equals(pd.RangeIndex(len(df)))
    assert set(df["SED_class"].dropna()) == {"LSP", "ISP", "HSP"}                   # decoded, not b'LSP'
    assert df["PREDICTED_CLASS"].isna().sum() == 1115
    known = df["logMBH"].notna()
    assert known.sum() == 860
    # L_Edd = 1.26e38 (M / Msun) erg/s
    ratio = df.loc[known, "L_edd"] / 10 ** df.loc[known, "logMBH"]
    assert np.allclose(ratio, 1.257e38, rtol=1e-3)


@needs_data
def test_preprocessing(df):
    """X aligned with the catalogue, NaN where the value is missing or negative, stratified samples."""
    from blazarpfn.preprocessing import split, transform_features
    X = transform_features(df)
    assert X.shape == (3120, len(FEATURES))
    raw = df[FEATURES].replace([0, np.inf, -np.inf], np.nan)
    assert (np.isnan(X) == (raw.isna() | (raw < 0)).to_numpy()).all()          # NaN = missing value or < 0
    assert np.allclose(np.nanmean(X, axis=0), 0, atol=1e-12)
    X_train, X_test, y_train, y_test = split(df, X)
    assert (len(y_train), len(y_test)) == (1604, 401)
    assert abs(y_train.mean() - y_test.mean()) < 0.01                           # stratified


def test_alignment():
    """Projection.align recovers a known rotation (with a reflection) and translation."""
    from blazarpfn.embeddings import Projection
    rng = np.random.default_rng(0)
    xy = rng.normal(size=(200, 2))
    angle = 2.0
    r = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]) @ np.diag([1, -1])
    target = xy @ r + np.array([3.0, -1.0])
    p = Projection(pca=None, umap=None)
    p.align(xy, target)
    assert np.allclose(xy @ p.rotation + p.offset, target)


def test_population_bounds():
    """The bounds 0.2 and 0.9 belong to the transition; an unknown P_BLL gives None."""
    p = pd.Series([0.0, 0.1999, 0.2, 0.5, 0.9, 0.9001, 1.0, np.nan])
    assert population(p).tolist() == ["FSRQ-like", "FSRQ-like", "Transition", "Transition", "Transition",
                                      "BL Lac-like", "BL Lac-like", None]


@needs_data
@needs_reference
def test_paper_numbers(df):
    """From the published table: mean redshift ± 1 sigma of each population and CLB candidates, as in the paper."""
    from blazarpfn.dataframe import clb_candidates, load_kang_clbs
    from blazarpfn.embeddings import load_reference, with_embeddings
    cat = with_embeddings(df, load_reference())
    z = population_stats(cat, "Redshift")
    paper = {"FSRQ-like": (1.25, 0.59, 1.90), "Transition": (0.79, 0.20, 1.40), "BL Lac-like": (0.40, 0.03, 0.77)}
    for name, values in paper.items():
        assert np.allclose(z.loc[name, ["mean", "-1sigma", "+1sigma"]].astype(float), values, atol=0.011), name
    assert cat["Source_Name"].isin(clb_candidates(load_kang_clbs())).sum() == 42


def test_nested_cross_validate(monkeypatch):
    """Nested cross-validation on synthetic data: the folds of cross_validate, search on the training part only."""
    from sklearn.datasets import make_classification
    from sklearn.model_selection import StratifiedKFold
    from blazarpfn import classification as clf
    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    searched, tune = [], clf.tune_xgboost
    def spy(X_train, y_train, **kw):                                  # rows given to the hyperparameter search
        """tune_xgboost, recording the rows it is given."""
        searched.append(X_train)
        return tune(X_train, y_train, **kw)
    monkeypatch.setattr(clf, "tune_xgboost", spy)
    folds, params = clf.nested_cross_validate(X, y, n_splits=3, n_trials=2)
    assert len(folds) == len(params) == 3
    assert ((folds >= 0) & (folds <= 1)).all().all()
    for k, (train, test) in enumerate(StratifiedKFold(n_splits=3).split(X, y)):
        assert np.array_equal(searched[k], X[train])                  # the search never sees the outer test part
        same = clf.cross_validate(clf.xgboost(params[k]), X, y, n_splits=3).iloc[k]
        pd.testing.assert_series_equal(folds.iloc[k], same)           # the folds of cross_validate


def test_paired_differences():
    """Differences computed fold by fold, whatever the order of the rows; ValueError if a fold is missing."""
    from blazarpfn.classification import paired_differences
    folds = pd.DataFrame({
        "model": ["TabPFN"] * 4 + ["XGBoost"] * 4,
        "accuracy": [0.92, 0.95, 0.90, 0.93, 0.90, 0.92, 0.91, 0.89],
        "auc": [0.97, 0.96, 0.98, 0.95, 0.93, 0.94, 0.97, 0.98],
    }, index=[0, 1, 2, 3, 3, 1, 0, 2])                                # fold number; XGBoost rows in another order
    # per fold, TabPFN - XGBoost: accuracy 0.01, 0.03, 0.01, 0.03; auc 0, 0.02, 0, 0.02 (std with ddof = 0)
    assert paired_differences(folds).to_dict() == {
        "TabPFN - XGBoost": {"accuracy": "+0.020 ± 0.010", "auc": "+0.010 ± 0.010"}}
    with pytest.raises(ValueError):
        paired_differences(folds.iloc[:-1])                           # an XGBoost fold missing
