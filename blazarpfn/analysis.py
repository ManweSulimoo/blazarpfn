"""
analysis.py -- From P_BLL to the blazar populations and their properties.

  * populations: FSRQ-like (P_BLL < 0.2), Transition (0.2 <= P_BLL <= 0.9), BL Lac-like (P_BLL > 0.9);
  * categories of figure 3: FSRQ and BLL from 4LAC, BCUs split into BCU_FSRQ / BCU / BCU_BLL;
  * statistics of a property per population: range, mean and ±1 sigma, in physical units
    (not in log, even when the property is plotted in log), like the numbers quoted in the paper;
  * unified scheme (figure 9): the mean ± 1 sigma interval of several properties, per population.
"""
import numpy as np
import pandas as pd

from .config import P_BLL_BINS, POPULATIONS


def population(p_bll, bins=P_BLL_BINS):
    """Population of each source (NaN if P_BLL is unknown); bounds: [0, 0.2[, [0.2, 0.9], ]0.9, 1].

    Args:
        p_bll (array-like or pd.Series): P_BLL of each source, NaN if unknown.
        bins (list): bounds of the populations; only bins[1] and bins[2] are used.

    Returns:
        pd.Series: "FSRQ-like", "Transition" or "BL Lac-like" (None if P_BLL is unknown), with the index
        of p_bll if it has one.
    """
    p = np.asarray(p_bll, dtype=float)
    lo, hi = bins[1], bins[2]
    out = np.select([p < lo, p <= hi, p > hi], POPULATIONS, default="")
    return pd.Series(np.where(np.isnan(p), None, out), index=getattr(p_bll, "index", None), dtype=object)


def category(cat, bins=P_BLL_BINS):
    """FSRQ, BLL (4LAC classes); BCU_FSRQ, BCU, BCU_BLL (BCUs according to their population).

    Args:
        cat (pd.DataFrame): catalogue with the CLASS and BLL_Proba columns (embeddings.with_embeddings).
        bins (list): bounds of the populations (see population).

    Returns:
        pd.Series: the category of each source, with the index of cat.
    """
    pop = population(cat["BLL_Proba"], bins)
    bcu = {"FSRQ-like": "BCU_FSRQ", "Transition": "BCU", "BL Lac-like": "BCU_BLL"}
    return cat["CLASS"].where(cat["CLASS"] != "BCU", pop.map(bcu))


def population_mask(p_bll, name, bins=P_BLL_BINS):
    """Boolean: the source belongs to the population name."""
    return (population(p_bll, bins) == name).to_numpy()


def population_stats(cat, feature, bins=P_BLL_BINS):
    """Per population: range, mean and mean ± 1 sigma of feature (sources where it is known).

    Args:
        cat (pd.DataFrame): catalogue with the BLL_Proba column (embeddings.with_embeddings).
        feature (str): column of cat, in physical units.
        bins (list): bounds of the populations (see population).

    Returns:
        pd.DataFrame: one row per population; columns n, min, max, mean, -1sigma and +1sigma.
    """
    df = cat.dropna(subset=[feature, "BLL_Proba"])
    rows = []
    for name in POPULATIONS:
        v = df.loc[population_mask(df["BLL_Proba"], name, bins), feature].astype(float)
        rows.append({"population": name, "n": len(v), "min": v.min(), "max": v.max(),
                     "mean": v.mean(), "-1sigma": v.mean() - v.std(), "+1sigma": v.mean() + v.std()})
    return pd.DataFrame(rows).set_index("population")


def intervals(cat, features, bins=P_BLL_BINS):
    """Figure 9 as a table: -1sigma and +1sigma bounds of each property (columns), per population.

    Args:
        cat (pd.DataFrame): catalogue with the BLL_Proba column (embeddings.with_embeddings).
        features (list): columns of cat.
        bins (list): bounds of the populations (see population).

    Returns:
        pd.DataFrame: one row per population; two-level columns (property, "-1sigma" or "+1sigma").
    """
    return pd.concat({f: population_stats(cat, f, bins)[["-1sigma", "+1sigma"]] for f in features}, axis=1)


def population_counts(cat, bins=P_BLL_BINS):
    """Number of sources per population and per 4LAC class."""
    return pd.crosstab(population(cat["BLL_Proba"], bins).rename("population"), cat["CLASS"]).reindex(POPULATIONS)
