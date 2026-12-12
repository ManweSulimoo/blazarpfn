"""
dataframe.py -- From the catalogue files to the DataFrame of 4LAC-DR3 blazars (one row per source).

  * 4LAC-DR3: low- and high-latitude tables concatenated, unflagged sources, classes BLL / FSRQ / BCU;
  * central engine: black-hole masses and disk luminosities from Paliya et al. (2021), hence the
    Eddington ratio L_disk / L_Edd (NaN for the sources missing from their table);
  * changing-look blazar (CLB) candidates from Kang et al. (2025).

The DataFrame has an index 0..N-1: the embeddings computed later are aligned with it by position.
"""
import numpy as np
import pandas as pd
from astropy import constants as const
from astropy import units as u
from astropy.table import Table

from .config import (
    BLAZAR_CLASSES, DATA_DIR, FITS_4LAC_HIGH, FITS_4LAC_LOW, KANG_CLB_TXT, LABELLED_CLASSES,
    PALIYA_CSV, PALIYA_VIZIER_ID, VIZIER_SERVER,
)

# L_Edd = 4 pi G M m_p c / sigma_T, per solar mass [erg/s]
L_EDD_PER_MSUN = (4 * np.pi * const.G * const.M_sun * const.m_p * const.c / const.sigma_T).to_value(u.erg / u.s)


# --- 4LAC-DR3

def read_fits(path):
    """FITS table -> DataFrame, text columns decoded (astropy returns them as bytes)."""
    df = Table.read(path, format="fits").to_pandas()
    for col in df.columns[df.dtypes == object]:
        df[col] = df[col].map(lambda x: x.decode("utf-8").strip() if isinstance(x, bytes) else x)
    return df


def load_4lac(data_dir=DATA_DIR):
    """Full 4LAC-DR3 (low then high latitude), all classes."""
    low = read_fits(data_dir / FITS_4LAC_LOW)
    high = read_fits(data_dir / FITS_4LAC_HIGH)
    return pd.concat([low, high], ignore_index=True)


def select_blazars(df):
    """Keeps the unflagged sources of class BLL / FSRQ / BCU; a redshift of 0 or infinity -> NaN.
    PREDICTED_CLASS: the class if it is BLL or FSRQ, NaN for the BCUs (to be predicted).

    Args:
        df (pd.DataFrame): full 4LAC-DR3 (load_4lac).

    Returns:
        pd.DataFrame: the blazars, index 0..N-1, CLASS in upper case, with the PREDICTED_CLASS column.
    """
    df = df[df["Flags"] == 0].copy()
    df["CLASS"] = df["CLASS"].str.upper()
    df = df[df["CLASS"].isin(BLAZAR_CLASSES)].reset_index(drop=True)
    df["PREDICTED_CLASS"] = df["CLASS"].where(df["CLASS"].isin(LABELLED_CLASSES))
    df["Redshift"] = df["Redshift"].replace([0, np.inf, -np.inf], np.nan)
    return df


# --- Paliya et al. (2021): central engine

def fetch_paliya2021(data_dir=DATA_DIR, server=VIZIER_SERVER, refresh=False):
    """Table of Paliya et al. (2021), downloaded once from VizieR and then read from the cache."""
    cache = data_dir / PALIYA_CSV
    if refresh or not cache.exists():
        from astroquery.vizier import Vizier
        tables = Vizier(row_limit=-1, vizier_server=server).get_catalogs(PALIYA_VIZIER_ID)
        if not tables:
            raise ConnectionError(f"VizieR ({server}) did not return {PALIYA_VIZIER_ID}; try another mirror.")
        tables[0].to_pandas().to_csv(cache, index=False)
    return pd.read_csv(cache)   # always read back from the cache: same dtypes on the first call and later ones


def central_engine(paliya):
    """Paliya's table in 4FGL format: Source_Name key, sources without a disk (logLd = 0) removed,
    L_Edd, L_disk and L_disk / L_Edd added [erg/s]."""
    df = paliya[paliya["_4FGL"].notna() & (paliya["logLd"] != 0)].copy()
    df.insert(0, "Source_Name", "4FGL " + df.pop("_4FGL").str.strip().str.upper())
    df["L_edd"] = L_EDD_PER_MSUN * 10 ** df["logMBH"]
    df["L_disk"] = 10 ** df["logLd"]
    df["Ld/L_edd"] = df["L_disk"] / df["L_edd"]
    return df


# --- the final DataFrame

def build_4lac(data_dir=DATA_DIR):
    """4LAC-DR3 blazars, completed with the central engine of Paliya et al. (2021) when it is known.

    Args:
        data_dir (pathlib.Path): folder of the data files (4LAC-DR3 FITS tables, cache of the table of
            Paliya et al., downloaded from VizieR at the first call).

    Returns:
        pd.DataFrame: one row per blazar, index 0..N-1: the 4LAC-DR3 columns (select_blazars) and those of
        central_engine (NaN for the sources missing from the table of Paliya et al.).
    """
    df = select_blazars(load_4lac(data_dir))
    engine = central_engine(fetch_paliya2021(data_dir))
    return df.merge(engine, on="Source_Name", how="left", validate="one_to_one")


# --- Kang et al. (2025): changing-look blazar candidates

def load_kang_clbs(data_dir=DATA_DIR):
    """MRT table of Kang et al. (2025): one row per 4FGL source, predictions of 4 subsets."""
    names = ["Name", "Class", "Gamma", "Alpha", "HR34", "HR45", "CD", "logL", "Lambda", "z",
             "No68", "No89", "No124", "No158"]
    widths = [18, 6, 6, 5, 6, 6, 6, 6, 6, 5, 6, 7, 7, 7]
    df = pd.read_fwf(data_dir / KANG_CLB_TXT, widths=widths, names=names, skiprows=38)
    return df[df["Name"].notna()].reset_index(drop=True)


def clb_candidates(kang):
    """4FGL names of the known CLBs that all 4 subsets of Kang et al. classify as CLB."""
    subsets = ["No68", "No89", "No124", "No158"]
    keep = (kang[subsets] == "CLBC").all(axis=1) & (kang["Class"] == "CLB")
    return kang.loc[keep, "Name"].str.strip().tolist()
