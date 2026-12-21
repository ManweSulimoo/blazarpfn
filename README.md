# blazarpfn: a unified scheme of blazar evolution, seen by TabPFN

This repository reproduces the results of:

> E. Oukacha & Y. Becherini, *Towards a unified scheme of blazar evolution*, Astronomy & Astrophysics 700, A260 (2025), [doi:10.1051/0004-6361/202555303](https://doi.org/10.1051/0004-6361/202555303)

Fermi-LAT blazars fall into two classes, FSRQs and BL Lacs. Yet about 40 % of those in 4LAC-DR3 are unclassified (the BCUs). The code does three things:

- it separates FSRQs from BL Lacs using 9 gamma-ray and synchrotron properties with TabPFN, a model pre-trained on millions of synthetic tables, without retraining its weights;
- it projects the TabPFN latent space to 2D: there, blazars form a continuum from FSRQs to BL Lacs;
- it reads this continuum with a single probability, P_BLL, which defines three populations:
  - **FSRQ-like**: P_BLL < 0.2;
  - **transition**: 0.2 ≤ P_BLL ≤ 0.9, the region of changing-look blazars (CLBs);
  - **BL Lac-like**: P_BLL > 0.9.

From the FSRQ side to the BL Lac side, the redshift, the spectral index, the accretion-disk luminosity and the Compton dominance all decrease.

The table of embeddings and P_BLL is published on Zenodo: [10.5281/zenodo.15577932](https://doi.org/10.5281/zenodo.15577932).

## Layout

```
blazarpfn/               the library
  config.py              all constants (files, features, seeds, thresholds, zones of the figures)
  dataframe.py           4LAC-DR3 + central engine from Paliya et al. (2021), CLB candidates from Kang et al. (2025)
  preprocessing.py       log10, standardisation, training and test samples
  embeddings.py          TabPFN, PCA + 2D UMAP, P_BLL; frame of the published table
  analysis.py            P_BLL populations and statistics of their properties
  classification.py      TabPFN against XGBoost, P_BLL thresholds and uncertainties, feature importance
  plots.py               the paper's figures, one panel per function
  logging_utils.py       the log of the scripts: console and results/<script>.log
scripts/
  embeddings.py          latent space and P_BLL -> results/blazar_unification.csv
  classification.py      cross-validation, importances, bootstrap -> results/
notebooks/
  01_paper_figures.ipynb the figures and numbers of the paper (except those listed in "Not reproduced")
tests/
  test_pipeline.py       consistency tests (pytest, ~13 s, without TabPFN)
data/                    the input data (not versioned, see below)
results/                 the outputs of the scripts and the figures (not versioned)
```

## Data

All files are public. Put them in `data/`, or point to their folder with the `BLAZAR_DATA_DIR` environment variable.

| File | Content | Source |
|---|---|---|
| `table-4LAC-DR3-h.fits`, `table-4LAC-DR3-l.fits` | 4LAC-DR3, high and low latitude | Ajello et al. 2022, ApJS 263, 24 (Fermi Science Support Center) |
| `khang_clbs.txt` | changing-look blazar candidates (MRT table) | Kang et al. 2025, ApJ |
| `df_blazar_unification.csv` | the published table (frame of the figures) | [Zenodo 10.5281/zenodo.15577932](https://doi.org/10.5281/zenodo.15577932) |
| `paliya2021_blazars.csv` | black-hole masses, disk luminosities | downloaded automatically from VizieR (`J/ApJS/253/46`) on first use |

The VizieR server used is the Harvard mirror (`config.VIZIER_SERVER`). Once downloaded, the table is read from the cache.

## Installation

```bash
conda env create -f environment.yml
conda activate blazarpfn
pip install --force-reinstall --no-deps numpy==1.23.5 scipy==1.15.2
pip install -e .
pytest tests/
```

The third line replaces the numpy and scipy installed by conda-forge with the PyPI wheels of the same versions. Their linear algebra is then the one of the environment that produced the results (on macOS arm64: OpenBLAS 0.3.20 for numpy, Accelerate for scipy). Without it, everything works, but P_BLL differs by ~5e-3 and the UMAP rearranges locally.

On first use, TabPFN downloads its weights (`Prior-Labs/TabPFN-v2-clf` on HuggingFace, ~30 MB).

## Usage

```bash
python scripts/embeddings.py        # ~2 min on CPU
python scripts/classification.py    # ~32 min on CPU (18 cores): Optuna, cross-validation, importances, bootstrap
```

Each script logs its progress (date, level and source of each message) to the console and to
`results/<script>.log`.

In `classification.py`, Optuna and the cross-validation take ~7 min, ~4.5 of them for the nested cross-validation of XGBoost. Most of the time goes to the TabPFN permutation importance (~18 min) and to the bootstrap (~6 min); `--skip importances bootstrap` skips them. On GPU, TabPFN is ~6 times faster (see Reproducibility).

Then open `notebooks/01_paper_figures.ipynb`: it reads the outputs of the scripts and runs in ~15 s.

For a single step:

```python
from blazarpfn.dataframe import build_4lac
from blazarpfn.embeddings import blazar_embeddings, load_reference

df = build_4lac()                                              # 3120 blazars
table, steps = blazar_embeddings(df, reference=load_reference())
# table: Source_Name, embeddings_0, embeddings_1, BLL_Proba
```

## The pipeline, and the choices that matter

**1. Data (`dataframe.py`).** We start from 4LAC-DR3, high- and low-latitude tables.

- Only unflagged BLLs, FSRQs and BCUs are kept: 3120 sources (1335 BLL, 670 FSRQ, 1115 BCU).
- The 860 sources of Paliya et al. (2021) get their black-hole mass, disk luminosity, Eddington ratio and Compton dominance.

**2. Preprocessing (`preprocessing.py`).** The 9 features go through log10, then are standardised.

- Missing values stay NaN: TabPFN handles them.
- The training sample holds 80 % of the BLL + FSRQ, stratified; the test sample holds 20 %.
- The standardisation is fitted on the whole catalogue, as in the paper.

**3. Latent space (`embeddings.py`).** TabPFN is conditioned on the training sample, with no weights trained. Each source gets an embedding: 4 estimators × 192 dimensions.

- A 70-component PCA, then a 2D UMAP, are fitted on the test sample only. They are then applied to the whole catalogue.
- The orientation of a UMAP is arbitrary. The projection is therefore brought by Procrustes (rotation or reflection, then translation, no change of scale) into the frame of the published table, where the zones of the figures are defined.

**4. Populations (`analysis.py`).** The thresholds 0.2 and 0.9 come from the KDEs of P_BLL of the true FSRQs and BL Lacs of the test sample (peak ± 0.5σ).

- Each property is summarised per population in physical units: mean and ±1σ interval.

**5. Classification (`classification.py`).** XGBoost is the baseline model.

- It uses 6 features in log10. Its hyperparameters are searched with Optuna (seeded), maximising the accuracy of a 5-fold cross-validation.
- Performance is measured by 10-fold stratified cross-validation on all the BLL + FSRQ, with the same folds for both models. For XGBoost, the cross-validation is nested: in each fold, Optuna searches the hyperparameters on the training part only. With `--no-nested`, they are searched once on all the BLL + FSRQ, which favours XGBoost.
- The uncertainty of P_BLL comes from 50 TabPFN models conditioned on bootstrap resamples.

## Results

The notebook computes the population counts, Figure 9 and the values quoted in Sects. 4.3 and 4.4 from the published (Zenodo) table, its default (for the recomputed table, see Reproducibility); the P_BLL thresholds come from the test sample of `scripts/embeddings.py`, and the cross-validation scores, the feature importances and the BCU counts (bootstrap) from `scripts/classification.py`, through their outputs in `results/`. Where the paper quotes the same number, the two agree at its precision, except for 6 of the 27 values of Fig. 9 and Sect. 4.3 (one typo, five differences of 0.007 to 0.015) and for the cross-validation scores, measured here with another protocol. Each difference is described in [Notes on the published version](#notes-on-the-published-version).

**Populations.** The thresholds derived from the KDEs are 0.19 and 0.91, as in the paper.

| Population | BCU | BLL | FSRQ |
|---|---|---|---|
| FSRQ-like (P_BLL < 0.2) | 218 | 17 | 491 |
| Transition (0.2 ≤ P_BLL ≤ 0.9) | 361 | 216 | 160 |
| BL Lac-like (P_BLL > 0.9) | 536 | 1102 | 19 |

**Unified scheme (figure 9).** The mean ± 1σ interval of each property, on the sources where it is known:

| Population | Γ | z | log L_disk | CD |
|---|---|---|---|---|
| FSRQ-like | [2.37, 2.69] | [0.59, 1.90] | [45.10, 46.45] | [-2.74, 15.95] |
| Transition (CLB) | [2.18, 2.48] | [0.20, 1.40] | [44.06, 45.97] | [-1.33, 6.89] |
| BL Lac-like | [1.81, 2.15] | [0.03, 0.77] | [43.25, 44.39] | [-0.67, 1.80] |

**Classification.** 10-fold stratified cross-validation, on the 2005 BLL + FSRQ, with the same folds for both models; XGBoost by nested cross-validation (its hyperparameters searched in each fold, on the training part only). Mean ± standard deviation over the folds:

| | Accuracy | AUC |
|---|---|---|
| TabPFN | 0.917 ± 0.012 | 0.968 ± 0.011 |
| TabPFN, paper | 0.916 ± 0.019 | 0.969 ± 0.009 |
| XGBoost, nested | 0.911 ± 0.013 | 0.961 ± 0.014 |
| XGBoost, not nested (`--no-nested`) | 0.916 ± 0.013 | 0.961 ± 0.015 |
| XGBoost, paper | 0.908 ± 0.017 | 0.963 ± 0.011 |

TabPFN is recovered. The paper's XGBoost cannot be, as its hyperparameters were not archived. Searching them once on the same sources as the cross-validation (not nested) biases the XGBoost score upwards; nested, the two models are equivalent in accuracy: fold by fold, TabPFN − XGBoost = +0.006 ± 0.012 (TabPFN ahead in 5 folds, tied in 3, behind in 2). TabPFN keeps a small but systematic edge in AUC: +0.007 ± 0.005, ahead in all 10 folds.

**Feature importance.** TabPFN relies mostly on Pivot_Energy, nu_syn, PL_Index and LP_Index. XGBoost relies on PL_Index, far ahead of nu_syn.

**BCUs.** Of the 1115 BCUs, 207 have P_BLL < 0.2 and 571 have P_BLL > 0.8, with a bootstrap uncertainty σ < 0.1: these are the boxes of the paper's Fig. C.4. On the BL Lac side, this cut (`config.BCU_BLL_THRESHOLD`) is looser than the 0.9 that defines the BL Lac-like population, as in the paper.

## Reproducibility

- **Same environment, on CPU.** Everything is deterministic. The code reproduces the original implementation bit for bit: identical UMAP coordinates and P_BLL.
- **Fresh environment.** An environment created from scratch following the installation above gives the same table, bit for bit (checked on macOS arm64). Elsewhere (Linux, x86-64), the linear algebra is not the same: P_BLL can differ by a few 1e-3, and the UMAP can rearrange locally.
- **Compared with the published table.** The paper's exact environment (torch version, linear algebra) was not archived.
  - P_BLL differs by about 1e-4 in median, and by 5e-3 at most.
  - The sizes of the three populations are identical to within one source.
  - The UMAP rearranges locally, but its global shape is the same (Procrustes disparity: 0.01).
  - The notebook therefore uses the Zenodo table by default, so that the latent-space figures have the published layout. To use the recomputed table, set `USE_RECOMPUTED_TABLE = True` (section "The latent space").
- **Versions.** `environment.yml` pins the validated versions: tabpfn 2.0.6, torch 2.6.0, umap-learn 0.5.4, scikit-learn 1.2.2, numpy 1.23.5 and scipy 1.15.2 (PyPI wheels). The TabPFN weights are the file `tabpfn-v2-classifier.ckpt` of `Prior-Labs/TabPFN-v2-clf`, with sha256 `f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f`.
- **GPU.** `BLAZAR_DEVICE=mps` (Apple GPU) or `cuda` speeds TabPFN up by a factor of ~6. P_BLL then changes by about 1e-2: only the CPU reproduces the paper. The GPU is useful for the statistical steps (bootstrap, cross-validation).

## Notes on the published version

- **PCA.** The text states 50 components before the UMAP; the published table was produced with 70. With 70, the shape obtained is twice as close to the published table as with 50.
- **Figure 9.** The paper's intervals were typed in by hand; here they are computed from the data. From the Zenodo table, 21 of the paper's 27 values (the 24 bounds of Fig. 9 and the 3 mean redshifts of Sect. 4.3) are recovered at its precision. The notebook lists the other 6 ("Figure 9 against the paper"):

  | Population | Value | Paper | This code | Code − paper |
  |---|---|---|---|---|
  | FSRQ-like | Γ, mean − 1σ | 2.36 | 2.3674 | 0.0074 |
  | FSRQ-like | log L_disk, mean + 1σ | 45.45 | 46.4536 | 1.0036 |
  | Transition | CD, mean − 1σ | -1.32 | -1.3286 | -0.0086 |
  | BL Lac-like | CD, mean − 1σ | -0.66 | -0.6668 | -0.0068 |
  | BL Lac-like | CD, mean + 1σ | 1.78 | 1.7950 | 0.0150 |
  | Transition | mean z (Sect. 4.3) | 0.79 | 0.7976 | 0.0076 |

  45.45 is likely a typo for 46.45; the five other values differ by 0.007 to 0.015. The panels also label two rows log10(logLd) and log10(CD), but the values are the mean ± 1σ of logLd and CD in linear units (logLd itself being log10 L_disk), not of their log10.
- **Sect. 4.3.** The redshift interval of the FSRQs, [0.59, 1.90], is called a "high-density interval", but its values are mean ± 1σ, like those given for the CLBs and BL Lacs (notebook, table of Figure 5).
- **Sect. 4.4.** The values quoted for the CLBs, ⟨log10(logLd)⟩ = 1.65 and ⟨log10(CD)⟩ = 0.44, are the log10 of the mean, not the mean of the log10. The two agree for logLd, not for CD: the mean of log10(CD) for the CLBs is 0.20 (notebook, "Sect. 4.4").
- **Cross-validation.** The text states 10 folds; the original code used 5, on the training sample only. The code follows the text: 10 folds, on all BLL + FSRQ. Both protocols give the same TabPFN accuracy to within 0.005.
- **Permutation importance.** The AUC is computed on the probabilities. The original code computed it on the predicted classes.
- **XGBoost.** Its Optuna hyperparameters were not archived, and they were chosen on the same sources as the cross-validation, which favours XGBoost. Here they are chosen by nested cross-validation: in each fold, a seeded Optuna search on the training part only (`results/xgb_params_nested.json`). With `--no-nested`, as in the paper, they are searched once, on the same sources as the cross-validation (`results/xgb_params.json`, also used for the permutation importance).

## Not reproduced by this repository

- Fig. A.1: the feature space of the key 4LAC-DR3 parameters.
- Fig. C.1: the ROC curve of TabPFN.
- Fig. C.3: the distribution of the bootstrap P_BLL of the BCUs.
- Fig. C.4: the parabolic fit (the notebook draws the points and the two boxes).

## Citation

If you use this code or the embeddings table, please cite the publication:

```bibtex
@article{Oukacha2025,
  author  = {{Oukacha}, E. and {Becherini}, Y.},
  title   = {Towards a unified scheme of blazar evolution},
  journal = {Astronomy \& Astrophysics},
  volume  = {700},
  pages   = {A260},
  year    = {2025},
  doi     = {10.1051/0004-6361/202555303}
}
```

## References

- Publication: Oukacha & Becherini 2025, A&A 700, A260
- TabPFN: Hollmann et al. 2025, Nature 637, 319
- 4LAC-DR3: Ajello et al. 2022, ApJS 263, 24
- Central engine of Fermi blazars: Paliya et al. 2021, ApJS 253, 46
- Changing-look blazar candidates: Kang et al. 2025, ApJ
- UMAP: McInnes, Healy & Melville 2018, arXiv:1802.03426
- XGBoost: Chen & Guestrin 2016, KDD
- Optuna: Akiba et al. 2019, KDD

## Licence

[![DOI](https://img.shields.io/badge/A%26A-10.1051%2F0004--6361%2F202555303-blue)](https://doi.org/10.1051/0004-6361/202555303)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
