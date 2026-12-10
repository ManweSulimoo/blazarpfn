"""
blazarpfn -- Towards a unified scheme of blazar evolution: the TabPFN latent space of 4LAC-DR3
(Oukacha & Becherini 2025, A&A 700, A260, doi:10.1051/0004-6361/202555303).

Full pipeline:
    dataframe (4LAC-DR3 + central engine from Paliya et al. 2021) -> preprocessing (log10, standardisation,
    samples) -> embeddings (TabPFN, PCA, 2D UMAP, P_BLL) -> analysis (P_BLL populations and their
    properties) -> plots (the paper's figures)
The comparison with XGBoost and the thresholds and uncertainties of P_BLL are in classification.
"""
__version__ = "1.0"
