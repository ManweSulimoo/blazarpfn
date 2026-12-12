"""
embeddings.py -- The TabPFN latent space, projected to 2D.

  * TabPFN is conditioned on the training BLL + FSRQ (no weights are trained);
  * one embedding per source: the 4 estimators x 192 dimensions put end to end (768);
  * projection: PCA (70 components) then a 2D UMAP, both fitted on the test sample only, then
    applied to the whole catalogue (BLL, FSRQ and BCU);
  * frame: the orientation of a UMAP is arbitrary. The projection is brought into the frame of the
    published table (rotation or reflection, then translation, no change of scale), where the zones
    of the figures are defined;
  * BLL_Proba: the TabPFN probability of being a BL Lac, for every source.

The result, one row per source (Source_Name, embeddings_0, embeddings_1, BLL_Proba), has the format
of the table published on Zenodo with Oukacha & Becherini (2025).

Reproducibility: with an identical environment and on CPU, everything is deterministic. From one
environment to another (torch version, linear algebra of numpy and scipy), BLL_Proba varies by up to
~5e-3 and the UMAP rearranges locally; on GPU (config.DEVICE), by up to ~1e-2. The global shape of the
latent space is stable.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import umap
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA
from tabpfn import TabPFNClassifier

from .config import DATA_DIR, DEVICE, EMBEDDING_COLUMNS, N_PCA, REFERENCE_CSV, SEED, TABPFN_SEED
from .preprocessing import split, transform_features


def tabpfn(seed=TABPFN_SEED, device=DEVICE):
    """TabPFNClassifier with default settings (the paper does not tune its hyperparameters). On MPS,
    TabPFN 2.0.6 cannot estimate the available memory: its memory-saving mode is turned off."""
    extra = {"memory_saving_mode": False} if str(device) == "mps" else {}
    return TabPFNClassifier(device=device, random_state=seed, **extra)


def fit_tabpfn(X_train, y_train, seed=TABPFN_SEED, device=DEVICE):
    """TabPFN conditioned on the training sample.

    Args:
        X_train (np.ndarray): training features, shape (n, n_features).
        y_train (np.ndarray): training labels, shape (n,), 0 (BLL) or 1 (FSRQ).
        seed (int): internal seed of TabPFNClassifier.
        device (str): "cpu", "mps" or "cuda".

    Returns:
        TabPFNClassifier: the conditioned model (no weights are trained).
    """
    return tabpfn(seed, device).fit(X_train, y_train)


def latent(model, X):
    """Embeddings (N, n_estimators x 192): the TabPFN estimators put end to end.

    Args:
        model (TabPFNClassifier): TabPFN conditioned on the training sample (fit_tabpfn).
        X (np.ndarray): features of the sources, shape (N, n_features).

    Returns:
        np.ndarray: the embeddings, shape (N, n_estimators x 192).
    """
    emb = model.get_embeddings(X, data_source="test")        # (n_estimators, N, 192)
    return emb.transpose(1, 0, 2).reshape(emb.shape[1], -1)


@dataclass
class Projection:
    """PCA then 2D UMAP, fitted once, then xy -> xy R + t to fix the frame.

    Attributes:
        pca (PCA): fitted PCA.
        umap (umap.UMAP): fitted 2D UMAP.
        rotation (np.ndarray): R, rotation (or reflection) of the frame, shape (2, 2).
        offset (np.ndarray): t, translation of the frame, shape (2,).
    """
    pca: PCA
    umap: umap.UMAP
    rotation: np.ndarray = field(default_factory=lambda: np.eye(2))
    offset: np.ndarray = field(default_factory=lambda: np.zeros(2))

    @classmethod
    def fit(cls, emb, n_pca=N_PCA, seed=SEED):
        """Fits the PCA, then the UMAP on the PCA components; the frame is left as is (R = identity, t = 0).

        Args:
            emb (np.ndarray): embeddings of the fitting sources (the test sample), shape (N, 768).
            n_pca (int): number of PCA components kept before the UMAP.
            seed (int): seed of the PCA and of the UMAP (the UMAP then runs on a single thread).

        Returns:
            Projection: the fitted projection.
        """
        pca = PCA(n_components=n_pca, random_state=seed)
        reducer = umap.UMAP(n_components=2, random_state=seed, n_jobs=1)   # a seed implies a single thread
        reducer.fit(pca.fit_transform(emb))
        return cls(pca, reducer)

    def __call__(self, emb):
        """Projects embeddings into the frame: PCA, UMAP, then xy R + t.

        Args:
            emb (np.ndarray): embeddings, shape (N, 768).

        Returns:
            np.ndarray: coordinates, shape (N, 2).
        """
        return self.umap.transform(self.pca.transform(emb)) @ self.rotation + self.offset

    def fitted(self):
        """Coordinates of the fitting points themselves (output of fit_transform), in the frame."""
        return self.umap.embedding_ @ self.rotation + self.offset

    def align(self, xy, reference):
        """Frame fixed by Procrustes: the rotation (or reflection) and translation that bring the
        points xy (already projected by self) as close as possible to reference, with no change of scale.
        rotation and offset are updated in place.

        Args:
            xy (np.ndarray): points already projected by self, shape (n, 2).
            reference (np.ndarray): the same points in the target frame, shape (n, 2).
        """
        mu, mu_ref = xy.mean(0), reference.mean(0)
        r, _ = orthogonal_procrustes(xy - mu, reference - mu_ref)
        self.rotation = self.rotation @ r
        self.offset = self.offset @ r + mu_ref - mu @ r


def load_reference(data_dir=DATA_DIR):
    """Published table (Source_Name, embeddings_0, embeddings_1, BLL_Proba), or None if missing."""
    path = data_dir / REFERENCE_CSV
    return pd.read_csv(path) if path.exists() else None


def blazar_embeddings(df, reference=None):
    """Table (Source_Name, embeddings_0, embeddings_1, BLL_Proba) aligned with df, and the intermediate
    steps for the figures. If reference is given (see load_reference), the projection is brought into
    its frame, using the sources in common.

    Args:
        df (pd.DataFrame): catalogue of blazars (dataframe.build_4lac).
        reference (pd.DataFrame or None): published table whose frame is used; None: raw UMAP frame.

    Returns:
        tuple: (table, steps):
            table (pd.DataFrame): Source_Name, embeddings_0, embeddings_1 and BLL_Proba, one row per source of df;
            steps (dict): "model" (fitted TabPFNClassifier), "projection" (Projection), "X", "X_train",
                "y_train", "X_test", "y_test", and "xy_test" (coordinates of the test sample).
    """
    X = transform_features(df)
    X_train, X_test, y_train, y_test = split(df, X)
    model = fit_tabpfn(X_train, y_train)
    projection = Projection.fit(latent(model, X_test))
    emb = latent(model, X)
    xy = projection(emb)
    if reference is not None:
        ref = df[["Source_Name"]].merge(reference, on="Source_Name", how="left")[EMBEDDING_COLUMNS].to_numpy()
        common = ~np.isnan(ref).any(axis=1)
        projection.align(xy[common], ref[common])
        xy = projection(emb)
    table = pd.DataFrame({
        "Source_Name": df["Source_Name"],
        EMBEDDING_COLUMNS[0]: xy[:, 0],
        EMBEDDING_COLUMNS[1]: xy[:, 1],
        "BLL_Proba": model.predict_proba(X)[:, 0],
    })
    steps = dict(model=model, projection=projection, X=X, X_train=X_train, y_train=y_train,
                 X_test=X_test, y_test=y_test, xy_test=projection.fitted())
    return table, steps


def with_embeddings(df, table):
    """The catalogue completed with the table (embeddings_0, embeddings_1, BLL_Proba), same index.

    Args:
        df (pd.DataFrame): catalogue of blazars (dataframe.build_4lac).
        table (pd.DataFrame): embeddings table (blazar_embeddings or load_reference).

    Returns:
        pd.DataFrame: df with the columns embeddings_0, embeddings_1 and BLL_Proba.

    Raises:
        ValueError: if a source of df has no embedding in table.
    """
    cols = ["Source_Name", *EMBEDDING_COLUMNS, "BLL_Proba"]
    out = df.merge(table[cols], on="Source_Name", how="left", validate="one_to_one")
    if out[EMBEDDING_COLUMNS].isna().any().any():
        raise ValueError("Some sources of the catalogue have no embedding in the table.")
    return out
