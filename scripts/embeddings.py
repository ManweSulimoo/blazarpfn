"""
embeddings.py -- Computes the TabPFN latent space and P_BLL for the 4LAC-DR3 blazars (~2 min on CPU).

    python scripts/embeddings.py

Writes to results/:
  * blazar_unification.csv: Source_Name, embeddings_0, embeddings_1, BLL_Proba (format of the Zenodo table);
  * test_sample.npz: coordinates, true classes and P_BLL of the test sample (figure 1, thresholds).
If data/df_blazar_unification.csv (the published table) is present, the projection is brought into its frame.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from blazarpfn.config import ROOT                                       # noqa: E402
from blazarpfn.dataframe import build_4lac                              # noqa: E402
from blazarpfn.embeddings import blazar_embeddings, load_reference      # noqa: E402


def main():
    """Command line: computes the embeddings table and the test sample, and writes them to --out."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--no-align", action="store_true", help="keep the raw UMAP frame")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = build_4lac()
    reference = None if a.no_align else load_reference()
    table, steps = blazar_embeddings(df, reference=reference)
    table.to_csv(out / "blazar_unification.csv", index=False)
    np.savez(out / "test_sample.npz", xy=steps["xy_test"], y=steps["y_test"],
             p_bll=steps["model"].predict_proba(steps["X_test"])[:, 0])
    print(f"{len(table)} sources -> {out / 'blazar_unification.csv'}"
          + ("" if reference is not None else " (raw frame: no reference table)"))


if __name__ == "__main__":
    main()
