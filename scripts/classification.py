"""
classification.py -- TabPFN against XGBoost, feature importance and uncertainty of the BCUs' P_BLL.

    python scripts/classification.py                       # everything, on CPU (~32 min on 18 cores)
    BLAZAR_DEVICE=mps python scripts/classification.py     # on Apple GPU (~6x faster for TabPFN)
    python scripts/classification.py --skip importances bootstrap
    python scripts/classification.py --no-nested           # XGBoost without nested cross-validation

Writes to results/:
  * xgb_params.json: XGBoost hyperparameters chosen by Optuna on all the BLL + FSRQ (reused if it already
    exists), for the importances and for --no-nested;
  * cv_metrics.csv: metrics of each fold, for each model (stratified cross-validation, same folds for both).
    XGBoost: nested cross-validation, its hyperparameters searched by Optuna in each fold, on the training
    part only. With --no-nested: the hyperparameters of xgb_params.json, chosen on the same sources as the
    cross-validation (optimistic);
  * xgb_params_nested.json: the hyperparameters chosen in each fold of the nested cross-validation;
  * paired_differences.csv: TabPFN - XGBoost fold by fold, mean ± standard deviation over the folds;
  * importances_tabpfn.csv, importances_xgboost.csv: permutation importance (3 metrics),
    the longest step (~18 min on CPU);
  * bcu_bootstrap.csv: mean P_BLL and standard deviation of the BCUs over N_BOOTSTRAP TabPFN models;
  * classification.log: the log of the run, also shown on the console.
"""
import argparse
import json
import logging
import os
from pathlib import Path

import pandas as pd

from blazarpfn import classification as clf
from blazarpfn.config import (
    CV_FOLDS, DEVICE, FEATURES, FEATURES_XGB, N_BOOTSTRAP, N_PERMUTATIONS_TABPFN, ROOT,
)
from blazarpfn.dataframe import build_4lac
from blazarpfn.logging_utils import setup_logging
from blazarpfn.preprocessing import labelled_mask, labels, split, transform_features

log = logging.getLogger("classification")
STEPS = ["cv", "importances", "bootstrap"]


def main():
    """Command line: runs the steps not skipped (cv, importances, bootstrap) and writes their tables to --out."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--skip", nargs="*", default=[], choices=STEPS)
    ap.add_argument("--jobs", type=int, default=None, help="parallel processes (default: 1 on GPU, all cores on CPU)")
    ap.add_argument("--no-nested", action="store_true",
                    help="XGBoost cross-validated with the hyperparameters of xgb_params.json, chosen on the same "
                         "sources (no nested cross-validation: optimistic)")
    a = ap.parse_args()
    jobs = a.jobs or (os.cpu_count() if DEVICE == "cpu" else 1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(log.name, out / "classification.log")
    log.info("TabPFN on %s (%d processes)", DEVICE, jobs)

    df = build_4lac()
    mask, y = labelled_mask(df), labels(df)
    X = transform_features(df)                                    # TabPFN: log10 + standardisation
    X_xgb = transform_features(df, FEATURES_XGB, standardize=False)
    X_train, X_test, y_train, y_test = split(df, X)

    params_path = out / "xgb_params.json"
    if params_path.exists():
        params = json.loads(params_path.read_text())
    else:
        log.info("Optuna: XGBoost hyperparameters...")
        params = clf.tune_xgboost(X_xgb[mask], y)
        params_path.write_text(json.dumps(params, indent=2))

    if "cv" not in a.skip:
        log.info("Cross-validation (%d folds)...", CV_FOLDS)
        tabpfn_folds = clf.cross_validate(clf.tabpfn(), X[mask], y, n_jobs=jobs)
        if a.no_nested:
            xgb_folds = clf.cross_validate(clf.xgboost(params), X_xgb[mask], y, n_jobs=jobs)
        else:
            log.info("XGBoost: nested cross-validation (Optuna in each fold)...")
            xgb_folds, fold_params = clf.nested_cross_validate(X_xgb[mask], y, n_jobs=jobs)
            (out / "xgb_params_nested.json").write_text(json.dumps(fold_params, indent=2))
        folds = pd.concat([tabpfn_folds.assign(model="TabPFN"), xgb_folds.assign(model="XGBoost")])
        folds.to_csv(out / "cv_metrics.csv", index_label="fold")
        log.info("Metrics, mean ± standard deviation over the folds:\n%s", clf.summarize(folds))
        diff = clf.paired_differences(folds)
        diff.to_csv(out / "paired_differences.csv", index_label="metric")
        log.info("Paired differences, fold by fold:\n%s", diff)

    if "importances" not in a.skip:
        log.info("Permutation importance...")
        model = clf.tabpfn().fit(X_train, y_train)
        clf.importances(model, X_test, y_test, FEATURES, n_repeats=N_PERMUTATIONS_TABPFN) \
            .to_csv(out / "importances_tabpfn.csv")
        clf.importances_cv(clf.xgboost(params), X_xgb[mask], y, FEATURES_XGB) \
            .to_csv(out / "importances_xgboost.csv")

    if "bootstrap" not in a.skip:
        log.info("Bootstrap (%d TabPFN models) on the BCUs...", N_BOOTSTRAP)
        bcu = (df["CLASS"] == "BCU").to_numpy()
        mean, std = clf.bootstrap_pbll(X_train, y_train, X[bcu], n_jobs=jobs)
        pd.DataFrame({"Source_Name": df.loc[bcu, "Source_Name"], "BLL_Proba": mean, "Uncertainty": std}) \
            .to_csv(out / "bcu_bootstrap.csv", index=False)


if __name__ == "__main__":
    main()
