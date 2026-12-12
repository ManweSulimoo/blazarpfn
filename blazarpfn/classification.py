"""
classification.py -- FSRQ versus BL Lac: TabPFN against XGBoost, thresholds and uncertainties of P_BLL.

  * models: TabPFN (no hyperparameter tuned) and XGBoost, the baseline model, whose hyperparameters
    are searched with Optuna;
  * performance: stratified cross-validation, mean and standard deviation over the folds. XGBoost is
    scored by nested cross-validation (its hyperparameters searched in each fold, on the training part
    only), on the same folds as TabPFN, and the two models are compared fold by fold;
  * P_BLL thresholds: from the KDEs of P_BLL of the true BLLs and FSRQs of the test sample,
    peak -/+ 0.5 sigma (hence 0.9 and 0.2);
  * uncertainty of P_BLL: standard deviation over TabPFN models conditioned on bootstrap
    resamples of the training sample;
  * feature importance: by permutation, for three metrics.
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
from scipy.stats import gaussian_kde
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.utils import resample

from .config import CV_FOLDS, DEVICE, N_BOOTSTRAP, N_OPTUNA_TRIALS, N_PERMUTATIONS, SEED
from .embeddings import tabpfn

IMPORTANCE_METRICS = ["balanced_accuracy", "roc_auc", "f1"]


# --- models (tabpfn comes from embeddings)

def xgboost(params=None, seed=SEED):
    """Binary XGBoost; params: hyperparameters (e.g. from tune_xgboost)."""
    return xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss", random_state=seed,
                             **(params or {}))


def tune_xgboost(X, y, n_trials=N_OPTUNA_TRIALS, seed=SEED, scoring="accuracy", cv=5):
    """XGBoost hyperparameters maximising scoring in cross-validation (Optuna, TPE).

    Args:
        X (np.ndarray): features, shape (n, n_features).
        y (np.ndarray): labels, shape (n,), 0 (BLL) or 1 (FSRQ).
        n_trials (int): number of Optuna trials.
        seed (int): seed of the TPE sampler and of XGBoost.
        scoring (str): scikit-learn metric to maximise.
        cv (int): number of folds of the cross-validation of each trial.

    Returns:
        dict: the best hyperparameters, to give to xgboost().
    """
    import optuna

    def objective(trial):
        """Mean cross-validated score of the hyperparameters proposed by the trial."""
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 50, 300, step=50),
            max_depth=trial.suggest_int("max_depth", 3, 10),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2),
            min_child_weight=trial.suggest_int("min_child_weight", 1, 5),
            gamma=trial.suggest_float("gamma", 0, 0.5),
            subsample=trial.suggest_float("subsample", 0.7, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.7, 1.0),
            scale_pos_weight=trial.suggest_float("scale_pos_weight", 1, 5),
            booster=trial.suggest_categorical("booster", ["gbtree", "dart"]),
            tree_method=trial.suggest_categorical("tree_method", ["auto", "hist"]),
        )
        return cross_val_score(xgboost(params, seed), X, y, cv=cv, scoring=scoring, n_jobs=-1).mean()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study.best_params


# --- performance

def fold_metrics(y_true, y_pred, p_fsrq):
    """Accuracy, AUC, and precision / recall / F1 of each class (0 = BLL, 1 = FSRQ).

    Args:
        y_true (np.ndarray): true labels, shape (n,).
        y_pred (np.ndarray): predicted labels, shape (n,).
        p_fsrq (np.ndarray): predicted probability of being an FSRQ, shape (n,), for the AUC.

    Returns:
        dict: "accuracy", "auc", "precision_bll", "recall_bll", "f1_bll", "precision_fsrq", "recall_fsrq"
        and "f1_fsrq".
    """
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    out = {"accuracy": accuracy_score(y_true, y_pred), "auc": roc_auc_score(y_true, p_fsrq)}
    for k, name in enumerate(["bll", "fsrq"]):
        out |= {f"precision_{name}": prec[k], f"recall_{name}": rec[k], f"f1_{name}": f1[k]}
    return out


def cross_validate(model, X, y, n_splits=CV_FOLDS, n_jobs=1):
    """Metrics of each fold of a stratified cross-validation (one row per fold).

    Args:
        model (classifier): scikit-learn-compatible model (tabpfn() or xgboost()), cloned and fitted in each fold.
        X (np.ndarray): features, shape (n, n_features).
        y (np.ndarray): labels, shape (n,), 0 (BLL) or 1 (FSRQ).
        n_splits (int): number of folds (StratifiedKFold, no shuffle).
        n_jobs (int): number of parallel processes.

    Returns:
        pd.DataFrame: one row per fold, the columns of fold_metrics.
    """
    def one(train, test):
        """Metrics of the model fitted on the rows train and scored on the rows test."""
        m = clone(model).fit(X[train], y[train])
        return fold_metrics(y[test], m.predict(X[test]), m.predict_proba(X[test])[:, 1])
    folds = StratifiedKFold(n_splits=n_splits).split(X, y)
    return pd.DataFrame(Parallel(n_jobs=n_jobs)(delayed(one)(tr, te) for tr, te in folds))


def nested_cross_validate(X, y, n_splits=CV_FOLDS, n_trials=N_OPTUNA_TRIALS, seed=SEED, n_jobs=1):
    """XGBoost scored by nested cross-validation. The outer folds are those of cross_validate
    (StratifiedKFold(n_splits), no shuffle): TabPFN and XGBoost are scored on the same sources. In each
    outer fold, tune_xgboost searches the hyperparameters on the training part only; XGBoost is fitted
    on it with them and scored on the test part, which the search never saw.

    Args:
        X (np.ndarray): features, shape (n, n_features).
        y (np.ndarray): labels, shape (n,), 0 (BLL) or 1 (FSRQ).
        n_splits (int): number of outer folds.
        n_trials (int): number of Optuna trials in each outer fold.
        seed (int): seed of the search and of XGBoost.
        n_jobs (int): number of parallel processes (one outer fold each).

    Returns:
        tuple: (metrics, params):
            metrics (pd.DataFrame): one row per fold, the columns of cross_validate;
            params (list): the hyperparameters (dict) chosen in each fold.
    """
    def one(train, test):
        """Hyperparameter search on the rows train, then XGBoost fitted on them and scored on the rows test."""
        params = tune_xgboost(X[train], y[train], n_trials=n_trials, seed=seed)
        m = xgboost(params, seed).fit(X[train], y[train])
        return fold_metrics(y[test], m.predict(X[test]), m.predict_proba(X[test])[:, 1]), params
    folds = StratifiedKFold(n_splits=n_splits).split(X, y)          # the folds of cross_validate
    out = Parallel(n_jobs=n_jobs)(delayed(one)(tr, te) for tr, te in folds)
    return pd.DataFrame([metrics for metrics, _ in out]), [params for _, params in out]


def summarize(folds):
    """The paper's table: 'mean ± standard deviation' (over the folds, ddof = 0) of each metric (one
    row), for each model (one column).

    Args:
        folds (pd.DataFrame): the output of cross_validate, with a model column (models concatenated).

    Returns:
        pd.DataFrame: the strings 'mean ± standard deviation', one row per metric, one column per model.
    """
    return pd.DataFrame({
        model: {m: f"{g[m].mean():.3f} ± {g[m].std(ddof=0):.3f}" for m in g.select_dtypes("number")}
        for model, g in folds.groupby("model")
    })


def paired_differences(folds, a="TabPFN", b="XGBoost", metrics=("accuracy", "auc")):
    """Paired comparison of two models scored on the same folds: difference a - b of each metric, fold
    by fold, as 'mean ± standard deviation' over the folds (ddof = 0, as in summarize).

    Args:
        folds (pd.DataFrame): as in summarize, with the fold number as index (cv_metrics.csv read with
            index_col="fold").
        a (str): name of the first model, in the model column.
        b (str): name of the second model.
        metrics (tuple): the metrics compared.

    Returns:
        pd.DataFrame: one column "a - b", one row per metric, the strings '+mean ± standard deviation'.

    Raises:
        ValueError: if a and b are not scored on the same folds, one row per fold.
    """
    metrics = list(metrics)
    fa, fb = (folds.loc[folds["model"] == model, metrics] for model in (a, b))
    if fa.empty or not (fa.index.is_unique and fa.index.sort_values().equals(fb.index.sort_values())):
        raise ValueError(f"{a} and {b} must be scored on the same folds, one row per fold")
    d = fa - fb                                                      # aligned on the fold number
    return pd.DataFrame({f"{a} - {b}": {m: f"{d[m].mean():+.3f} ± {d[m].std(ddof=0):.3f}" for m in metrics}})


# --- P_BLL: thresholds and uncertainties

def pbll_thresholds(p_bll, y, width=0.5):
    """(FSRQ threshold, BL Lac threshold): peak of the KDE of P_BLL of the true FSRQs + width sigma, and
    of the true BLLs - width sigma, on the test sample.

    Args:
        p_bll (array-like): P_BLL of the test sources, shape (n,).
        y (array-like): their true labels, shape (n,), 0 (BLL) or 1 (FSRQ).
        width (float): distance from the peak, in standard deviations of P_BLL of the class.

    Returns:
        tuple: (FSRQ threshold, BL Lac threshold), two floats.
    """
    grid = np.linspace(0, 1, 1000)
    p_bll, y = np.asarray(p_bll), np.asarray(y)
    peak = {c: grid[np.argmax(gaussian_kde(p_bll[y == c])(grid))] for c in (0, 1)}
    return peak[1] + width * p_bll[y == 1].std(), peak[0] - width * p_bll[y == 0].std()


def _bootstrap_one(X_train, y_train, X, seed, device):
    """P_BLL on X of a TabPFN conditioned on the bootstrap resample seed of (X_train, y_train)."""
    Xb, yb = resample(X_train, y_train, random_state=seed)
    return tabpfn(device=device).fit(Xb, yb).predict_proba(X)[:, 0]


def bootstrap_pbll(X_train, y_train, X, n_models=N_BOOTSTRAP, n_jobs=1, device=DEVICE):
    """(mean, standard deviation) of P_BLL on X, for n_models TabPFN models conditioned on bootstrap
    resamples of (X_train, y_train). On GPU, keep n_jobs=1.

    Args:
        X_train (np.ndarray): training features, shape (n, n_features).
        y_train (np.ndarray): training labels, shape (n,), 0 (BLL) or 1 (FSRQ).
        X (np.ndarray): features of the sources to classify, shape (m, n_features).
        n_models (int): number of bootstrap resamples (seeds 0 to n_models - 1), one TabPFN each.
        n_jobs (int): number of parallel processes.
        device (str): "cpu", "mps" or "cuda".

    Returns:
        tuple: (mean, std): mean and standard deviation of P_BLL over the models, two arrays (m,).
    """
    p = np.array(Parallel(n_jobs=n_jobs)(
        delayed(_bootstrap_one)(X_train, y_train, X, seed, device) for seed in range(n_models)))
    return p.mean(axis=0), p.std(axis=0)


# --- feature importance

def importances(model, X_test, y_test, features, n_repeats=N_PERMUTATIONS, seed=SEED):
    """Permutation importance (mean drop of each metric) of an already fitted model, on the test
    sample: one column per metric, one row per feature.

    Args:
        model (classifier): fitted scikit-learn-compatible model.
        X_test (np.ndarray): test features, shape (n, n_features).
        y_test (np.ndarray): test labels, shape (n,).
        features (list): names of the features, in the order of the columns of X_test.
        n_repeats (int): number of permutations of each feature.
        seed (int): seed of the permutations.

    Returns:
        pd.DataFrame: mean drop of each metric of IMPORTANCE_METRICS (columns), one row per feature.
    """
    out = {}
    for metric in IMPORTANCE_METRICS:
        r = permutation_importance(model, X_test, y_test, scoring=metric, n_repeats=n_repeats, random_state=seed)
        out[metric] = r.importances_mean
    return pd.DataFrame(out, index=features)


def importances_cv(model, X, y, features, n_splits=5, n_repeats=N_PERMUTATIONS, seed=SEED):
    """Permutation importance averaged over the folds of a cross-validation (the model is refitted
    on each fold): too slow for TabPFN, used for XGBoost.

    Args:
        model (classifier): scikit-learn-compatible model, cloned and fitted in each fold.
        X (np.ndarray): features, shape (n, n_features).
        y (np.ndarray): labels, shape (n,).
        features (list): names of the features, in the order of the columns of X.
        n_splits (int): number of folds (StratifiedKFold, shuffled with seed).
        n_repeats (int): number of permutations of each feature.
        seed (int): seed of the folds and of the permutations.

    Returns:
        pd.DataFrame: as importances, averaged over the folds.
    """
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X, y)
    tables = [importances(clone(model).fit(X[tr], y[tr]), X[te], y[te], features, n_repeats, seed)
              for tr, te in folds]
    return sum(tables) / len(tables)
