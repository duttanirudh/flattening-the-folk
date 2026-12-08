"""Classifier helpers, cluster bootstrap and the flattening-index arithmetic."""
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_classifier(C=0.5):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C, max_iter=5000, class_weight="balanced"),
    )


def grouped_oof_predictions(X, y, groups, max_folds, seed, C=0.5):
    """Out-of-fold predictions where no group (singer / source file) is split across train and test.

    Returns (predictions, n_folds). Raises ValueError if some class has < 2 groups.
    """
    y = np.asarray(y)
    groups = np.asarray(groups)
    min_groups = pd.Series(groups).groupby(y).nunique().min()
    k = int(min(max_folds, min_groups))
    if k < 2:
        raise ValueError(f"some class has only {min_groups} group(s); need at least 2")
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    pred = np.empty(len(y), dtype=object)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)   # "least populated class" warnings
        for train, test in cv.split(X, y, groups):
            clf = make_classifier(C)
            clf.fit(X[train], y[train])
            pred[test] = clf.predict(X[test])
    return pred, k


def clip01(x):
    return float(np.clip(x, 0.0, 1.0)) if np.isfinite(x) else np.nan


def cluster_resample(df, group_col, rng):
    """Resample whole groups with replacement (keeps segments of one recording together)."""
    if df.empty:
        return df
    positions = list(df.groupby(group_col, sort=False).indices.values())
    chosen = rng.integers(len(positions), size=len(positions))
    idx = np.concatenate([positions[i] for i in chosen])
    return df.iloc[idx]


def ratio_loss(numerator, denominator):
    """1 - num/den clipped to [0, 1]; NaN if undefined."""
    if not (np.isfinite(numerator) and np.isfinite(denominator)) or denominator <= 0:
        return np.nan
    return clip01(1.0 - numerator / denominator)


def nanmean_or_nan(values):
    vals = [v for v in values if np.isfinite(v)]
    return float(np.mean(vals)) if vals else np.nan
