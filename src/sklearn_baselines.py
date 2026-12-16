"""Torch-free reference models.

Their purpose is not to compete with the GNN. They let you run the whole
pipeline -- loading, harmonisation, cross-validation, statistics, table
generation -- on your real data in seconds, before committing to a long run,
and they give a sanity floor: if the GNN cannot beat logistic regression on
concatenated features, the graph is not contributing what the paper claims.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import Dataset, pair_matrix


def _wrap(ds: Dataset, factory):
    X, y = pair_matrix(ds), ds.labels

    def fit_predict(train_idx, test_idx, seed):
        est = factory(seed)
        est.fit(X[train_idx], y[train_idx])
        return est.predict_proba(X[test_idx])[:, 1]

    return fit_predict


def make_logreg(ds: Dataset, **_):
    return _wrap(ds, lambda s: make_pipeline(
        StandardScaler(with_mean=False),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=s),
    ))


def make_random_forest(ds: Dataset, n_estimators: int = 300, **_):
    return _wrap(ds, lambda s: RandomForestClassifier(
        n_estimators=n_estimators, class_weight="balanced_subsample",
        n_jobs=-1, random_state=s))


SMOKE_MODELS = {
    "Logistic regression (pair features)": make_logreg,
    "Random forest (pair features)": make_random_forest,
}
