"""Model factories and search spaces shared by Questions 2, 4 and 5.

A model is identified by (name, representation, params). `make()` rebuilds an
unfitted pipeline from that triple, so tuned configurations can be stored as
JSON and re-created later instead of pickling fitted models.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from . import preprocess as P

# ---------------------------------------------------------------- builders
BUILDERS = {
    ("Dummy", "none"): lambda: DummyClassifier(strategy="most_frequent"),
    ("LogReg", "one-hot + scaled"): lambda: Pipeline([
        ("pre", P.onehot_scaled()), ("clf", LogisticRegression(max_iter=5000))]),
    ("NaiveBayes", "categorical: all numerics binned"): lambda: Pipeline([
        ("pre", P.nb_categorical()), ("clf", CategoricalNB(min_categories=C.COUNT_CAP + 1))]),
    ("NaiveBayes", "categorical: continuous binned, counts kept"): lambda: Pipeline([
        ("pre", P.nb_categorical(counts_as_categories=True)), ("clf", CategoricalNB(min_categories=C.COUNT_CAP + 1))]),
    ("NaiveBayes", "gaussian: scaled numerics + one-hot"): lambda: Pipeline([
        ("pre", P.onehot_scaled()), ("clf", GaussianNB())]),
    ("kNN", "one-hot + scaled"): lambda: Pipeline([
        ("pre", P.onehot_scaled()), ("clf", KNeighborsClassifier())]),
    # Question 4: tree models on ordinal codes (scaling is irrelevant for threshold splits)
    ("Tree", "ordinal"): lambda: Pipeline([
        ("pre", P.ordinal()), ("clf", DecisionTreeClassifier(random_state=C.SEED))]),
    ("RandomForest", "ordinal"): lambda: Pipeline([
        ("pre", P.ordinal()),
        ("clf", RandomForestClassifier(n_estimators=200, n_jobs=8, random_state=C.SEED))]),
    ("AdaBoost", "ordinal"): lambda: Pipeline([
        ("pre", P.ordinal()),
        ("clf", AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1), random_state=C.SEED))]),
    ("GradBoost", "ordinal"): lambda: Pipeline([
        ("pre", P.ordinal()), ("clf", GradientBoostingClassifier(random_state=C.SEED))]),
}

# ---------------------------------------------------------------- search spaces (Q2)
# Each model may have several representations; the representation is treated
# as one more hyperparameter and chosen by the same CV protocol.
SPACES = {
    "LogReg": {
        "one-hot + scaled": {
            "clf__C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
            "clf__class_weight": [None, "balanced"],
        },
    },
    "NaiveBayes": {
        "categorical: all numerics binned": {
            "pre__num__bin__n_bins": [5, 10, 20],
            "clf__alpha": [0.01, 0.1, 1.0, 10.0],
        },
        "categorical: continuous binned, counts kept": {
            "pre__num__bin__n_bins": [5, 10, 20],
            "clf__alpha": [0.01, 0.1, 1.0, 10.0],
        },
        "gaussian: scaled numerics + one-hot": {
            "clf__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1],
        },
    },
    "kNN": {
        "one-hot + scaled": {
            "clf__n_neighbors": [5, 11, 21, 41, 81],
            "clf__weights": ["uniform", "distance"],
        },
    },
}


def make(name: str, representation: str = None, params: dict | None = None):
    """Unfitted estimator for a stored configuration."""
    if representation is None:
        representation = next(r for (n, r) in BUILDERS if n == name)
    est = BUILDERS[(name, representation)]()
    if params:
        est.set_params(**params)
    return est


def make_from_record(rec: dict):
    return make(rec["model"], rec["representation"], rec.get("params"))


class RandomUndersampler(ClassifierMixin, BaseEstimator):
    """Fits `estimator` on a class-balanced random subsample of the data it is
    given. Because the subsampling happens inside fit(), cross-validation only
    ever resamples the training folds; evaluation folds are left untouched."""

    def __init__(self, estimator, random_state=C.SEED):
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        classes, counts = np.unique(y, return_counts=True)
        n_min = counts.min()
        idx = np.sort(np.concatenate(
            [rng.choice(np.flatnonzero(y == c), n_min, replace=False) for c in classes]))
        X_sub = X.iloc[idx] if hasattr(X, "iloc") else X[idx]
        self.estimator_ = clone(self.estimator).fit(X_sub, y[idx])
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


def readable(params: dict) -> str:
    """Short text form of a parameter dict for tables."""
    def short(k):
        return k.split("__")[-1]
    return ", ".join(f"{short(k)}={v}" for k, v in params.items())
