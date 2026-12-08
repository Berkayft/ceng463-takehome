"""Leakage-safe preprocessing builders.

Each builder returns an *unfitted* ColumnTransformer. It is always placed as
the first step of a sklearn Pipeline, so in cross-validation it is re-fitted on
the training folds only and in final evaluation on the training partition only.
"""
from __future__ import annotations

import warnings

import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, KBinsDiscretizer, OneHotEncoder,
                                   OrdinalEncoder, StandardScaler)

from . import config as C


class QuietKBinsDiscretizer(KBinsDiscretizer):
    """KBinsDiscretizer that silences the 'bins too small are removed' warning.
    Several numeric features are counts with few distinct values (e.g. babies),
    so quantile bins legitimately collapse."""

    def fit(self, X, y=None, **kw):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return super().fit(X, y, **kw)


class ShiftedOrdinalEncoder(TransformerMixin, BaseEstimator):
    """Ordinal codes 1..K for levels seen in training (levels rarer than
    min_frequency share one code) and code 0 for levels never seen in training.

    Categorical Naive Bayes needs non-negative integer codes and cannot handle a
    code it never saw; because code 0 is reserved, an unseen level falls back on
    the Laplace-smoothed probability of an empty category instead of crashing."""

    def __init__(self, min_frequency=None):
        self.min_frequency = min_frequency

    def fit(self, X, y=None):
        self.encoder_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                       min_frequency=self.min_frequency).fit(X)
        return self

    def transform(self, X):
        return self.encoder_.transform(X) + 1

    def get_feature_names_out(self, input_features=None):
        return self.encoder_.get_feature_names_out(input_features)


def _cat_imputer():
    # Missing agent/company/country is structural ("booked without an agent"),
    # so it becomes its own level instead of the most frequent value.
    return SimpleImputer(strategy="constant", fill_value="missing")


def onehot_scaled(numeric=None, categorical=None, scale: bool = True) -> ColumnTransformer:
    """For distance- and gradient-based models (Logistic Regression, k-NN).

    numeric: median imputation (+ standardisation)
    categorical: constant imputation + one-hot; levels rarer than MIN_CAT_FREQ in
    the training data and levels never seen in training both map to the
    'infrequent' column, so unseen categories at prediction time are safe.
    """
    numeric = C.NUMERIC_FEATURES if numeric is None else numeric
    categorical = C.CATEGORICAL_FEATURES if categorical is None else categorical
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), numeric),
            ("cat", Pipeline([
                ("impute", _cat_imputer()),
                ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                         min_frequency=C.MIN_CAT_FREQ,
                                         sparse_output=False)),
            ]), categorical),
        ],
        verbose_feature_names_out=False,
    )


def ordinal(numeric=None, categorical=None) -> ColumnTransformer:
    """For tree models: scaling is irrelevant (splits are rank-based), and an
    integer code per category keeps the feature count small. Unseen and rare
    categories get dedicated codes."""
    numeric = C.NUMERIC_FEATURES if numeric is None else numeric
    categorical = C.CATEGORICAL_FEATURES if categorical is None else categorical
    return ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), numeric),
            ("cat", Pipeline([
                ("impute", _cat_imputer()),
                ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value",
                                           unknown_value=-1,
                                           min_frequency=C.MIN_CAT_FREQ)),
            ]), categorical),
        ],
        verbose_feature_names_out=False,
    )


def _cap_counts(X, cap):
    return np.clip(np.asarray(X, dtype=float), 0, cap)


def nb_categorical(n_bins: int = 10, counts_as_categories: bool = False) -> ColumnTransformer:
    """For Categorical Naive Bayes: every feature becomes a discrete code.

    numeric: median imputation + quantile binning (bin edges learned on training data).
      If counts_as_categories, the count features in C.COUNT_FEATURES are not
      binned but kept as their values 0, 1, 2 and 'COUNT_CAP or more'.
    categorical: constant imputation + ordinal codes (0 reserved for unseen levels)
    """
    def binner(cols):
        return (Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("bin", QuietKBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile",
                                          quantile_method="averaged_inverted_cdf")),
        ]), cols)

    if counts_as_categories:
        numeric_parts = [
            ("num", *binner(C.CONTINUOUS_FEATURES)),
            ("count", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("cap", FunctionTransformer(_cap_counts, kw_args={"cap": C.COUNT_CAP},
                                            feature_names_out="one-to-one")),
            ]), C.COUNT_FEATURES),
        ]
    else:
        numeric_parts = [("num", *binner(C.NUMERIC_FEATURES))]
    return ColumnTransformer(
        numeric_parts + [
            ("cat", Pipeline([
                ("impute", _cat_imputer()),
                ("ordinal", ShiftedOrdinalEncoder(min_frequency=C.MIN_CAT_FREQ)),
            ]), C.CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
