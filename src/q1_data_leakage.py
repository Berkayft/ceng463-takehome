"""Question 1 - data audit, partition design, leakage-safe preprocessing and a
controlled leakage demonstration on the Hotel Booking Demand data.

Run from the project root:
    .venv/bin/python -m src.q1_data_leakage

Test-set discipline: the test partition is created here and then only counted
(size and class proportion). Every statistic that involves the target and is
used to make a decision (feature exclusion, leakage evidence, temporal check)
is computed on the TRAINING partition only.
"""
from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import (StratifiedGroupKFold, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, TargetEncoder
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from . import data
from . import preprocess as P
from . import utils as U

SUMMARY: dict = {}
N_SPLIT_REPEATS = 1000      # repetitions in the random-vs-stratified simulation
SMALL_N = 500               # sample size of the small-data regime in that simulation
SELECT_K = 30               # features kept by SelectKBest in the selection-leak demo
TE_COLUMNS = ["country", "agent", "company"]   # high-cardinality columns for target encoding


def log(msg):
    print(f"[Q1] {msg}", flush=True)


# =====================================================================
# (a) Dataset description and audit
# =====================================================================
def column_kind(col):
    if col == C.TARGET:
        return "target"
    if col == "reservation_status_date":
        return "date"
    if col in C.CATEGORICAL_FEATURES or col in ("reservation_status", "assigned_room_type"):
        return "categorical"
    return "numeric"


def column_role(col):
    if col == C.TARGET:
        return "target"
    if col in C.LEAKAGE_EXCLUDED:
        return "excluded (leakage)"
    if col in C.OTHER_EXCLUDED:
        return "excluded (other)"
    if col in C.RESIDUAL_RISK_FEATURES:
        return "feature (risk)"
    return "feature"


def column_notes(raw: pd.DataFrame, col: str) -> str:
    s = raw[col]
    notes = {
        "adr": lambda: f"{(s < 0).sum()} negative, {(s > 1000).sum()} > 1000, {(s == 0).sum()} zero",
        "adults": lambda: f"{(s == 0).sum()} zero; {(s > 10).sum()} above 10",
        "children": lambda: f"{s.isna().sum()} missing; max {s.max():g}",
        "babies": lambda: f"{(s >= 9).sum()} rows with 9 or more",
        "meal": lambda: f"'Undefined' in {(s == 'Undefined').sum()} rows (same as SC)",
        "market_segment": lambda: f"'Undefined' in {(s == 'Undefined').sum()} rows",
        "distribution_channel": lambda: f"'Undefined' in {(s == 'Undefined').sum()} rows",
        "country": lambda: f"{s.nunique()} levels, many rare",
        "agent": lambda: f"{s.nunique()} IDs; missing = no agent",
        "company": lambda: f"{s.nunique()} IDs; missing = no company",
        "reservation_status": lambda: "deterministic function of the target",
        "reservation_status_date": lambda: "recorded at the final status",
        "assigned_room_type": lambda: f"differs from reserved in {(s != raw['reserved_room_type']).sum()} rows",
        "required_car_parking_spaces": lambda: f"{(s > 0).sum()} rows above 0",
        "lead_time": lambda: f"right-skewed, max {s.max()} days",
        "previous_cancellations": lambda: f"{(s > 0).sum()} rows above 0",
        "days_in_waiting_list": lambda: f"{(s > 0).sum()} rows above 0",
        "booking_changes": lambda: "updated until check-in or cancellation",
        "total_of_special_requests": lambda: "updated until check-in or cancellation",
        "arrival_date_week_number": lambda: "redundant with month and day",
        "arrival_date_year": lambda: f"{s.min()} to {s.max()} only",
        "stays_in_week_nights": lambda: (
            f"{((s + raw['stays_in_weekend_nights']) == 0).sum()} zero-night stays (with weekend)"),
        "deposit_type": lambda: "'Non Refund' level behaves anomalously (see Table)",
    }
    return notes.get(col, lambda: "")()


def summarise_values(s: pd.Series, kind: str) -> str:
    if kind in ("numeric", "target"):
        return f"{s.min():g} to {s.max():g} (median {s.median():g})"
    if kind == "date":
        return f"{s.min()} to {s.max()}"
    vals = s.dropna()
    if s.name in ("agent", "company"):
        vals = vals.astype(int).astype(str)
    vc = vals.value_counts(normalize=True)
    return f"top {vc.index[0]} ({vc.iloc[0] * 100:.1f}%)"


def part_a(raw: pd.DataFrame, df: pd.DataFrame, clean_log: pd.DataFrame):
    log("(a) audit")
    rows = []
    for col in raw.columns:
        kind = column_kind(col)
        s = raw[col]
        rows.append({
            "Column": col,
            "Type": kind,
            "Unique": int(s.nunique()),
            "Missing %": 100 * s.isna().mean(),
            "Values": summarise_values(s, kind),
            "Notes": column_notes(raw, col),
            "Role": column_role(col),
        })
    audit = pd.DataFrame(rows)
    U.save_table(audit, "q1_audit_table",
                 "Dataset audit of the 32 raw columns (119,390 rows). Missing counts include the "
                 "literal string NULL. Role is the decision taken for modelling.",
                 float_fmt="{:.2f}", size=r"\scriptsize\setlength{\tabcolsep}{3pt}",
                 col_format=r"llrr>{\raggedright\arraybackslash}p{2.6cm}"
                            r">{\raggedright\arraybackslash}p{3.2cm}>{\raggedright\arraybackslash}p{1.7cm}")

    # ---- anomaly checks on the raw file and the decision for each
    guests = raw["adults"] + raw["children"].fillna(0) + raw["babies"]
    nights = raw["stays_in_weekend_nights"] + raw["stays_in_week_nights"]
    anomalies = pd.DataFrame([
        ("Exact duplicate rows (all 32 columns)", raw.duplicated().sum(), "dropped (keep first)"),
        ("Zero guests (adults + children + babies = 0)", (guests == 0).sum(), "dropped"),
        ("Negative average daily rate", (raw["adr"] < 0).sum(), "dropped"),
        ("Average daily rate above 1000", (raw["adr"] > 1000).sum(), "dropped"),
        ("Average daily rate exactly 0", (raw["adr"] == 0).sum(), "kept (complimentary stays)"),
        ("Zero-night stays", (nights == 0).sum(), "kept (day use is possible)"),
        ("More than 10 adults", (raw["adults"] > 10).sum(), "kept (group bookings)"),
        ("9 or more babies", (raw["babies"] >= 9).sum(), "kept (rare, implausible)"),
        ("Missing children", raw["children"].isna().sum(), "median-imputed in pipeline"),
        ("Missing country", raw["country"].isna().sum(), "own level in pipeline"),
        ("Missing agent", raw["agent"].isna().sum(), "own level in pipeline"),
        ("Missing company", raw["company"].isna().sum(), "own level in pipeline"),
        ("meal = 'Undefined'", (raw["meal"] == "Undefined").sum(), "recoded to SC"),
    ], columns=["Check", "Rows (raw)", "Decision"])
    U.save_table(anomalies, "q1_anomalies", "Data-quality checks on the raw file and the "
                 "label-agnostic rule applied to each.", col_format="lrl")
    U.save_table(clean_log.rename(columns={"rule": "Cleaning rule (applied in order)", "rows": "Rows",
                                           "action": "Action"}),
                 "q1_cleaning_log", "Cleaning rules in the order applied (counts after previous rules).",
                 col_format="lrl")

    # ---- duplicate structure (label-agnostic)
    dup_sizes = raw.groupby(list(raw.columns), dropna=False).size()
    SUMMARY["duplicates"] = {
        "exact_duplicate_rows": int(raw.duplicated().sum()),
        "rows_in_duplicate_groups": int(dup_sizes[dup_sizes > 1].sum()),
        "duplicate_groups": int((dup_sizes > 1).sum()),
        "largest_group": int(dup_sizes.max()),
    }

    # ---- class distribution (raw vs cleaned, overall and per hotel)
    def dist(frame, name):
        vc = frame[C.TARGET].value_counts()
        return {"Data": name, "Rows": len(frame), "Not cancelled": int(vc.get(0, 0)),
                "Cancelled": int(vc.get(1, 0)), "Cancelled %": 100 * frame[C.TARGET].mean()}

    cls = pd.DataFrame([
        dist(raw, "raw"),
        dist(df, "cleaned"),
        dist(df[df["hotel"] == "City Hotel"], "cleaned, City Hotel"),
        dist(df[df["hotel"] == "Resort Hotel"], "cleaned, Resort Hotel"),
    ])
    U.save_table(cls, "q1_class_distribution", "Class distribution before and after cleaning.",
                 float_fmt="{:.2f}", col_format="lrrrr")
    SUMMARY["class_distribution"] = cls.to_dict(orient="records")

    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    labels = cls["Data"]
    ax.barh(labels, 100 - cls["Cancelled %"], color="#9bb7d4", label="not cancelled")
    ax.barh(labels, cls["Cancelled %"], left=100 - cls["Cancelled %"], color="#d9776a", label="cancelled")
    for i, v in enumerate(cls["Cancelled %"]):
        ax.text(100 - v / 2, i, f"{v:.1f}%", va="center", ha="center", color="white", fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of bookings (%)")
    ax.invert_yaxis()
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    U.save_fig(fig, "q1_class_distribution")

    # ---- evidence for problematic predictors (training partition only)
    tr = df[df["partition"] == "train"]
    y = tr[C.TARGET]

    def ev(pred, cond, mask, decision):
        return {"Predictor": pred, "Condition": cond, "Rows (train)": int(mask.sum()),
                "Cancelled %": 100 * y[mask].mean() if mask.any() else np.nan, "Decision": decision}

    ev_rows = []
    for status in ["Canceled", "No-Show", "Check-Out"]:
        ev_rows.append(ev("reservation_status", f"= {status}", tr["reservation_status"] == status, "excluded"))
    same_room = tr["assigned_room_type"] == tr["reserved_room_type"]
    ev_rows += [
        ev("assigned_room_type", "= reserved type", same_room, "excluded"),
        ev("assigned_room_type", "differs from reserved", ~same_room, "excluded"),
        ev("required_car_parking_spaces", "= 0", tr["required_car_parking_spaces"] == 0, "excluded"),
        ev("required_car_parking_spaces", "> 0", tr["required_car_parking_spaces"] > 0, "excluded"),
        ev("deposit_type", "= Non Refund", tr["deposit_type"] == "Non Refund", "kept, flagged"),
        ev("deposit_type", "= No Deposit", tr["deposit_type"] == "No Deposit", "kept, flagged"),
        ev("country", "= PRT", tr["country"] == "PRT", "kept, flagged"),
        ev("country", "other", tr["country"].notna() & (tr["country"] != "PRT"), "kept, flagged"),
        ev("booking_changes", "= 0", tr["booking_changes"] == 0, "kept, flagged"),
        ev("booking_changes", "> 0", tr["booking_changes"] > 0, "kept, flagged"),
        ev("days_in_waiting_list", "> 0", tr["days_in_waiting_list"] > 0, "kept, flagged"),
        ev("total_of_special_requests", "= 0", tr["total_of_special_requests"] == 0, "kept, flagged"),
        ev("total_of_special_requests", "> 0", tr["total_of_special_requests"] > 0, "kept, flagged"),
    ]
    evidence = pd.DataFrame(ev_rows)
    U.save_table(evidence, "q1_problematic_predictors",
                 "Cancellation rate conditional on potentially problematic predictors "
                 "(training partition only; overall rate "
                 f"{100 * y.mean():.1f}\\%).", float_fmt="{:.1f}", col_format="llrrl")
    SUMMARY["problematic_predictors"] = evidence.to_dict(orient="records")

    # ---- conflicting labels: identical model inputs, different targets (train only)
    key = data.duplicate_key(tr, C.FEATURES)
    per_key = tr.groupby(key)[C.TARGET].agg(["nunique", "size"])
    SUMMARY["conflicting_labels_train"] = {
        "groups_with_both_labels": int((per_key["nunique"] > 1).sum()),
        "rows_in_those_groups": int(per_key.loc[per_key["nunique"] > 1, "size"].sum()),
        "train_rows": len(tr),
    }

    SUMMARY["dataset"] = {
        "raw_rows": len(raw), "raw_columns": raw.shape[1],
        "clean_rows": len(df),
        "n_numeric_features": len(C.NUMERIC_FEATURES),
        "n_categorical_features": len(C.CATEGORICAL_FEATURES),
        "excluded_leakage": list(C.LEAKAGE_EXCLUDED), "excluded_other": list(C.OTHER_EXCLUDED),
    }


# =====================================================================
# (b) Partitions: stratified vs ordinary random sampling
# =====================================================================
def deviations(y, cov, seed, stratify):
    """|share in partition - share in full sample| in percentage points."""
    tr, va, te = data.split_indices(y, seed, stratify)
    p, q = y.mean(), cov.mean()
    out = {}
    for name, idx in [("train", tr), ("val", va), ("test", te)]:
        out[f"y_{name}"] = 100 * abs(y[idx].mean() - p)
        out[f"cov_{name}"] = 100 * abs(cov[idx].mean() - q)
    return out


def part_b(df: pd.DataFrame):
    log("(b) partitions")
    # actual partitions used everywhere
    rate = df[C.TARGET].mean()
    rows = []
    for name in ["train", "val", "test"]:
        part = df[df["partition"] == name]
        rows.append({"Partition": name, "Rows": len(part), "Share %": 100 * len(part) / len(df),
                     "Cancelled": int(part[C.TARGET].sum()),
                     "Cancelled %": 100 * part[C.TARGET].mean(),
                     "Deviation (pp)": 100 * (part[C.TARGET].mean() - rate)})
    rows.append({"Partition": "all", "Rows": len(df), "Share %": 100.0,
                 "Cancelled": int(df[C.TARGET].sum()), "Cancelled %": 100 * rate, "Deviation (pp)": 0.0})
    sizes = pd.DataFrame(rows)
    U.save_table(sizes, "q1_partitions",
                 f"Fixed stratified partitions (seed {C.SEED}) used in Questions 1, 2, 4 and 5.",
                 float_fmt="{:.3f}", col_format="lrrrrr")
    SUMMARY["partitions"] = sizes.to_dict(orient="records")

    # repeated-split simulation: target proportion and a rare covariate
    y_full = df[C.TARGET].to_numpy()
    cov_full = (df["deposit_type"] == "Non Refund").to_numpy().astype(float)
    rng = np.random.default_rng(C.SEED)
    records = []
    t0 = time.time()
    for r in range(N_SPLIT_REPEATS):
        sub = rng.choice(len(df), size=SMALL_N, replace=False)
        for regime, (yy, cc) in {"full": (y_full, cov_full), f"n={SMALL_N}": (y_full[sub], cov_full[sub])}.items():
            for scheme, strat in [("random", False), ("stratified", True)]:
                d = deviations(yy, cc, seed=r, stratify=strat)
                records.append({"regime": regime, "scheme": scheme, **d})
    sim = pd.DataFrame(records)
    log(f"    split simulation: {time.time() - t0:.1f}s")

    rows = []
    for (regime, scheme), g in sim.groupby(["regime", "scheme"], sort=False):
        for what, label in [("y", "target"), ("cov", "Non Refund share")]:
            for part in ["train", "val", "test"]:
                v = g[f"{what}_{part}"]
                rows.append({"Regime": regime, "Sampling": scheme, "Quantity": label, "Partition": part,
                             "Mean |dev| (pp)": v.mean(), "95th pct (pp)": v.quantile(0.95),
                             "Max (pp)": v.max()})
    sim_tab = pd.DataFrame(rows)
    sim_tab.to_csv(C.TABLES / "q1_split_simulation_full.csv", index=False)
    compact = sim_tab[sim_tab["Partition"] == "val"].drop(columns="Partition")
    U.save_table(compact, "q1_split_simulation",
                 f"Absolute deviation of the validation partition from the full-sample proportion over "
                 f"{N_SPLIT_REPEATS} repeated 60/20/20 splits (percentage points). The second regime "
                 f"draws a fresh random subsample of {SMALL_N} rows in each repetition.",
                 float_fmt="{:.3f}", col_format="lllrrr")
    SUMMARY["split_simulation_val"] = compact.to_dict(orient="records")

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8), sharey=False)
    for ax, regime in zip(axes, ["full", f"n={SMALL_N}"]):
        g = sim[sim["regime"] == regime]
        series, labels = [], []
        for what, lab in [("y", "target"), ("cov", "Non Refund")]:
            for scheme in ["random", "stratified"]:
                series.append(g.loc[g["scheme"] == scheme, f"{what}_val"])
                labels.append(f"{lab}\n{scheme}")
        bp = ax.boxplot(series, tick_labels=labels, showfliers=False, patch_artist=True)
        for patch, col in zip(bp["boxes"], ["#d9776a", "#6a9bd9"] * 2):
            patch.set_facecolor(col)
            patch.set_alpha(0.6)
        ax.set_title(f"{'full data (n=%d)' % len(df) if regime == 'full' else 'subsample ' + regime}")
        ax.set_ylabel("|validation share - overall| (pp)")
        ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    U.save_fig(fig, "q1_split_simulation")


# =====================================================================
# (c) Leakage-safe preprocessing
# =====================================================================
def part_c(df: pd.DataFrame):
    log("(c) preprocessing")
    design = pd.DataFrame([
        ("Median imputation (numeric)", "yes", "yes", "yes", "yes"),
        ("Constant 'missing' level (categorical)", "yes", "yes", "yes", "yes"),
        ("Standardisation", "yes", "Gaussian NB only (no effect)", "yes", "no"),
        ("One-hot encoding", "yes", "Gaussian/Bernoulli NB", "yes", "no"),
        ("Ordinal codes", "no", "Categorical NB", "no", "yes"),
        ("Discretisation of numerics", "no", "Categorical NB", "no", "no"),
        ("Rare/unseen level -> shared level", "yes", "yes", "yes", "yes"),
    ], columns=["Transformation (fit on training data only)", "Log. Reg.", "Naive Bayes", "k-NN", "Trees"])
    U.save_table(design, "q1_preprocessing_by_family",
                 "Which learned transformations each model family receives. All are fitted inside a "
                 "Pipeline, i.e. on the training folds only.", col_format="lllll")

    tr = df[df["partition"] == "train"]
    va = df[df["partition"] == "val"]
    pre = P.onehot_scaled().fit(tr[C.FEATURES], tr[C.TARGET])
    enc = pre.named_transformers_["cat"].named_steps["onehot"]
    rows = []
    for i, col in enumerate(C.CATEGORICAL_FEATURES):
        tr_levels = set(tr[col].fillna("missing"))
        va_levels = va[col].fillna("missing")
        unseen = ~va_levels.isin(tr_levels)
        infreq = enc.infrequent_categories_[i]
        rows.append({"Column": col, "Levels (train)": len(tr_levels),
                     "Infrequent": 0 if infreq is None else len(infreq),
                     "One-hot cols": len(enc.categories_[i]) - (0 if infreq is None else len(infreq))
                     + (0 if infreq is None else 1),
                     "Unseen (val)": int(va_levels[unseen].nunique()),
                     "Val rows unseen": int(unseen.sum())})
    unk = pd.DataFrame(rows)
    U.save_table(unk, "q1_unknown_categories",
                 f"Categorical encoding fitted on the training partition (min. frequency "
                 f"{C.MIN_CAT_FREQ}). Unseen validation levels are routed to the infrequent column.",
                 col_format="lrrrrr")
    SUMMARY["encoding"] = {
        "onehot_output_dim": int(len(pre.get_feature_names_out())),
        "unseen_val_rows_total": int(unk["Val rows unseen"].sum()),
    }


# =====================================================================
# (d) Controlled leakage demonstration
# =====================================================================
class NaiveTargetMeanEncoder(BaseEstimator, TransformerMixin):
    """Replaces each category by the mean target of that category, with no
    cross-fitting or smoothing. Used ONLY in the INVALID procedure, where it is
    fitted on all training rows before cross-validation."""

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y):
        y = pd.Series(np.asarray(y), index=X.index)
        self.global_ = y.mean()
        self.maps_ = {c: y.groupby(X[c].fillna("missing")).mean() for c in self.columns}
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.columns:
            X[c] = X[c].fillna("missing").map(self.maps_[c]).astype(float).fillna(self.global_)
        return X


def logreg():
    return LogisticRegression(max_iter=5000)


def evaluate(name, validity, model_desc, estimator, X_cv, y_cv, X_val, y_val, cv, groups=None,
             X_fit=None, y_fit=None):
    """CV on (X_cv, y_cv), then fit on (X_fit, y_fit) [defaults to X_cv] and score on validation."""
    t0 = time.time()
    res = cross_validate(estimator, X_cv, y_cv, cv=cv, groups=groups,
                         scoring=["f1_macro", "accuracy"], n_jobs=C.CV_FOLDS)
    estimator.fit(X_cv if X_fit is None else X_fit, y_cv if y_fit is None else y_fit)
    pred = estimator.predict(X_val)
    row = {"Procedure": name, "Validity": validity, "Model": model_desc,
           "CV Macro-F1": res["test_f1_macro"].mean(), "CV sd": res["test_f1_macro"].std(ddof=1),
           "Val Macro-F1": f1_score(y_val, pred, average="macro"),
           "CV Accuracy": res["test_accuracy"].mean(),
           "Val Accuracy": accuracy_score(y_val, pred)}
    row["CV - Val (Macro-F1)"] = row["CV Macro-F1"] - row["Val Macro-F1"]
    log(f"    {name:<44s} {validity:<8s} CV {row['CV Macro-F1']:.4f}  val {row['Val Macro-F1']:.4f}"
        f"  ({time.time() - t0:.1f}s)")
    return row


def evaluate_dedup_cv(name, validity, model_desc, make_est, X, y, groups, splitter, X_val, y_val):
    """CV where models are fitted on all rows of the fit folds (duplicates
    included) but each evaluation fold is scored on one row per duplicate group,
    so the CV estimate targets the same de-duplicated population as validation."""
    t0 = time.time()
    f1s, accs = [], []
    use_groups = groups if isinstance(splitter, StratifiedGroupKFold) else None
    for fit_idx, ev_idx in splitter.split(X, y, use_groups):
        est = make_est().fit(X.iloc[fit_idx], y[fit_idx])
        first = ev_idx[~pd.Series(groups[ev_idx]).duplicated().to_numpy()]
        pred = est.predict(X.iloc[first])
        f1s.append(f1_score(y[first], pred, average="macro"))
        accs.append(accuracy_score(y[first], pred))
    est = make_est().fit(X, y)
    pred = est.predict(X_val)
    row = {"Procedure": name, "Validity": validity, "Model": model_desc,
           "CV Macro-F1": np.mean(f1s), "CV sd": np.std(f1s, ddof=1),
           "Val Macro-F1": f1_score(y_val, pred, average="macro"),
           "CV Accuracy": np.mean(accs), "Val Accuracy": accuracy_score(y_val, pred)}
    row["CV - Val (Macro-F1)"] = row["CV Macro-F1"] - row["Val Macro-F1"]
    log(f"    {name:<44s} {validity:<8s} CV {row['CV Macro-F1']:.4f}  val {row['Val Macro-F1']:.4f}"
        f"  ({time.time() - t0:.1f}s)")
    return row


def part_d(raw: pd.DataFrame, df: pd.DataFrame):
    log("(d) leakage demonstration")
    tr = df[df["partition"] == "train"]
    va = df[df["partition"] == "val"]
    X_tr, y_tr = tr[C.FEATURES], tr[C.TARGET].to_numpy()
    X_va, y_va = va[C.FEATURES], va[C.TARGET].to_numpy()
    skf = StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.SEED)
    rows = []

    # --- Pair 1: valid baseline vs target-derived feature ----------------------
    valid = Pipeline([("pre", P.onehot_scaled()), ("clf", logreg())])
    rows.append(evaluate("A. Baseline pipeline", "VALID", "LogReg", valid, X_tr, y_tr, X_va, y_va, skf))
    leak_cols = C.CATEGORICAL_FEATURES + ["reservation_status"]
    invalid = Pipeline([("pre", P.onehot_scaled(categorical=leak_cols)), ("clf", logreg())])
    rows.append(evaluate("A'. + reservation_status (target-derived)", "INVALID", "LogReg", invalid,
                         tr[C.FEATURES + ["reservation_status"]], y_tr,
                         va[C.FEATURES + ["reservation_status"]], y_va, skf))

    # --- Pair 2: scaling + feature selection inside vs before CV ------------------
    valid = Pipeline([("pre", P.onehot_scaled()), ("sel", SelectKBest(f_classif, k=SELECT_K)),
                      ("clf", logreg())])
    rows.append(evaluate(f"B. Scale + select k={SELECT_K} inside CV", "VALID", "LogReg",
                         valid, X_tr, y_tr, X_va, y_va, skf))
    pre_all = P.onehot_scaled().fit(X_tr, y_tr)                 # INVALID: fit on all training rows
    sel_all = SelectKBest(f_classif, k=SELECT_K).fit(pre_all.transform(X_tr), y_tr)
    Z_tr = sel_all.transform(pre_all.transform(X_tr))
    Z_va = sel_all.transform(pre_all.transform(X_va))
    rows.append(evaluate(f"B'. Scale + select k={SELECT_K} on all rows first", "INVALID", "LogReg",
                         logreg(), Z_tr, y_tr, Z_va, y_va, skf))

    # --- Pair 3: target encoding cross-fitted in-fold vs naive on all rows ----------
    # A flexible model is used here because it can isolate the encoded value of
    # a rare level; a linear model barely exploits it (see README).
    other_cat = [c for c in C.CATEGORICAL_FEATURES if c not in TE_COLUMNS]

    def te_pipeline(te_step):
        return ColumnTransformer([
            ("num", SimpleImputer(strategy="median"), C.NUMERIC_FEATURES),
            ("te", te_step, TE_COLUMNS),
            ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                              ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value",
                                                         unknown_value=-1,
                                                         min_frequency=C.MIN_CAT_FREQ))]), other_cat),
        ])

    def tree20():
        return DecisionTreeClassifier(min_samples_leaf=20, random_state=C.SEED)

    valid_te = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("te", TargetEncoder(target_type="binary",
                             cv=StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.SEED))),
    ])
    valid = Pipeline([("pre", te_pipeline(valid_te)), ("clf", tree20())])
    rows.append(evaluate("C. Target encoding cross-fitted in-fold", "VALID", "Tree (leaf>=20)",
                         valid, X_tr, y_tr, X_va, y_va, skf))
    naive = NaiveTargetMeanEncoder(TE_COLUMNS).fit(X_tr, y_tr)  # INVALID: uses every training label
    invalid = Pipeline([("pre", te_pipeline("passthrough")), ("clf", tree20())])
    rows.append(evaluate("C'. Target mean encoding on all rows first", "INVALID", "Tree (leaf>=20)",
                         invalid, naive.transform(X_tr), y_tr, naive.transform(X_va), y_va, skf))

    # --- Pair 4: duplicates kept; grouped vs ordinary folds ---------------------------
    # Rows of the raw file whose duplicate group belongs to the training partition.
    full, _ = data.clean(raw, drop_duplicates=False)
    key_to_part = dict(zip(df["dup_key"], df["partition"]))
    full["partition"] = full["dup_key"].map(key_to_part)
    assert full["partition"].notna().all()
    dtr = full[full["partition"] == "train"].reset_index(drop=True)
    Xd, yd, groups = dtr[C.FEATURES], dtr[C.TARGET].to_numpy(), dtr["dup_key"].to_numpy()

    def tree():
        return Pipeline([("pre", P.ordinal()), ("clf", DecisionTreeClassifier(random_state=C.SEED))])

    sgkf = StratifiedGroupKFold(C.CV_FOLDS, shuffle=True, random_state=C.SEED)
    overlap = [np.isin(groups[e], groups[f]).mean() for f, e in skf.split(Xd, yd)]
    rows.append(evaluate_dedup_cv("D. Duplicates kept, grouped folds", "VALID", "Tree (unpruned)",
                                  tree, Xd, yd, groups, sgkf, X_va, y_va))
    rows.append(evaluate_dedup_cv("D'. Duplicates kept, ordinary folds", "INVALID", "Tree (unpruned)",
                                  tree, Xd, yd, groups, skf, X_va, y_va))
    SUMMARY["duplicate_leak"] = {
        "train_rows_with_duplicates_kept": int(len(dtr)),
        "mean_share_of_eval_fold_rows_with_copy_in_fit_folds": float(np.mean(overlap)),
    }

    res = pd.DataFrame(rows)
    short = res.rename(columns={"CV Macro-F1": "CV F1", "Val Macro-F1": "Val F1",
                                "CV - Val (Macro-F1)": "CV - Val"})
    U.save_table(short[["Procedure", "Validity", "Model", "CV F1", "CV sd", "Val F1", "CV - Val"]],
                 "q1_leakage_demo",
                 f"Controlled leakage demonstration. CV: {C.CV_FOLDS}-fold stratified CV inside the "
                 "training partition; Val: model refitted on the training partition and scored on the "
                 "validation partition. INVALID procedures are shown for demonstration only and are "
                 "never used for model selection. All scores are Macro-F1.",
                 float_fmt="{:.4f}", size=r"\footnotesize",
                 col_format=r">{\raggedright\arraybackslash}p{5.4cm}llrrrr")
    res.to_csv(C.TABLES / "q1_leakage_demo_full.csv", index=False)
    SUMMARY["leakage_demo"] = res.to_dict(orient="records")

    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    x = np.arange(len(res))
    ax.bar(x - 0.2, res["CV Macro-F1"], 0.4, yerr=res["CV sd"], label="cross-validation (train)",
           color="#6a9bd9", capsize=2)
    ax.bar(x + 0.2, res["Val Macro-F1"], 0.4, label="validation partition", color="#e3b04b")
    ax.set_xticks(x, [f"{p.split('.')[0]}\n{v.lower()}" for p, v in zip(res["Procedure"], res["Validity"])])
    for tick, v in zip(ax.get_xticklabels(), res["Validity"]):
        if v == "INVALID":
            tick.set_color("#b03a2e")
            tick.set_fontweight("bold")
    ax.set_ylim(0.5, 1.02)
    ax.set_ylabel("Macro-F1")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    U.save_fig(fig, "q1_leakage_demo")


# =====================================================================
# (e) Failure modes: temporal drift check (training partition only)
# =====================================================================
def part_e(df: pd.DataFrame):
    log("(e) failure modes")
    tr = df[df["partition"] == "train"].sort_values("arrival_date")

    monthly = tr.groupby(tr["arrival_date"].dt.to_period("M"))[C.TARGET].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    ax.plot(monthly.index.to_timestamp(), 100 * monthly["mean"], marker="o", ms=3, color="#d9776a")
    ax.set_ylabel("cancelled (%)")
    ax.set_title("Monthly cancellation rate by arrival month (training partition)", fontsize=9)
    ax2 = ax.twinx()
    ax2.bar(monthly.index.to_timestamp(), monthly["size"], width=20, alpha=0.2, color="grey")
    ax2.set_ylabel("bookings", color="grey")
    ax2.spines["right"].set_visible(True)
    ax.set_zorder(ax2.get_zorder() + 1)   # draw the line above the bars
    ax.patch.set_visible(False)
    U.save_fig(fig, "q1_monthly_cancellation")

    cut = int(0.8 * len(tr))
    early, late = tr.iloc[:cut], tr.iloc[cut:]
    r_fit, r_eval = train_test_split(tr, test_size=len(late), stratify=tr[C.TARGET], random_state=C.SEED)
    rows = []
    for name, fit, ev in [("random 80/20 of train", r_fit, r_eval),
                          ("temporal: earliest 80% -> latest 20%", early, late)]:
        model = Pipeline([("pre", P.onehot_scaled()), ("clf", logreg())]).fit(fit[C.FEATURES], fit[C.TARGET])
        pred = model.predict(ev[C.FEATURES])
        rows.append({"Holdout": name, "Fit rows": len(fit), "Eval rows": len(ev),
                     "Eval period": f"{ev['arrival_date'].min():%Y-%m} to {ev['arrival_date'].max():%Y-%m}",
                     "Eval cancelled %": 100 * ev[C.TARGET].mean(),
                     "Macro-F1": f1_score(ev[C.TARGET], pred, average="macro"),
                     "Accuracy": accuracy_score(ev[C.TARGET], pred)})
    temp = pd.DataFrame(rows)
    U.save_table(temp, "q1_temporal_check",
                 "Random versus temporal hold-out inside the training partition (valid baseline "
                 "pipeline, logistic regression).", size=r"\footnotesize",
                 float_fmt={"Eval cancelled %": "{:.2f}", "Macro-F1": "{:.4f}", "Accuracy": "{:.4f}"},
                 col_format=r">{\raggedright\arraybackslash}p{4cm}rrlrrr")
    SUMMARY["temporal_check"] = temp.to_dict(orient="records")


def main():
    t0 = time.time()
    env = U.write_environment()
    log(f"environment: {env['cpu']}, python {env['python']}, sklearn {env['scikit-learn']}")
    raw = data.load_raw()
    df, clean_log = data.clean(raw)
    df["partition"] = data.get_split(df)
    part_a(raw, df, clean_log)
    part_b(df)
    part_c(df)
    part_d(raw, df)
    part_e(df)
    SUMMARY["runtime_seconds"] = round(time.time() - t0, 1)
    U.save_json(SUMMARY, "q1_summary")
    log(f"done in {SUMMARY['runtime_seconds']}s")


if __name__ == "__main__":
    main()
