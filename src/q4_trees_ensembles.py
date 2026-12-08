"""Question 4 - decision tree, random forest, AdaBoost and gradient boosting on
the Q1 classification task, with the strongest non-tree model from Q2 as a
reference.

Run from the project root:
    .venv/bin/python -m src.q4_trees_ensembles

Protocol (identical to Q2): 5-fold stratified CV on the training partition,
selection by mean Macro-F1, refit on the training partition, one score on the
validation partition. Diagnostics that use the validation partition (tree
correlation, number of trees, importances) never feed back into tuning. Test
labels are not loaded.
"""
from __future__ import annotations

import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import plot_tree

from . import config as C
from . import data
from . import models as M
from . import utils as U

sklearn.set_config(working_memory=256)

SUMMARY: dict = {}
COLORS = {"LogReg": "#3b75af", "Tree": "#ef8636", "RandomForest": "#519e3e",
          "AdaBoost": "#a33b3b", "GradBoost": "#7a4fa0"}
TREE_GRID = {"clf__criterion": ["gini", "entropy"],
             "clf__max_depth": [3, 5, 8, 12, 16, 20, None],
             "clf__min_samples_leaf": [1, 5, 20, 50, 100],
             "clf__ccp_alpha": [0.0, 1e-4, 3e-4, 1e-3]}
RF_GRID = {"clf__max_depth": [10, 20, None], "clf__max_features": ["sqrt", 0.33, 0.66, 1.0]}
# Depth grids were widened when a run selected the largest depth in the grid
# (AdaBoost 3; gradient boosting 5, then 7); selection is still by CV only.
BOOST_GRIDS = {"AdaBoost": {"depth": [1, 2, 3, 4, 5], "learning_rate": [0.1, 0.5, 1.0]},
               "GradBoost": {"depth": [2, 3, 5, 7, 9], "learning_rate": [0.05, 0.1, 0.3]}}
N_MAX = 400                       # boosting rounds fitted; every prefix is evaluated
RF_TREES_CURVE = 500              # forest size for the number-of-trees curve
CORR_MAX_FEATURES = [1, "sqrt", 0.33, 0.66, 1.0]
SMALL_TREE_DEPTH = 3
N_REPEATS = 5                     # permutation-importance repeats
TRAIN_SUB = 10000                 # training rows used for training-score curves
CORRELATED_GROUPS = [("arrival_date_month", "arrival_date_week_number"),
                     ("market_segment", "distribution_channel")]


def log(msg):
    print(f"[Q4] {msg}", flush=True)


def cv():
    return StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.SEED)


def macro_f1(y, p):
    return f1_score(y, p, average="macro")


def depth_label(d):
    return "None" if d is None else str(d)


def param_column(res, key):
    """Hyperparameter values as plain objects; pandas would turn ints + None into floats + NaN."""
    return pd.Series([p[key] for p in res["params"]], index=res.index, dtype=object)


def search_space_table():
    def fmt(v):
        return ", ".join(depth_label(x) if x is None else str(x) for x in v)   # keep 1.0 (all features) distinct from 1
    rows = [{"Model": "Decision tree", "Hyperparameter": k.split("__")[-1], "Values": fmt(v)}
            for k, v in TREE_GRID.items()]
    rows += [{"Model": "Random forest", "Hyperparameter": k.split("__")[-1], "Values": fmt(v)}
             for k, v in RF_GRID.items()]
    rows.append({"Model": "Random forest", "Hyperparameter": "n_estimators",
                 "Values": f"200 (fixed; 1 to {RF_TREES_CURVE} studied separately)"})
    for kind, grid in BOOST_GRIDS.items():
        name = "AdaBoost" if kind == "AdaBoost" else "Gradient boosting"
        rows.append({"Model": name, "Hyperparameter": "base-tree max_depth", "Values": fmt(grid["depth"])})
        rows.append({"Model": name, "Hyperparameter": "learning_rate", "Values": fmt(grid["learning_rate"])})
        rows.append({"Model": name, "Hyperparameter": "n_estimators", "Values": f"1 to {N_MAX} (every round)"})
    U.save_table(pd.DataFrame(rows), "q4_search_space",
                 f"Question 4 search spaces (ordinal-coded categoricals; {C.CV_FOLDS}-fold stratified CV on the "
                 f"training partition, seed {C.SEED}; selection metric Macro-F1). AdaBoost uses the SAMME "
                 "algorithm with decision-tree base learners; gradient boosting uses log-loss. The boosting depth "
                 "grids were widened whenever a run selected the largest depth in the grid (AdaBoost: 4--5 added; "
                 "gradient boosting: 7, then 9 added); selection remained CV-only.",
                 size=r"\footnotesize", col_format=r"ll>{\raggedright\arraybackslash}p{7cm}")


# =====================================================================
# (b) single decision tree
# =====================================================================
def category_codes(pre):
    """For each categorical column: ordinal code -> list of category labels."""
    enc = pre.named_transformers_["cat"].named_steps["ordinal"]
    base = [cats[0] for cats in enc.categories_]
    out = {}
    for i, col in enumerate(C.CATEGORICAL_FEATURES):
        cats = list(enc.categories_[i])
        arr = np.array([base] * len(cats), dtype=object)
        arr[:, i] = cats
        codes = enc.transform(arr)[:, i]
        mapping: dict = {}
        for cat, code in zip(cats, codes):
            mapping.setdefault(int(code), []).append(str(cat))
        out[col] = mapping
    return out


def render_conditions(conds, codes):
    """Merge the split conditions of one root-to-leaf path into readable text."""
    num, cat = {}, {}
    for f, op, thr in conds:
        if f in codes:
            allowed = cat.get(f, set(codes[f]))
            cat[f] = {c for c in allowed if (c <= thr if op == "<=" else c > thr)}
        else:
            lo, hi = num.get(f, (-np.inf, np.inf))
            num[f] = (lo, min(hi, thr)) if op == "<=" else (max(lo, thr), hi)
    parts = []
    for f, (lo, hi) in num.items():
        if lo == -np.inf:
            parts.append(f"{f} <= {hi:.1f}")
        elif hi == np.inf:
            parts.append(f"{f} > {lo:.1f}")
        else:
            parts.append(f"{lo:.1f} < {f} <= {hi:.1f}")
    for f, allowed in cat.items():
        def names(code_set):
            labels = []
            for c in sorted(code_set):
                labs = codes[f][c]
                labels.append(labs[0] if len(labs) == 1 else f"{len(labs)} rare levels")
            return labels if len(labels) <= 4 else labels[:4] + [f"+{len(labels) - 4} more"]
        excluded = set(codes[f]) - allowed
        if len(allowed) <= len(excluded):
            parts.append(f"{f} in {{{', '.join(names(allowed))}}}")
        else:
            parts.append(f"{f} not in {{{', '.join(names(excluded))}}}")
    return "; ".join(parts)


def leaf_paths(pipe):
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    names = list(pre.get_feature_names_out())
    codes = category_codes(pre)
    t = clf.tree_
    rows = []

    def walk(node, conds):
        if t.children_left[node] == -1:
            v = t.value[node][0]
            p = v[1] / v.sum()
            rows.append({"Leaf": len(rows) + 1, "Path (conditions)": render_conditions(conds, codes),
                         "Training rows": int(t.n_node_samples[node]), "P(cancelled)": p,
                         "Prediction": "cancelled" if p >= 0.5 else "not cancelled"})
            return
        f, thr = names[t.feature[node]], t.threshold[node]
        walk(t.children_left[node], conds + [(f, "<=", thr)])
        walk(t.children_right[node], conds + [(f, ">", thr)])

    walk(0, [])
    return pd.DataFrame(rows)


def part_b(X, y, Xv, yv):
    log("(b) single decision tree")

    def run():
        gs = GridSearchCV(M.make("Tree"), TREE_GRID, scoring="f1_macro", cv=cv(), n_jobs=8,
                          return_train_score=True, refit=False)
        gs.fit(X, y)
        return pd.DataFrame(gs.cv_results_)

    res = U.cached("q4_tree_grid", f"{TREE_GRID}|{len(X)}", run)
    for k in ["criterion", "max_depth", "min_samples_leaf", "ccp_alpha"]:
        res[k] = param_column(res, f"clf__{k}")
        res[k + "_s"] = res[k].map(str)
    best_idx = res["mean_test_score"].idxmax()
    best_params = res.loc[best_idx, "params"]

    rows = []
    for crit, g in res.groupby("criterion"):
        r = g.loc[g["mean_test_score"].idxmax()]
        fitted = M.make("Tree", params=r["params"]).fit(X, y).named_steps["clf"]
        rows.append({"Criterion": crit, "max_depth": depth_label(r["max_depth"]),
                     "min leaf": r["min_samples_leaf"], "ccp_alpha": r["ccp_alpha"],
                     "CV F1": r["mean_test_score"], "sd": r["std_test_score"],
                     "Train F1": r["mean_train_score"], "Leaves": fitted.get_n_leaves(),
                     "Depth": fitted.get_depth()})
    crit_tab = pd.DataFrame(rows)
    U.save_table(crit_tab, "q4_tree_criteria",
                 f"Best decision tree per split criterion over {len(res)} configurations (5-fold CV on the "
                 "training partition). Leaves and depth: tree refitted on the training partition. "
                 "Entropy and log loss are the same criterion in scikit-learn. F1: Macro-F1; min leaf: "
                 "min\\_samples\\_leaf; Train: mean score on the fitting folds.",
                 float_fmt={"ccp_alpha": "{:g}", "CV F1": "{:.4f}", "sd": "{:.4f}", "Train F1": "{:.4f}"},
                 size=r"\footnotesize", col_format="lrrrrrrrr")
    SUMMARY["tree_criteria"] = crit_tab.to_dict(orient="records")

    # tuning curves: vary one control, hold the others at the best values of that criterion
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0), sharey=True)
    controls = [("max_depth", [3, 5, 8, 12, 16, 20, None]), ("min_samples_leaf", [1, 5, 20, 50, 100]),
                ("ccp_alpha", [0.0, 1e-4, 3e-4, 1e-3])]
    for ax, (ctrl, values) in zip(axes, controls):
        for crit, col in [("gini", "#ef8636"), ("entropy", "#3b75af")]:
            g = res[res["criterion"] == crit]
            b = g.loc[g["mean_test_score"].idxmax()]
            others = [c for c, _ in controls if c != ctrl]
            sel = g
            for o in others:
                sel = sel[sel[o + "_s"] == str(b[o])]
            sel = sel.set_index(ctrl + "_s")
            xs = [str(v) for v in values]
            ax.plot(range(len(xs)), sel.loc[xs, "mean_test_score"], "o-", ms=3, color=col, label=f"{crit} (CV)")
            ax.plot(range(len(xs)), sel.loc[xs, "mean_train_score"], "--", color=col, alpha=0.6,
                    label=f"{crit} (train)")
            ax.set_xticks(range(len(xs)), [x if ctrl != "ccp_alpha" else f"{float(x):g}" for x in xs])
        ax.set_xlabel(ctrl)
    axes[0].set_ylabel("Macro-F1")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    U.save_fig(fig, "q4_tree_tuning")

    # a small tree for interpretation
    small = M.make("Tree", params={"clf__criterion": best_params["clf__criterion"],
                                   "clf__max_depth": SMALL_TREE_DEPTH}).fit(X, y)
    small_f1 = macro_f1(yv, small.predict(Xv))
    names = list(small.named_steps["pre"].get_feature_names_out())
    fig, ax = plt.subplots(figsize=(14, 5.2))
    plot_tree(small.named_steps["clf"], feature_names=names, class_names=["not canc.", "canc."],
              filled=True, rounded=True, proportion=True, impurity=False, fontsize=7, ax=ax)
    U.save_fig(fig, "q4_small_tree")
    paths = leaf_paths(small)
    U.save_table(paths, "q4_tree_paths",
                 f"All root-to-leaf paths of the depth-{SMALL_TREE_DEPTH} tree "
                 f"({best_params['clf__criterion']}) fitted on the training partition; categorical splits "
                 f"are translated from ordinal codes back to levels. Validation Macro-F1 of this small tree: "
                 f"{small_f1:.3f}.", float_fmt={"P(cancelled)": "{:.3f}"}, size=r"\footnotesize",
                 col_format=r"r>{\raggedright\arraybackslash}p{8.4cm}rrl")
    SUMMARY["small_tree_val_f1"] = small_f1
    rec = {"model": "Tree", "representation": "ordinal", "params": best_params,
           "cv_f1": res.loc[best_idx, "mean_test_score"], "cv_f1_sd": res.loc[best_idx, "std_test_score"],
           "folds_f1": [res.loc[best_idx, f"split{k}_test_score"] for k in range(C.CV_FOLDS)]}
    return rec


# =====================================================================
# (c) random forest
# =====================================================================
def tree_probs(forest, Z):
    return np.array([t.predict_proba(Z)[:, 1] for t in forest.estimators_])


def part_c(X, y, Xv, yv):
    log("(c) random forest")

    def run():
        gs = GridSearchCV(M.make("RandomForest"), RF_GRID, scoring="f1_macro", cv=cv(), n_jobs=1,
                          return_train_score=True, refit=False)
        gs.fit(X, y)
        return pd.DataFrame(gs.cv_results_)

    res = U.cached("q4_rf_grid", f"{RF_GRID}|{len(X)}", run)
    res["max_depth"] = param_column(res, "clf__max_depth")
    res["max_features"] = param_column(res, "clf__max_features")
    best_idx = res["mean_test_score"].idxmax()
    best_params = res.loc[best_idx, "params"]
    grid_tab = pd.DataFrame({"max_depth": res["max_depth"].map(depth_label),
                             "max_features": res["max_features"].astype(str),
                             "CV Macro-F1": res["mean_test_score"], "sd": res["std_test_score"],
                             "Train Macro-F1": res["mean_train_score"],
                             "Train - CV": res["mean_train_score"] - res["mean_test_score"],
                             "Fit (s)": res["mean_fit_time"]})
    U.save_table(grid_tab, "q4_rf_grid",
                 "Random forest (200 trees) over maximum depth and features per split (5-fold CV, training "
                 "partition). Train: mean Macro-F1 on the fitting folds; max\\_features=1.0 is plain bagging.",
                 float_fmt={"CV Macro-F1": "{:.4f}", "sd": "{:.4f}", "Train Macro-F1": "{:.4f}",
                            "Train - CV": "{:.4f}", "Fit (s)": "{:.1f}"},
                 size=r"\footnotesize", col_format="llrrrrr")

    sub = np.random.default_rng(C.SEED).choice(len(X), TRAIN_SUB, replace=False)

    def ntrees_curve():
        rf = M.make("RandomForest", params={**best_params, "clf__n_estimators": RF_TREES_CURVE}).fit(X, y)
        pre, forest = rf.named_steps["pre"], rf.named_steps["clf"]
        pv, pt = tree_probs(forest, pre.transform(Xv)), tree_probs(forest, pre.transform(X.iloc[sub]))
        ks = [1, 2, 5, 10, 20, 50, 100, 200, 300, 400, 500]
        cum_v, cum_t = np.cumsum(pv, 0), np.cumsum(pt, 0)
        val = [macro_f1(yv, (cum_v[k - 1] / k >= 0.5).astype(int)) for k in ks]
        trn = [macro_f1(y[sub], (cum_t[k - 1] / k >= 0.5).astype(int)) for k in ks]
        return ks, val, trn

    ks, val_curve, trn_curve = U.cached("q4_rf_ntrees", f"{best_params}|{RF_TREES_CURVE}", ntrees_curve)

    def correlation_study():
        rows = []
        for mf in CORR_MAX_FEATURES:
            t0 = time.time()
            rf = M.make("RandomForest", params={**best_params, "clf__max_features": mf}).fit(X, y)
            fit_s = time.time() - t0
            pre, forest = rf.named_steps["pre"], rf.named_steps["clf"]
            pv = tree_probs(forest, pre.transform(Xv))
            corr = np.corrcoef(pv)
            off = corr[~np.eye(len(corr), dtype=bool)]
            single = [macro_f1(yv, (p >= 0.5).astype(int)) for p in pv]
            rows.append({"max_features": str(mf),
                         "Features per split": int(forest.estimators_[0].max_features_),
                         "Mean tree correlation": float(np.nanmean(off)),
                         "Mean single-tree Macro-F1": float(np.mean(single)),
                         "Mean across-tree variance": float(pv.var(0).mean()),
                         "Forest Macro-F1": macro_f1(yv, rf.predict(Xv)), "Fit (s)": fit_s})
        return pd.DataFrame(rows)

    corr_tab = U.cached("q4_rf_correlation", f"{best_params}|{CORR_MAX_FEATURES}", correlation_study)
    U.save_table(corr_tab, "q4_rf_correlation",
                 "Random forests (200 trees, best max\\_depth) that differ only in the number of features "
                 "considered per split, evaluated on the validation partition: mean pairwise correlation of "
                 "the trees' predicted probabilities, mean Macro-F1 of the individual trees, mean variance of "
                 "the tree predictions per booking, and Macro-F1 of the whole forest. 1.0 = bagging only.",
                 float_fmt={"Mean tree correlation": "{:.3f}", "Mean single-tree Macro-F1": "{:.4f}",
                            "Mean across-tree variance": "{:.4f}", "Forest Macro-F1": "{:.4f}",
                            "Fit (s)": "{:.1f}"},
                 size=r"\footnotesize\setlength{\tabcolsep}{4pt}",
                 col_format=r"lr>{\raggedleft\arraybackslash}p{1.8cm}>{\raggedleft\arraybackslash}p{1.9cm}"
                            r">{\raggedleft\arraybackslash}p{1.9cm}rr")
    SUMMARY["rf_correlation"] = corr_tab.to_dict(orient="records")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1))
    ax = axes[0]
    mf_order = ["sqrt", "0.33", "0.66", "1.0"]
    for d, col in zip([10, 20, None], ["#9ecae1", "#4292c6", "#08519c"]):
        g = grid_tab[grid_tab["max_depth"] == depth_label(d)].set_index("max_features").loc[mf_order]
        ax.plot(mf_order, g["CV Macro-F1"], "o-", ms=3, color=col, label=f"depth {depth_label(d)} (CV)")
        ax.plot(mf_order, g["Train Macro-F1"], "--", color=col, alpha=0.7, label=f"depth {depth_label(d)} (train)")
    ax.set_xlabel("max_features"); ax.set_ylabel("Macro-F1")
    ax.set_title("Depth and features per split", fontsize=9)
    ax.legend(fontsize=6, frameon=False, ncol=2)
    ax = axes[1]
    ax.plot(ks, val_curve, "o-", ms=3, color="#519e3e", label="validation partition")
    ax.plot(ks, trn_curve, "o--", ms=3, color="#3b75af", label=f"training rows ({TRAIN_SUB:,} sample)")
    ax.set_xscale("log"); ax.set_xlabel("number of trees"); ax.set_ylabel("Macro-F1")
    ax.set_title("Number of trees (best depth/features)", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    ax = axes[2]
    x = range(len(corr_tab))
    ax.plot(x, corr_tab["Mean tree correlation"], "o-", color="#a33b3b", label="mean tree correlation")
    ax.plot(x, corr_tab["Mean single-tree Macro-F1"], "s--", color="grey", label="single-tree Macro-F1")
    ax.plot(x, corr_tab["Forest Macro-F1"], "^-", color="#519e3e", label="forest Macro-F1")
    ax.set_xticks(list(x), [f"{m}\n({n})" for m, n in zip(corr_tab["max_features"], corr_tab["Features per split"])])
    ax.set_xlabel("max_features (features per split)")
    ax.set_title("Randomisation vs tree correlation (validation)", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    U.save_fig(fig, "q4_rf_behaviour")

    return {"model": "RandomForest", "representation": "ordinal", "params": best_params,
            "cv_f1": res.loc[best_idx, "mean_test_score"], "cv_f1_sd": res.loc[best_idx, "std_test_score"],
            "folds_f1": [res.loc[best_idx, f"split{k}_test_score"] for k in range(C.CV_FOLDS)]}


# =====================================================================
# (d) boosting: every number of rounds evaluated with staged predictions
# =====================================================================
def boost_params(kind, depth, lr, n=N_MAX):
    p = {"clf__learning_rate": lr, "clf__n_estimators": n}
    p["clf__estimator__max_depth" if kind == "AdaBoost" else "clf__max_depth"] = depth
    return p


def staged_task(kind, depth, lr, fold, fit_idx, ev_idx, X, y, train_sub=None):
    """Fit one boosting configuration on one fold and score every prefix of rounds
    on the held-out fold (and optionally on a random sample of the fitting rows)."""
    est = M.make(kind, params=boost_params(kind, depth, lr)).fit(X.iloc[fit_idx], y[fit_idx])
    pre, clf = est.named_steps["pre"], est.named_steps["clf"]
    pad = lambda a: np.array(a + [a[-1]] * (N_MAX - len(a)))       # AdaBoost may stop early
    ev = [macro_f1(y[ev_idx], p) for p in clf.staged_predict(pre.transform(X.iloc[ev_idx]))]
    tr = None
    if train_sub is not None:
        tr = pad([macro_f1(y[train_sub], p) for p in clf.staged_predict(pre.transform(X.iloc[train_sub]))])
    return fold, pad(ev), tr


def staged_key(kind, depth, lr, n_rows, with_train):
    return f"{kind}|{depth}|{lr}|{N_MAX}|{n_rows}|train={with_train}"


def staged_cv(kind, depth, lr, X, y, folds, with_train=False):
    """(folds x N_MAX) CV Macro-F1 for one configuration, cached per configuration.
    With with_train, also the training-score curve on a random 5,000-row sample of
    each fitting fold."""
    def run():
        rng = np.random.default_rng(C.SEED)
        subs = ([np.sort(rng.choice(f, TRAIN_SUB // 2, replace=False)) for f, _ in folds]
                if with_train else [None] * len(folds))
        res = Parallel(n_jobs=5)(delayed(staged_task)(kind, depth, lr, k, f, e, X, y, s)
                                 for k, ((f, e), s) in enumerate(zip(folds, subs)))
        res = sorted(res, key=lambda r: r[0])
        ev = np.array([r[1] for r in res])
        tr = np.array([r[2] for r in res]) if with_train else None
        return ev, tr
    name = f"q4_staged_{kind}_d{depth}_lr{lr}" + ("_train" if with_train else "")
    return U.cached(name, staged_key(kind, depth, lr, len(X), with_train), run)


def part_d(X, y):
    log("(d) boosting")
    folds = list(cv().split(X, y))
    out = {}
    for kind, grid in BOOST_GRIDS.items():
        t0 = time.time()
        curves = {(d, lr): staged_cv(kind, d, lr, X, y, folds)[0]
                  for d in grid["depth"] for lr in grid["learning_rate"]}
        rows, best = [], None
        for (d, lr), ev in curves.items():
            m = ev.mean(0)
            n_best = int(m.argmax()) + 1
            row = {"Model": kind, "max_depth": d, "learning_rate": lr, "Best n_estimators": n_best,
                   "CV Macro-F1 at best n": m[n_best - 1], "sd": ev[:, n_best - 1].std(),
                   f"CV Macro-F1 at n={N_MAX}": m[-1], "Train Macro-F1 at best n": np.nan}
            rows.append(row)
            if best is None or row["CV Macro-F1 at best n"] > best["row"]["CV Macro-F1 at best n"]:
                best = {"row": row, "folds": list(ev[:, n_best - 1])}
        bd, blr = best["row"]["max_depth"], best["row"]["learning_rate"]
        _, train_curve = staged_cv(kind, bd, blr, X, y, folds, with_train=True)
        best["row"]["Train Macro-F1 at best n"] = train_curve.mean(0)[best["row"]["Best n_estimators"] - 1]
        tab = pd.DataFrame(rows)
        out[kind] = {"table": tab, "curves": curves, "best": best, "train_curve": train_curve}
        log(f"    {kind:<10s} {len(curves)} combos  best depth={bd} lr={blr} "
            f"n={best['row']['Best n_estimators']} CV {best['row']['CV Macro-F1 at best n']:.4f}  "
            f"({time.time() - t0:.1f}s)")

    tab = pd.concat([o["table"] for o in out.values()], ignore_index=True)
    U.save_table(tab, "q4_boosting_grid",
                 f"Boosting grids. Each configuration is fitted once per CV fold with {N_MAX} rounds and "
                 "evaluated after every round (staged predictions); Best n is the round with the highest mean "
                 "CV Macro-F1. Train (selected configuration only): mean Macro-F1 on a random sample of "
                 "5,000 rows of each fitting fold.",
                 float_fmt={"learning_rate": "{:g}", "CV Macro-F1 at best n": "{:.4f}", "sd": "{:.4f}",
                            f"CV Macro-F1 at n={N_MAX}": "{:.4f}", "Train Macro-F1 at best n": "{:.4f}"},
                 size=r"\footnotesize\setlength{\tabcolsep}{4pt}",
                 col_format=r"lrrr>{\raggedleft\arraybackslash}p{1.6cm}r>{\raggedleft\arraybackslash}p{1.6cm}"
                            r">{\raggedleft\arraybackslash}p{1.6cm}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True)
    n = np.arange(1, N_MAX + 1)
    for ax, (kind, o) in zip(axes, out.items()):
        bd, blr = o["best"]["row"]["max_depth"], o["best"]["row"]["learning_rate"]
        lrs = BOOST_GRIDS[kind]["learning_rate"]
        cols = dict(zip(lrs, ["#9ecae1", "#4292c6", "#08519c"]))
        for lr in lrs:
            ax.plot(n, o["curves"][(bd, lr)].mean(0), color=cols[lr], lw=1.3, label=f"lr={lr:g} (CV)")
            if lr == blr:
                ax.plot(n, o["train_curve"].mean(0), "--", color=cols[lr], lw=1, label=f"lr={lr:g} (train)")
        nb = o["best"]["row"]["Best n_estimators"]
        ax.axvline(nb, color="black", ls=":", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("number of boosting rounds (n_estimators)")
        ax.set_title(f"{kind} (base-tree depth {bd})", fontsize=9)
        ax.legend(fontsize=7, frameon=False)
    axes[0].set_ylabel("Macro-F1")
    fig.tight_layout()
    U.save_fig(fig, "q4_boosting_curves")

    recs = {}
    for kind, o in out.items():
        r = o["best"]["row"]
        recs[kind] = {"model": kind, "representation": "ordinal",
                      "params": boost_params(kind, r["max_depth"], r["learning_rate"], r["Best n_estimators"]),
                      "cv_f1": r["CV Macro-F1 at best n"], "cv_f1_sd": r["sd"], "folds_f1": o["best"]["folds"]}
    SUMMARY["boosting_best"] = {k: v["params"] for k, v in recs.items()}
    return recs


# =====================================================================
# (e) comparison, timing and importance
# =====================================================================
def grouped_permutation(est, Xv, yv, cols, rng, repeats=N_REPEATS):
    base = macro_f1(yv, est.predict(Xv))
    drops = []
    for _ in range(repeats):
        perm = rng.permutation(len(Xv))
        Xp = Xv.copy()
        for c in cols:
            Xp[c] = Xv[c].to_numpy()[perm]
        drops.append(base - macro_f1(yv, est.predict(Xp)))
    return float(np.mean(drops))


def part_e(records, X, y, Xv, yv, va):
    log("(e) comparison and importance")
    rows, fitted, preds = [], {}, {"row_id": va["row_id"].to_numpy(), "y": yv}
    for rec in records:
        est = M.make_from_record(rec)
        t0 = time.perf_counter(); est.fit(X, y); fit_s = time.perf_counter() - t0
        t0 = time.perf_counter(); proba = est.predict_proba(Xv)[:, 1]; pred_s = time.perf_counter() - t0
        pred = (proba >= 0.5).astype(int)
        name = rec["model"]
        fitted[name] = est
        preds[f"{name}_proba"], preds[f"{name}_pred"] = proba, pred
        rec.update({"fit_seconds": fit_s, "predict_seconds": pred_s,
                    "val": {"Accuracy": accuracy_score(yv, pred), "Macro-F1": macro_f1(yv, pred),
                            "ROC-AUC": roc_auc_score(yv, proba), "PR-AUC (AP)": average_precision_score(yv, proba)}})
        rows.append({"Model": name + (" (Q2 ref.)" if name == "LogReg" else ""),
                     "CV F1": rec["cv_f1"], "CV sd": rec["cv_f1_sd"],
                     "Val F1": rec["val"]["Macro-F1"], "Val Acc.": rec["val"]["Accuracy"],
                     "Val AUC": rec["val"]["ROC-AUC"], "Fit (s)": fit_s,
                     "Predict (ms/1k)": 1000 * pred_s / len(Xv) * 1000})
        log(f"    {name:<12s} CV {rec['cv_f1']:.4f}  val {rec['val']['Macro-F1']:.4f}  fit {fit_s:.2f}s  "
            f"predict {pred_s:.3f}s")
    comp = pd.DataFrame(rows)
    U.save_table(comp, "q4_comparison",
                 "Tree models and the strongest non-tree model from Question 2 (logistic regression) at their "
                 "CV-selected configurations: CV on the training partition, then refitted on the training "
                 f"partition and scored on the validation partition ({len(Xv):,} rows). Times on the machine in "
                 "Section 4; the random forest uses 8 threads, the other models one. F1: Macro-F1; AUC: "
                 "ROC-AUC; Predict: milliseconds per 1,000 validation rows.",
                 float_fmt={"CV F1": "{:.4f}", "CV sd": "{:.4f}", "Val F1": "{:.4f}", "Val Acc.": "{:.4f}",
                            "Val AUC": "{:.4f}", "Fit (s)": "{:.2f}", "Predict (ms/1k)": "{:.2f}"},
                 size=r"\footnotesize\setlength{\tabcolsep}{4pt}", col_format="lrrrrrrr")
    SUMMARY["comparison"] = comp.to_dict(orient="records")
    pd.DataFrame(preds).to_csv(C.RESULTS / "predictions" / "q4_val_predictions.csv", index=False)

    # built-in (impurity / boosting-weighted) vs permutation importance on validation
    tree_models = ["Tree", "RandomForest", "AdaBoost", "GradBoost"]

    def importances():
        out = {}
        for name in tree_models:
            est = fitted[name]
            builtin = pd.Series(est.named_steps["clf"].feature_importances_,
                                index=est.named_steps["pre"].get_feature_names_out())
            pi = permutation_importance(est, Xv, yv, scoring="f1_macro", n_repeats=N_REPEATS,
                                        random_state=C.SEED, n_jobs=1 if name == "RandomForest" else 5)
            out[name] = (builtin.reindex(C.FEATURES), pd.Series(pi.importances_mean, index=Xv.columns),
                         pd.Series(pi.importances_std, index=Xv.columns))
        return out

    imp = U.cached("q4_importance", json.dumps([r["params"] for r in records], default=str), importances)
    tab = pd.DataFrame({"Feature": C.FEATURES})
    for name in tree_models:
        short = {"RandomForest": "RF", "GradBoost": "GB", "AdaBoost": "Ada", "Tree": "Tree"}[name]
        tab[f"{short} imp."] = imp[name][0].to_numpy()
        tab[f"{short} perm."] = imp[name][1].reindex(C.FEATURES).to_numpy()
    tab = tab.sort_values("RF perm.", ascending=False)
    U.save_table(tab, "q4_importance",
                 "Built-in importance (impurity decrease; boosting-weighted for AdaBoost and gradient boosting; "
                 f"sums to 1) and permutation importance (mean drop in validation Macro-F1 over {N_REPEATS} "
                 "shuffles) for every feature. imp.: built-in; perm.: permutation. Sorted by random-forest "
                 "permutation importance.",
                 float_fmt="{:.3f}", size=r"\scriptsize\setlength{\tabcolsep}{4pt}", col_format="lrrrrrrrr")
    SUMMARY["importance_top_rf_perm"] = list(tab["Feature"].head(8))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, name in zip(axes, ["RandomForest", "GradBoost"]):
        b, p, ps = imp[name]
        order = p.sort_values(ascending=False).index[:15][::-1]
        yy = np.arange(len(order))
        ax.barh(yy + 0.2, (b / b.max()).reindex(order), 0.4, color="#bdbdbd", label="built-in (relative)")
        ax.barh(yy - 0.2, (p / p.max()).reindex(order), 0.4, xerr=(ps / p.max()).reindex(order),
                color=COLORS[name], label="permutation on validation (relative)")
        ax.set_yticks(yy, order, fontsize=7)
        ax.set_xlabel("importance relative to the most important feature")
        ax.set_title(name, fontsize=9)
        ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    U.save_fig(fig, "q4_importance")

    # when importance misleads (1): pure-noise features
    best_rf = next(r for r in records if r["model"] == "RandomForest")

    def noise_check():
        rng = np.random.default_rng(C.SEED)
        noise_cols = ["noise_continuous", "noise_id_1000_levels"]
        def add_noise(df):
            df = df.copy()
            df["noise_continuous"] = rng.uniform(size=len(df))
            df["noise_id_1000_levels"] = rng.integers(0, 1000, size=len(df)).astype(float)
            return df
        Xn, Xvn = add_noise(X), add_noise(Xv)
        pre = ColumnTransformer([
            ("num", SimpleImputer(strategy="median"), C.NUMERIC_FEATURES + noise_cols),
            ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                              ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                                         min_frequency=C.MIN_CAT_FREQ))]),
             C.CATEGORICAL_FEATURES)], verbose_feature_names_out=False)
        rf = Pipeline([("pre", pre), ("clf", M.make_from_record(best_rf).named_steps["clf"])]).fit(Xn, y)
        b = pd.Series(rf.named_steps["clf"].feature_importances_, index=pre.get_feature_names_out())
        pi = permutation_importance(rf, Xvn, yv, scoring="f1_macro", n_repeats=N_REPEATS, random_state=C.SEED)
        p = pd.Series(pi.importances_mean, index=Xvn.columns)
        return b, p

    b, p = U.cached("q4_noise_importance", json.dumps(best_rf["params"], default=str), noise_check)
    b_rank, p_rank = b.rank(ascending=False).astype(int), p.rank(ascending=False).astype(int)
    show = list(p.sort_values(ascending=False).index[:3]) + ["noise_continuous", "noise_id_1000_levels"]
    noise_tab = pd.DataFrame({"Feature": show, "Built-in importance": b.reindex(show).to_numpy(),
                              "Built-in rank": b_rank.reindex(show).to_numpy(),
                              "Permutation importance": p.reindex(show).to_numpy(),
                              "Permutation rank": p_rank.reindex(show).to_numpy()})
    U.save_table(noise_tab, "q4_noise_importance",
                 f"Random forest (best configuration) refitted with two added pure-noise columns: a continuous "
                 f"uniform variable and a random integer with 1,000 levels. Ranks among {len(b)} features; the "
                 "three most important real features are shown for reference.",
                 float_fmt={"Built-in importance": "{:.4f}", "Permutation importance": "{:.4f}"},
                 size=r"\footnotesize", col_format="lrrrr")
    SUMMARY["noise_importance"] = noise_tab.to_dict(orient="records")

    # when importance misleads (2): correlated features share (and hide) importance
    rng = np.random.default_rng(C.SEED)
    rf = fitted["RandomForest"]
    p_rf = imp["RandomForest"][1]
    rows = []
    for group in CORRELATED_GROUPS:
        joint = grouped_permutation(rf, Xv, yv, list(group), rng)
        rows.append({"Features": " + ".join(group),
                     "Individual importances": ", ".join(f"{p_rf[c]:.4f}" for c in group),
                     "Sum of individual": float(sum(p_rf[c] for c in group)),
                     "Joint (permuted together)": joint})
    grp = pd.DataFrame(rows)
    U.save_table(grp, "q4_grouped_permutation",
                 "Random forest: permutation importance (drop in validation Macro-F1) of related features "
                 f"permuted one at a time and together (same shuffle for the whole group; {N_REPEATS} repeats).",
                 float_fmt="{:.4f}", size=r"\footnotesize",
                 col_format=r">{\raggedright\arraybackslash}p{5.5cm}lrr")
    SUMMARY["grouped_permutation"] = grp.to_dict(orient="records")


def main():
    t0 = time.time()
    df = data.load_dataset()
    tr, va = df[df["partition"] == "train"], df[df["partition"] == "val"]
    X, y = tr[C.FEATURES], tr[C.TARGET].to_numpy()
    Xv, yv = va[C.FEATURES], va[C.TARGET].to_numpy()
    log(f"train {len(tr)}  val {len(va)}  (test not used)")

    q2 = json.loads((C.RESULTS / "q2_best_configs.json").read_text())
    ref = max((r for r in q2 if r["model"] != "Dummy"), key=lambda r: r["cv_f1"])
    ref = {k: ref[k] for k in ["model", "representation", "params", "cv_f1", "cv_f1_sd", "folds_f1"]}
    log(f"(a) reference from Q2: {ref['model']} (CV {ref['cv_f1']:.4f})")

    search_space_table()
    tree_rec = part_b(X, y, Xv, yv)
    rf_rec = part_c(X, y, Xv, yv)
    boost = part_d(X, y)
    records = [ref, tree_rec, rf_rec, boost["AdaBoost"], boost["GradBoost"]]
    part_e(records, X, y, Xv, yv, va)

    (C.RESULTS / "q4_best_configs.json").write_text(json.dumps(records, indent=2, default=float))
    SUMMARY["best"] = records
    SUMMARY["runtime_seconds"] = round(time.time() - t0, 1)
    U.save_json(SUMMARY, "q4_summary")
    log(f"done in {SUMMARY['runtime_seconds']}s")


if __name__ == "__main__":
    main()
