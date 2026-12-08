"""Question 3 - numerical regression on the UCI Superconductivity data
(Hamidieh, 2018): predict a material's critical temperature (K) from 81
composition-derived features.

Run from the project root:
    .venv/bin/python -m src.q3_regression                 # development (no test data)
    .venv/bin/python -m src.q3_regression --final-test    # once, after everything is frozen

Partitioning: many rows are repeated measurements of the same material, and
different formulas can share an identical feature vector. Rows are therefore
grouped by identical feature vector and split by group (60/20/20), and every
cross-validation uses GroupKFold, so the same material never appears on both
sides of a split.
"""
from __future__ import annotations

import sys
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Lasso, LinearRegression, Ridge, lasso_path
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import (GridSearchCV, GroupKFold, GroupShuffleSplit, KFold,
                                     cross_validate, learning_curve, validation_curve)
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from . import config as C
from . import data
from . import utils as U

warnings.filterwarnings("ignore", category=ConvergenceWarning)

T = C.SC_TARGET
SUMMARY: dict = {}
SCORING = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}
MODEL_ORDER = ["Dummy", "OLS", "Ridge", "Lasso", "Tree", "Forest"]
COLORS = {"Dummy": "#9e9e9e", "OLS": "#3b75af", "Ridge": "#5aa0d8", "Lasso": "#7a4fa0",
          "Tree": "#ef8636", "Forest": "#519e3e"}
RIDGE_ALPHAS = np.logspace(-3, 4, 29)
LASSO_ALPHAS = np.logspace(-3, 1, 17)
POLY_K = 10                      # features kept before polynomial expansion
POLY_DEGREES = [1, 2, 3, 4, 5]
TREE_DEPTHS = list(range(1, 26))


def log(msg):
    print(f"[Q3] {msg}", flush=True)


def gkf():
    return GroupKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.SEED)


def linear(est):
    return Pipeline([("scale", StandardScaler()), ("reg", est)])


def search_spaces():
    return {
        "Dummy": (DummyRegressor(strategy="mean"), {}),
        "OLS": (linear(LinearRegression()), {}),
        "Ridge": (linear(Ridge()), {"reg__alpha": list(RIDGE_ALPHAS)}),
        "Lasso": (linear(Lasso(max_iter=20000)), {"reg__alpha": list(LASSO_ALPHAS)}),
        "Tree": (DecisionTreeRegressor(random_state=C.SEED),
                 {"max_depth": [4, 6, 8, 10, 12, 15, 20, None], "min_samples_leaf": [1, 5, 10, 20]}),
        "Forest": (RandomForestRegressor(n_estimators=200, n_jobs=8, random_state=C.SEED),
                   {"max_features": [0.1, 0.2, 0.33, 0.66], "min_samples_leaf": [1, 3]}),
    }


# =====================================================================
# data and partitions
# =====================================================================
def load():
    for name, digest in C.SC_SHA256.items():
        if data.sha256(C.SC_DIR / name) != digest:
            raise RuntimeError(f"Checksum mismatch for {name}")
    tr = pd.read_csv(C.SC_DIR / "train.csv")
    um = pd.read_csv(C.SC_DIR / "unique_m.csv")
    assert len(tr) == len(um) and np.allclose(tr[T], um[T]), "train.csv and unique_m.csv are not aligned"
    feats = [c for c in tr.columns if c != T]
    df = tr.copy()
    df["row_id"] = np.arange(len(df))
    df["material"] = um["material"]
    df["group"] = data.duplicate_key(df, feats)          # identical feature vector
    # composition flags, used ONLY to analyse residuals (never as model inputs)
    cu_o = (um["Cu"] > 0) & (um["O"] > 0)
    df["family"] = np.select([cu_o, um["Fe"] > 0], ["Cu-O", "Fe"], "other")   # Cu-O: cuprate-like
    return df, feats


def get_split(df):
    if C.SC_SPLIT_FILE.exists():
        saved = pd.read_csv(C.SC_SPLIT_FILE)
        part = df["row_id"].map(dict(zip(saved["row_id"], saved["partition"])))
        if part.isna().any():
            raise RuntimeError("Saved Q3 split does not match the data")
        return part
    idx = np.arange(len(df))
    dev, test = next(GroupShuffleSplit(1, test_size=0.20, random_state=C.SEED).split(idx, groups=df["group"]))
    tr, va = next(GroupShuffleSplit(1, test_size=0.25, random_state=C.SEED)
                  .split(dev, groups=df["group"].iloc[dev]))
    part = np.empty(len(df), dtype=object)
    part[dev[tr]], part[dev[va]], part[test] = "train", "val", "test"
    C.SPLITS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"row_id": df["row_id"], "partition": part}).to_csv(C.SC_SPLIT_FILE, index=False)
    return pd.Series(part, index=df.index)


# =====================================================================
# (a) audit
# =====================================================================
def part_a(df, feats):
    log("(a) audit")
    tr = df[df["partition"] == "train"]
    y = tr[T]
    reps = df["material"].value_counts()
    within = df.groupby("material")[T].agg(["size", "std"])
    fv_materials = df.groupby("group")["material"].nunique()
    summary = pd.DataFrame([
        ("Rows", len(df)), ("Features (all numeric)", len(feats)),
        ("Missing values", int(df[feats + [T]].isna().sum().sum())),
        ("Exact duplicate rows (features and target)", int(df[feats + [T]].duplicated().sum())),
        ("Distinct materials (formula strings)", int(df["material"].nunique())),
        ("Rows whose material occurs more than once", int(reps[reps > 1].sum())),
        ("Largest number of rows for one material", int(reps.max())),
        ("Distinct feature vectors (= split groups)", int(df["group"].nunique())),
        ("Feature vectors shared by different formulas", int((fv_materials > 1).sum())),
        ("Median Tc SD within a repeated material (K)", round(float(within.loc[within["size"] > 1, "std"].median()), 2)),
        ("Max Tc SD within a repeated material (K)", round(float(within.loc[within["size"] > 1, "std"].max()), 2)),
    ], columns=["Quantity", "Value"])
    summary["Value"] = summary["Value"].map(lambda v: f"{int(v):,}" if float(v).is_integer() else f"{v:.2f}")
    U.save_table(summary, "q3_audit_summary", "Superconductivity data: audit summary (all rows; no "
                 "target-based decision is taken from these numbers).", col_format="lr")
    SUMMARY["audit"] = dict(zip(summary["Quantity"], summary["Value"]))

    # partitions
    rows = []
    for name in ["train", "val", "test"]:
        p = df[df["partition"] == name]
        rows.append({"Partition": name, "Rows": len(p), "Groups": p["group"].nunique(),
                     "Materials": p["material"].nunique(), "Share of rows %": 100 * len(p) / len(df)})
    parts = pd.DataFrame(rows)
    U.save_table(parts, "q3_partitions", f"Group-wise 60/20/20 split (GroupShuffleSplit, seed {C.SEED}); "
                 "groups are identical feature vectors, so no material is shared between partitions.",
                 float_fmt="{:.1f}", col_format="lrrrr")
    SUMMARY["partitions"] = parts.to_dict(orient="records")
    shared = set(df.loc[df.partition == "train", "material"]) & set(df.loc[df.partition != "train", "material"])
    assert not shared, "material leaked across partitions"

    # target distribution (training partition)
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8))
    axes[0].hist(y, bins=60, color="#5aa0d8")
    axes[0].set_xlabel("critical temperature (K)")
    axes[0].set_ylabel("rows")
    axes[1].hist(np.log1p(y), bins=60, color="#7a4fa0")
    axes[1].set_xlabel("log(1 + critical temperature)")
    fig.suptitle("Target distribution (training partition)", fontsize=9)
    fig.tight_layout()
    U.save_fig(fig, "q3_target_distribution")
    q1, q3 = y.quantile([0.25, 0.75])
    fence = q3 + 1.5 * (q3 - q1)
    SUMMARY["target"] = {"mean": y.mean(), "median": y.median(), "sd": y.std(), "skew": float(y.skew()),
                         "min": y.min(), "max": y.max(), "iqr_upper_fence": fence,
                         "rows_above_fence": int((y > fence).sum())}

    # correlations (training partition)
    corr = tr[feats].corr()
    a = corr.abs().to_numpy()
    iu = np.triu_indices_from(a, 1)
    pairs = pd.DataFrame({"Feature A": np.array(feats)[iu[0]], "Feature B": np.array(feats)[iu[1]],
                          "|r|": a[iu]}).sort_values("|r|", ascending=False)
    U.save_table(pairs.head(12), "q3_top_corr_pairs",
                 f"Most correlated predictor pairs (training partition). {int((a[iu] > 0.9).sum())} pairs "
                 f"have |r| > 0.9 and {int((a[iu] > 0.95).sum())} have |r| > 0.95.",
                 float_fmt="{:.4f}", size=r"\footnotesize", col_format="llr")
    try:
        vif = np.diag(np.linalg.inv(corr.to_numpy()))
    except np.linalg.LinAlgError:
        vif = np.diag(np.linalg.pinv(corr.to_numpy()))
    tcorr = tr[feats].corrwith(y)
    tgt = pd.DataFrame({"Feature": tcorr.index, "r with Tc": tcorr.to_numpy(), "VIF": vif})
    tgt = tgt.reindex(tgt["r with Tc"].abs().sort_values(ascending=False).index).head(10)
    U.save_table(tgt, "q3_target_corr", "Predictors most correlated with the target, with their variance "
                 f"inflation factor (training partition). {int((vif > 10).sum())} of {len(feats)} predictors "
                 f"have VIF > 10 and {int((vif > 100).sum())} have VIF > 100.",
                 float_fmt={"r with Tc": "{:.3f}", "VIF": "{:.1f}"}, size=r"\footnotesize", col_format="lrr")
    SUMMARY["collinearity"] = {"pairs_gt_0.9": int((a[iu] > 0.9).sum()), "pairs_gt_0.95": int((a[iu] > 0.95).sum()),
                               "vif_gt_10": int((vif > 10).sum()), "vif_gt_100": int((vif > 100).sum()),
                               "vif_max": float(vif.max())}

    dist = squareform(1 - a, checks=False)
    order = leaves_list(linkage(dist, "average"))
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(a[np.ix_(order, order)], cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("|Pearson r| between the 81 predictors (clustered, training partition)", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    U.save_fig(fig, "q3_correlation_heatmap")

    # outliers (training partition): |z| > 4 using training mean/sd
    z = (tr[feats] - tr[feats].mean()) / tr[feats].std()
    per_feat = (z.abs() > 4).sum().sort_values(ascending=False)
    out = pd.DataFrame({"Feature": per_feat.index[:8], "Rows with |z| > 4": per_feat.to_numpy()[:8]})
    U.save_table(out, "q3_outliers",
                 f"Predictors with the most extreme values (|z| > 4, training partition). In total "
                 f"{int((z.abs() > 4).any(axis=1).sum())} training rows have at least one such value. "
                 f"Rows with Tc above the upper IQR fence ({fence:.1f} K): "
                 f"{SUMMARY['target']['rows_above_fence']}. All rows are kept.", size=r"\footnotesize", col_format="lr")
    SUMMARY["outliers"] = {"rows_any_abs_z_gt_4": int((z.abs() > 4).any(axis=1).sum())}


def group_leak_check(X, y, groups) -> pd.DataFrame:
    """Same model, same data: ordinary KFold vs GroupKFold on the training partition."""
    log("    group vs ordinary folds")
    rf = RandomForestRegressor(n_estimators=100, max_features=0.33, n_jobs=8, random_state=C.SEED)
    rows = []
    for name, cv, g in [("GroupKFold (groups = feature vector)", gkf(), groups),
                        ("ordinary KFold (INVALID here)", KFold(C.CV_FOLDS, shuffle=True, random_state=C.SEED), None)]:
        res = cross_validate(rf, X, y, cv=cv, groups=g, scoring=SCORING)
        rows.append({"Cross-validation": name, "RMSE (K)": -res["test_rmse"].mean(),
                     "sd": res["test_rmse"].std(), "MAE (K)": -res["test_mae"].mean(), "R2": res["test_r2"].mean()})
    return pd.DataFrame(rows)


def save_group_leak(tab):
    U.save_table(tab, "q3_group_leak", "Random forest (100 trees) cross-validated on the training partition "
                 "with grouped and with ordinary folds. Ordinary folds put repeated materials on both sides.",
                 float_fmt="{:.3f}", size=r"\footnotesize", col_format="lrrrr")
    SUMMARY["group_leak"] = tab.to_dict(orient="records")


# =====================================================================
# (b) model fitting and tuning
# =====================================================================
def tune_all(X, y, groups):
    log("(b) tuning")
    results, best = {}, {}
    for name, (est, grid) in search_spaces().items():
        t0 = time.time()
        key = f"{name}|{grid}|{len(X)}|{est}"

        def run():
            gs = GridSearchCV(est, grid or {}, scoring=SCORING, refit=False, cv=gkf(),
                              n_jobs=1 if name == "Forest" else 8, return_train_score=True)
            gs.fit(X, y, groups=groups)
            return pd.DataFrame(gs.cv_results_)

        res = U.cached(f"q3_tune_{name}", key, run)
        results[name] = res
        i = res["mean_test_rmse"].idxmax()        # neg RMSE: max = lowest RMSE
        best[name] = {"params": res.loc[i, "params"], "cv_rmse": -res.loc[i, "mean_test_rmse"],
                      "cv_rmse_sd": res.loc[i, "std_test_rmse"], "cv_mae": -res.loc[i, "mean_test_mae"],
                      "cv_r2": res.loc[i, "mean_test_r2"], "train_rmse": -res.loc[i, "mean_train_rmse"]}
        log(f"    {name:<7s} {len(res):>3d} configs  CV RMSE {best[name]['cv_rmse']:.3f}  "
            f"({time.time() - t0:.1f}s)  {best[name]['params']}")
    return results, best


def make_best(name, best):
    est, _ = search_spaces()[name]
    return est.set_params(**best[name]["params"])


def search_space_table():
    rows = []
    for name, (_, grid) in search_spaces().items():
        if not grid:
            rows.append({"Model": name, "Hyperparameter": "--", "Values": "none (no tuning)"})
        for k, v in grid.items():
            vals = (f"{len(v)} values, log-spaced {min(v):g} to {max(v):g}" if k.endswith("alpha")
                    else ", ".join(str(x) for x in v))
            rows.append({"Model": name, "Hyperparameter": k.split("__")[-1], "Values": vals})
    rows.append({"Model": "Forest", "Hyperparameter": "n_estimators", "Values": "200 (fixed)"})
    U.save_table(pd.DataFrame(rows), "q3_search_space",
                 f"Question 3 search spaces. Selection: lowest mean RMSE over {C.CV_FOLDS}-fold GroupKFold "
                 f"(shuffled, seed {C.SEED}) on the training partition. Linear models standardise inside the pipeline.",
                 size=r"\footnotesize", col_format="ll>{\\raggedright\\arraybackslash}p{7cm}")


# =====================================================================
# (c) under/over-fitting
# =====================================================================
def part_c(X, y, groups, best):
    log("(c) complexity and learning curves")

    def depth_curve():
        tr_s, cv_s = validation_curve(DecisionTreeRegressor(random_state=C.SEED), X, y, param_name="max_depth",
                                      param_range=TREE_DEPTHS, groups=groups, cv=gkf(),
                                      scoring="neg_root_mean_squared_error", n_jobs=8)
        return -tr_s, -cv_s

    def poly_curve():
        pipe = Pipeline([("scale", StandardScaler()), ("select", SelectKBest(f_regression, k=POLY_K)),
                         ("poly", PolynomialFeatures(include_bias=False)), ("scale2", StandardScaler()),
                         ("reg", LinearRegression())])
        tr_s, cv_s = validation_curve(pipe, X, y, param_name="poly__degree", param_range=POLY_DEGREES,
                                      groups=groups, cv=gkf(), scoring="neg_root_mean_squared_error", n_jobs=5)
        return -tr_s, -cv_s

    def learning(name):
        sizes, tr_s, cv_s = learning_curve(make_best(name, best), X, y, groups=groups, cv=gkf(),
                                           train_sizes=np.linspace(0.1, 1.0, 6),
                                           scoring="neg_root_mean_squared_error",
                                           n_jobs=1 if name == "Forest" else 5, shuffle=True,
                                           random_state=C.SEED)
        return sizes, -tr_s, -cv_s

    d_tr, d_cv = U.cached("q3_depth_curve", f"{TREE_DEPTHS}|{len(X)}", depth_curve)
    p_tr, p_cv = U.cached("q3_poly_curve", f"{POLY_DEGREES}|{POLY_K}|{len(X)}", poly_curve)
    lc = {n: U.cached(f"q3_learning_{n}", f"{best[n]['params']}|{len(X)}", lambda n=n: learning(n))
          for n in ["OLS", "Forest"]}

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.0))
    for ax, xs, tr_s, cv_s, xl in [(axes[0], TREE_DEPTHS, d_tr, d_cv, "decision tree max_depth"),
                                   (axes[1], POLY_DEGREES, p_tr, p_cv,
                                    f"polynomial degree ({POLY_K} selected features, OLS)")]:
        ax.plot(xs, tr_s.mean(1), "o--", ms=3, color="#3b75af", label="training folds")
        ax.plot(xs, cv_s.mean(1), "o-", ms=3, color="#d9776a", label="validation folds")
        ax.fill_between(xs, cv_s.mean(1) - cv_s.std(1), cv_s.mean(1) + cv_s.std(1), color="#d9776a", alpha=0.2)
        ax.set_xlabel(xl)
        ax.set_ylabel("RMSE (K)")
        ax.legend(frameon=False, fontsize=7)
    axes[1].set_xticks(POLY_DEGREES)
    if p_cv.mean(1).max() > 3 * p_cv.mean(1).min():
        axes[1].set_yscale("log")
        axes[1].minorticks_off()
        ticks = [t for t in [10, 15, 20, 30, 50, 100, 200] if p_tr.mean(1).min() * 0.8 <= t <= p_cv.mean(1).max() * 1.5]
        axes[1].set_yticks(ticks, [str(t) for t in ticks])
    fig.tight_layout()
    U.save_fig(fig, "q3_complexity_curves")

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.0), sharey=True)
    for ax, n in zip(axes, ["OLS", "Forest"]):
        sizes, tr_s, cv_s = lc[n]
        ax.plot(sizes, tr_s.mean(1), "o--", ms=3, color="#3b75af", label="training folds")
        ax.plot(sizes, cv_s.mean(1), "o-", ms=3, color="#d9776a", label="validation folds")
        ax.fill_between(sizes, cv_s.mean(1) - cv_s.std(1), cv_s.mean(1) + cv_s.std(1), color="#d9776a", alpha=0.2)
        ax.set_title(n if n == "OLS" else "Random forest (tuned)", fontsize=9)
        ax.set_xlabel("training rows")
        ax.legend(frameon=False, fontsize=7)
    axes[0].set_ylabel("RMSE (K)")
    fig.tight_layout()
    U.save_fig(fig, "q3_learning_curves")

    SUMMARY["complexity"] = {
        "tree_best_depth_cv": int(TREE_DEPTHS[int(d_cv.mean(1).argmin())]),
        "tree_cv_rmse_min": float(d_cv.mean(1).min()),
        "poly": {d: {"train": float(a), "cv": float(b)} for d, a, b in zip(POLY_DEGREES, p_tr.mean(1), p_cv.mean(1))},
    }


# =====================================================================
# (d) Ridge vs Lasso
# =====================================================================
def correlated_cluster(Xtr, feats):
    a = np.abs(np.corrcoef(Xtr.to_numpy(), rowvar=False))
    labels = fcluster(linkage(squareform(1 - a, checks=False), "average"), t=0.1, criterion="distance")
    sizes = pd.Series(labels).value_counts()
    big = sizes[sizes == sizes.max()].index
    # among the largest clusters take the most tightly correlated one
    best_lab = max(big, key=lambda lab: a[np.ix_(labels == lab, labels == lab)].mean())
    return [f for f, lab in zip(feats, labels) if lab == best_lab]


def one_se_alpha(res, alphas):
    """Largest alpha whose mean CV RMSE is within one standard error of the minimum."""
    m = -res["mean_test_rmse"].to_numpy()
    se = res["std_test_rmse"].to_numpy() / np.sqrt(C.CV_FOLDS)
    i = m.argmin()
    ok = np.flatnonzero(m <= m[i] + se[i])
    j = ok[np.argmax(np.asarray(alphas)[ok])]
    return float(alphas[j]), float(m[j])


def part_d(X, y, groups, feats, results, best):
    log("(d) Ridge vs Lasso")
    se_alpha = {n: one_se_alpha(results[n], a) for n, a in [("Ridge", RIDGE_ALPHAS), ("Lasso", LASSO_ALPHAS)]}
    SUMMARY["one_se_alpha"] = se_alpha
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)
    yc = y - y.mean()
    ridge_coefs = np.array([Ridge(alpha=a).fit(Z, y).coef_ for a in RIDGE_ALPHAS])
    _, lasso_coefs, _ = lasso_path(Z, yc, alphas=LASSO_ALPHAS[::-1], max_iter=20000)
    lasso_coefs = lasso_coefs.T[::-1]                      # rows follow LASSO_ALPHAS ascending
    nonzero = (np.abs(lasso_coefs) > 1e-10).sum(1)
    cluster = correlated_cluster(X, feats)
    cidx = [feats.index(f) for f in cluster]

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1))
    ax = axes[0]
    for n, alphas in [("Ridge", RIDGE_ALPHAS), ("Lasso", LASSO_ALPHAS)]:
        r = results[n]
        ax.plot(alphas, -r["mean_test_rmse"], "o-", ms=3, color=COLORS[n], label=f"{n} (CV)")
        ax.axvline(best[n]["params"]["reg__alpha"], color=COLORS[n], ls=":", lw=1)
        ax.axvline(se_alpha[n][0], color=COLORS[n], ls="--", lw=1)
    ax.axhline(best["OLS"]["cv_rmse"], color=COLORS["OLS"], ls="--", lw=1, label="OLS (CV)")
    ax.set_xscale("log"); ax.set_xlabel("alpha"); ax.set_ylabel("CV RMSE (K)")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("Regularisation strength", fontsize=9)
    for ax, coefs, alphas, title in [(axes[1], ridge_coefs, RIDGE_ALPHAS, "Ridge coefficient paths"),
                                     (axes[2], lasso_coefs, LASSO_ALPHAS, "Lasso coefficient paths")]:
        for j in range(len(feats)):
            if j not in cidx:
                ax.plot(alphas, coefs[:, j], color="lightgrey", lw=0.6)
        for j in cidx:
            ax.plot(alphas, coefs[:, j], lw=1.2, label=feats[j])
        ax.set_xscale("log"); ax.set_xlabel("alpha"); ax.set_ylabel("standardised coefficient (K per SD)")
        ax.set_title(title, fontsize=9)
        lim = np.percentile(np.abs(coefs[:, cidx]), 99) * 1.2
        ax.set_ylim(-lim, lim)
    ax2 = axes[2].twinx()
    ax2.step(LASSO_ALPHAS, nonzero, where="mid", color="black", lw=1)
    ax2.set_ylabel("non-zero coefficients")
    ax2.spines["right"].set_visible(True)
    axes[1].legend(fontsize=5.5, frameon=False, loc="lower right")
    fig.tight_layout()
    U.save_fig(fig, "q3_regularisation")

    # coefficients across GroupKFold training folds, at the min-CV and 1-SE alphas
    models = {
        "OLS": make_best("OLS", best),
        "Ridge (min CV)": make_best("Ridge", best),
        "Ridge (1-SE)": linear(Ridge(alpha=se_alpha["Ridge"][0])),
        "Lasso (min CV)": make_best("Lasso", best),
        "Lasso (1-SE)": linear(Lasso(alpha=se_alpha["Lasso"][0], max_iter=20000)),
    }
    coef = {n: [] for n in models}
    for fit_idx, _ in gkf().split(X, y, groups):
        for n, m in models.items():
            m.fit(X.iloc[fit_idx], y[fit_idx])
            coef[n].append(m.named_steps["reg"].coef_)
    coef = {n: np.array(v) for n, v in coef.items()}
    rows = []
    for j in cidx:
        rows.append({"Feature": feats[j],
                     "OLS mean": coef["OLS"][:, j].mean(), "OLS sd": coef["OLS"][:, j].std(),
                     "Ridge mean": coef["Ridge (1-SE)"][:, j].mean(), "Ridge sd": coef["Ridge (1-SE)"][:, j].std(),
                     "Lasso mean": coef["Lasso (1-SE)"][:, j].mean(), "Lasso sd": coef["Lasso (1-SE)"][:, j].std(),
                     "Lasso non-zero": f"{int((np.abs(coef['Lasso (1-SE)'][:, j]) > 1e-10).sum())}/{C.CV_FOLDS}"})
    U.save_table(pd.DataFrame(rows), "q3_cluster_coefs",
                 "Standardised coefficients (K per SD) of the most tightly correlated predictor cluster, "
                 f"mean and SD over the {C.CV_FOLDS} GroupKFold training folds. Ridge and Lasso use the "
                 f"one-standard-error alphas ({se_alpha['Ridge'][0]:.3g} and {se_alpha['Lasso'][0]:.3g}); at "
                 "the minimum-CV alphas both are almost identical to OLS (Table~\\ref{tab:q3_regularisation_summary}).",
                 float_fmt="{:.2f}", size=r"\scriptsize\setlength{\tabcolsep}{3pt}", col_format="lrrrrrrr")

    alpha_of = {"OLS": np.nan, "Ridge (min CV)": best["Ridge"]["params"]["reg__alpha"],
                "Ridge (1-SE)": se_alpha["Ridge"][0], "Lasso (min CV)": best["Lasso"]["params"]["reg__alpha"],
                "Lasso (1-SE)": se_alpha["Lasso"][0]}
    cv_of = {"OLS": best["OLS"]["cv_rmse"], "Ridge (min CV)": best["Ridge"]["cv_rmse"],
             "Ridge (1-SE)": se_alpha["Ridge"][1], "Lasso (min CV)": best["Lasso"]["cv_rmse"],
             "Lasso (1-SE)": se_alpha["Lasso"][1]}
    full = {n: m.fit(X, y).named_steps["reg"].coef_ for n, m in models.items()}
    reg = pd.DataFrame([{"Model": n, "alpha": alpha_of[n], "CV RMSE (K)": cv_of[n],
                         "Non-zero coefs": int((np.abs(full[n]) > 1e-10).sum()),
                         "L2 norm of coefs": float(np.linalg.norm(full[n])),
                         "Mean fold-to-fold coef SD": float(coef[n].std(0).mean())} for n in models])
    U.save_table(reg, "q3_regularisation_summary",
                 "OLS, Ridge and Lasso at the alpha with the lowest CV RMSE (min CV; the selection rule used "
                 "for the models in Table~\\ref{tab:q3_val_metrics}) and at the largest alpha within one "
                 "standard error of that minimum (1-SE). Coefficients refer to standardised predictors; the "
                 "fold-to-fold SD is averaged over all 81 coefficients. The min-CV Lasso alpha is the smallest "
                 "value in the grid, where Lasso approaches OLS.",
                 float_fmt={"alpha": "{:.4g}", "CV RMSE (K)": "{:.3f}", "L2 norm of coefs": "{:.1f}",
                            "Mean fold-to-fold coef SD": "{:.2f}"}, size=r"\footnotesize", col_format="lrrrrr")
    SUMMARY["regularisation"] = reg.to_dict(orient="records")
    SUMMARY["correlated_cluster"] = cluster


# =====================================================================
# (e) validation metrics and residuals
# =====================================================================
def part_e(df, feats, best):
    log("(e) validation metrics and residuals")
    tr, va = df[df["partition"] == "train"], df[df["partition"] == "val"]
    X, y, Xv, yv = tr[feats], tr[T].to_numpy(), va[feats], va[T].to_numpy()
    rows, preds = [], {}
    for name in MODEL_ORDER:
        m = make_best(name, best)
        t0 = time.perf_counter(); m.fit(X, y); fit_s = time.perf_counter() - t0
        t0 = time.perf_counter(); p = m.predict(Xv); pred_s = time.perf_counter() - t0
        preds[name] = p
        rows.append({"Model": name, "CV RMSE": best[name]["cv_rmse"], "CV sd": best[name]["cv_rmse_sd"],
                     "Train RMSE": best[name]["train_rmse"],
                     "Val MAE": mean_absolute_error(yv, p), "Val RMSE": root_mean_squared_error(yv, p),
                     "Val R2": r2_score(yv, p), "Fit (s)": fit_s, "Predict (s)": pred_s})
    met = pd.DataFrame(rows)
    U.save_table(met, "q3_val_metrics",
                 "Question 3 models at their CV-selected hyperparameters. CV/Train: mean RMSE on the "
                 "validation/fitting folds of GroupKFold. Val: refitted on the training partition and scored "
                 "on the validation partition. MAE and RMSE in kelvin.",
                 float_fmt={c: "{:.3f}" for c in met.columns if c not in ("Fit (s)", "Predict (s)")}
                 | {"Fit (s)": "{:.2f}", "Predict (s)": "{:.3f}"},
                 size=r"\footnotesize", col_format="lrrrrrrrr")
    SUMMARY["val_metrics"] = met.to_dict(orient="records")
    (C.RESULTS / "predictions").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"row_id": va["row_id"], "y": yv, **{f"{n}_pred": p for n, p in preds.items()}}) \
        .to_csv(C.RESULTS / "predictions" / "q3_val_predictions.csv", index=False)

    final = min((n for n in MODEL_ORDER if n != "Dummy"), key=lambda n: best[n]["cv_rmse"])
    lin = min(["OLS", "Ridge", "Lasso"], key=lambda n: best[n]["cv_rmse"])
    SUMMARY["selected_by_cv"] = {"overall": final, "linear": lin}

    fig, axes = plt.subplots(2, 2, figsize=(8.5, 7))
    for col, name in enumerate([lin, final]):
        p = preds[name]
        res = yv - p
        ax = axes[0, col]
        ax.scatter(yv, p, s=3, alpha=0.25, color=COLORS[name], rasterized=True)
        ax.plot([0, 190], [0, 190], color="black", lw=0.8)
        ax.set_xlabel("actual Tc (K)"); ax.set_ylabel("predicted Tc (K)")
        ax.set_title(f"{name}: predicted vs actual (validation)", fontsize=9)
        ax = axes[1, col]
        ax.scatter(p, res, s=3, alpha=0.25, color=COLORS[name], rasterized=True)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xlabel("predicted Tc (K)"); ax.set_ylabel("residual = actual - predicted (K)")
        ax.set_title(f"{name}: residuals vs predicted", fontsize=9)
    fig.tight_layout()
    U.save_fig(fig, "q3_residual_plots")

    # largest validation residuals of the selected model, with the nearest training material
    p = preds[final]
    res = yv - p
    scaler = StandardScaler().fit(X)
    nn = NearestNeighbors(n_neighbors=1).fit(scaler.transform(X))
    top = np.argsort(-np.abs(res))[:10]
    dist, nb = nn.kneighbors(scaler.transform(Xv.iloc[top]))
    def wrap(names):     # let long chemical formulas break across lines
        return [U.Raw(r"\seqsplit{" + str(n) + "}") for n in names]

    big = pd.DataFrame({
        "Material": wrap(va["material"].iloc[top]), "Actual": yv[top], "Predicted": p[top],
        "Residual": res[top], "Elements": va["number_of_elements"].iloc[top].to_numpy(),
        "Family": va["family"].iloc[top].to_numpy(),
        "Nearest train material": wrap(tr["material"].iloc[nb[:, 0]]),
        "Its Tc": y[nb[:, 0]], "Distance": dist[:, 0]})
    U.save_table(big, "q3_large_residuals",
                 f"The 10 largest validation residuals of {final} (kelvin), with the nearest training row in "
                 "standardised feature space. Family (Cu-O: contains Cu and O; Fe: contains Fe) is derived "
                 "from the formula for analysis only.",
                 float_fmt={"Actual": "{:.1f}", "Predicted": "{:.1f}", "Residual": "{:.1f}", "Its Tc": "{:.1f}",
                            "Distance": "{:.2f}"}, size=r"\scriptsize\setlength{\tabcolsep}{3pt}",
                 col_format=r">{\raggedright\arraybackslash}p{3.2cm}rrrrl>{\raggedright\arraybackslash}p{3.2cm}rr")

    seg_rows = []

    def add(group, labels, order):
        labels = np.asarray(labels)
        for lev in order:
            idx = np.flatnonzero(labels == lev)
            if len(idx) == 0:
                continue
            r = res[idx]
            seg_rows.append({"Group": group, "Level": lev, "Rows": len(r), "Mean actual Tc": yv[idx].mean(),
                             "MAE": np.abs(r).mean(), "RMSE": np.sqrt((r ** 2).mean()), "Mean residual": r.mean()})

    tc_levels = ["0-10", "10-30", "30-60", "60-90", ">90"]
    add("actual Tc (K)", pd.cut(yv, [-0.1, 10, 30, 60, 90, 200], labels=tc_levels).astype(str), tc_levels)
    add("family", va["family"], ["Cu-O", "Fe", "other"])
    n_el = va["number_of_elements"].map(lambda v: "6+" if v >= 6 else str(int(v)))
    add("number of elements", n_el, ["1", "2", "3", "4", "5", "6+"])
    seg = pd.DataFrame(seg_rows)
    U.save_table(seg, "q3_residuals_by_segment",
                 f"Validation residuals of {final} by segment (residual = actual - predicted; kelvin). "
                 "Family: Cu-O = formula contains Cu and O (cuprate-like), Fe = contains Fe.",
                 float_fmt="{:.2f}", size=r"\footnotesize", col_format="llrrrrr")
    SUMMARY["residual_segments"] = seg.to_dict(orient="records")


# =====================================================================
# final test (run once, only with --final-test)
# =====================================================================
def final_test(df, feats, best):
    log("FINAL TEST EVALUATION (one-off)")
    dev, te = df[df["partition"] == "train"], df[df["partition"] == "test"]
    rows = []
    for name in MODEL_ORDER:
        m = make_best(name, best).fit(dev[feats], dev[T])
        p = m.predict(te[feats])
        rows.append({"Model": name, "Test MAE": mean_absolute_error(te[T], p),
                     "Test RMSE": root_mean_squared_error(te[T], p), "Test R2": r2_score(te[T], p)})
    U.save_table(pd.DataFrame(rows), "q3_test_metrics",
                 "One-off test-set evaluation of the frozen Question 3 models (fitted on the training partition).",
                 float_fmt="{:.3f}", col_format="lrrr")


def main():
    t0 = time.time()
    df, feats = load()
    df["partition"] = get_split(df)
    tr = df[df["partition"] == "train"]
    X, y, groups = tr[feats], tr[T].to_numpy(), tr["group"].to_numpy()
    log(f"train {len(tr)}  val {(df.partition == 'val').sum()}  (test not used)")
    part_a(df, feats)
    save_group_leak(U.cached("q3_group_leak", f"{len(X)}", lambda: group_leak_check(X, y, groups)))
    search_space_table()
    results, best = tune_all(X, y, groups)
    part_c(X, y, groups, best)
    part_d(X, y, groups, feats, results, best)
    part_e(df, feats, best)
    SUMMARY["best"] = best
    if "--final-test" in sys.argv:
        final_test(df, feats, best)
    SUMMARY["runtime_seconds"] = round(time.time() - t0, 1)
    U.save_json(SUMMARY, "q3_summary")
    log(f"done in {SUMMARY['runtime_seconds']}s")


if __name__ == "__main__":
    main()
