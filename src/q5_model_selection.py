"""Question 5 - robustness, statistical comparison and model selection over the
finalized classification candidates of Questions 2 and 4.

Run from the project root:
    .venv/bin/python -m src.q5_model_selection                 # (a)-(d): development, no test data
    .venv/bin/python -m src.q5_model_selection --final-test    # (e): ONCE, after reviewing the frozen rule

The development run writes results/q5_frozen.json: the frozen candidate
configurations, the selection criteria, weights and scores, and the selected
model. The --final-test run reads that file, refuses to run without it, refuses
to run a second time, and only then loads the test partition.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

from . import config as C
from . import data
from . import models as M
from . import utils as U

sklearn.set_config(working_memory=256)

# =====================================================================
# STUDENT DECISIONS - review, change if needed, and justify in the report.
# These must be final BEFORE the --final-test run.
# =====================================================================
# Weights of the selection criteria (they are normalised to sum to 1).
WEIGHTS = {"performance": 0.40, "robustness": 0.20, "interpretability": 0.15,
           "cost": 0.15, "simplicity": 0.10}
# Interpretability, 1 (opaque) to 5 (directly readable). Default rubric:
#   4 = global structure readable (coefficients, conditional probability tables,
#       one tree - the tuned tree has ~400 leaves, hence not 5)
#   2 = explanations need extra tools (neighbours, feature importance, many trees)
INTERPRETABILITY = {"LogReg": 4, "NaiveBayes": 4, "Tree": 4, "kNN": 2,
                    "RandomForest": 2, "AdaBoost": 2, "GradBoost": 2}
# Implementation simplicity, 1 (complex) to 5 (simple). Default rubric:
#   5 = standard estimator, few hyperparameters, standard preprocessing
#   4 = standard estimator, but larger model or memory/latency concerns
#   3 = custom preprocessing or staged tuning of many interacting hyperparameters
SIMPLICITY = {"LogReg": 5, "Tree": 5, "kNN": 4, "RandomForest": 4,
              "NaiveBayes": 3, "AdaBoost": 3, "GradBoost": 3}
# =====================================================================

SUMMARY: dict = {}
ORDER = ["LogReg", "NaiveBayes", "kNN", "Tree", "RandomForest", "AdaBoost", "GradBoost"]
FAMILY = {"LogReg": "linear", "NaiveBayes": "probabilistic", "kNN": "instance-based", "Tree": "single tree",
          "RandomForest": "ensemble (bagging)", "AdaBoost": "ensemble (boosting)",
          "GradBoost": "ensemble (boosting)"}
COLORS = {"LogReg": "#3b75af", "NaiveBayes": "#519e3e", "kNN": "#ef8636", "Tree": "#8c564b",
          "RandomForest": "#2ca02c", "AdaBoost": "#a33b3b", "GradBoost": "#7a4fa0"}
FRESH_CV_SEED = 2026              # different from the tuning seed (42)
FRESH_REPEATS = 2
MISSING_RATES = [0.0, 0.1, 0.2, 0.3, 0.4]
MASK_SEEDS = [0, 1, 2]
BOOTSTRAP_B = 10_000
FROZEN_FILE = C.RESULTS / "q5_frozen.json"
TEST_DONE_FILE = C.RESULTS / "q5_test_done.json"


def log(msg):
    print(f"[Q5] {msg}", flush=True)


def macro_f1(y, p):
    return f1_score(y, p, average="macro")


def predict05(est, X):
    """Class decision used throughout the study (Q2-Q5): cancelled if p >= 0.5.
    (est.predict breaks exact 0.5 ties the other way, which matters for tree leaves.)"""
    return (est.predict_proba(X)[:, 1] >= 0.5).astype(int)


def load_candidates():
    recs = {}
    for f in ["q2_best_configs.json", "q4_best_configs.json"]:
        for r in json.loads((C.RESULTS / f).read_text()):
            if r["model"] in ORDER and r["model"] not in recs:
                recs[r["model"]] = {k: r[k] for k in ["model", "representation", "params", "cv_f1", "cv_f1_sd",
                                                      "folds_f1"]}
    return [recs[m] for m in ORDER]


def single_threaded(est):
    """Timing should not depend on parallelism: force one thread where applicable."""
    params = est.get_params()
    for k in params:
        if k.endswith("n_jobs"):
            est.set_params(**{k: 1})
    return est


# =====================================================================
# (a) cross-validation comparison on fresh folds
# =====================================================================
def part_a(cands, X, y):
    log("(a) repeated CV on fresh folds")
    cv = RepeatedStratifiedKFold(n_splits=C.CV_FOLDS, n_repeats=FRESH_REPEATS, random_state=FRESH_CV_SEED)
    scores = {}
    for rec in cands:
        name = rec["model"]
        n_jobs = 1 if name == "RandomForest" else (4 if name == "kNN" else 5)
        t0 = time.time()
        scores[name] = U.cached(
            f"q5_freshcv_{name}", json.dumps(rec["params"], sort_keys=True) + f"|{FRESH_CV_SEED}|{len(X)}",
            lambda rec=rec, n_jobs=n_jobs: cross_validate(M.make_from_record(rec), X, y, cv=cv,
                                                          scoring="f1_macro", n_jobs=n_jobs)["test_score"])
        log(f"    {name:<12s} {scores[name].mean():.4f} +- {scores[name].std(ddof=1):.4f}  ({time.time() - t0:.1f}s)")
    best = max(scores, key=lambda n: scores[n].mean())
    rows = []
    for rec in cands:
        n, s = rec["model"], scores[rec["model"]]
        d = s - scores[best]
        rows.append({"Model": n, "Family": FAMILY[n],
                     "Tuning CV": rec["cv_f1"], "Fresh CV mean": s.mean(), "sd": s.std(ddof=1),
                     "min": s.min(), "max": s.max(),
                     "Paired diff. vs best": d.mean(), "sd of diff.": d.std(ddof=1)})
    tab = pd.DataFrame(rows)
    U.save_table(tab, "q5_cv_comparison",
                 f"Frozen candidates on fresh folds: {FRESH_REPEATS}x{C.CV_FOLDS}-fold repeated stratified CV "
                 f"(seed {FRESH_CV_SEED}, different from the tuning folds) on the training partition, Macro-F1. "
                 "Tuning CV: mean score on the folds used for tuning (optimistically biased by the selection). "
                 f"Paired diff.: mean and SD over the {FRESH_REPEATS * C.CV_FOLDS} shared folds of the difference to "
                 f"the best candidate ({best}).",
                 float_fmt="{:.4f}", size=r"\footnotesize\setlength{\tabcolsep}{3pt}",
                 col_format=r"l>{\raggedright\arraybackslash}p{2.2cm}rrrrrrr")
    SUMMARY["cv_comparison"] = tab.to_dict(orient="records")

    fig, ax = plt.subplots(figsize=(8, 3.2))
    for i, n in enumerate(ORDER):
        s = scores[n]
        ax.boxplot([s], positions=[i], widths=0.5, showfliers=False, patch_artist=True,
                   boxprops={"facecolor": COLORS[n], "alpha": 0.35})
        ax.scatter(np.full(len(s), i) + np.linspace(-0.12, 0.12, len(s)), s, s=10, color=COLORS[n], zorder=3)
        ax.scatter([i], [tab.loc[tab.Model == n, "Tuning CV"].iloc[0]], marker="x", color="black", zorder=4,
                   label="tuning-CV mean" if i == 0 else None)
    ax.set_xticks(range(len(ORDER)), ORDER)
    ax.set_ylabel("Macro-F1 per fold")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title(f"Fresh {FRESH_REPEATS}x{C.CV_FOLDS}-fold CV (training partition)", fontsize=9)
    fig.tight_layout()
    U.save_fig(fig, "q5_cv_comparison")
    return scores


# =====================================================================
# (b) robustness: booking fields missing at prediction time
# =====================================================================
def corrupt(Xv, rate, seed):
    """Set each feature value of each validation row to missing with probability
    `rate`. The uniform draws depend only on the seed, so masks are nested across
    rates and identical for every model."""
    if rate == 0:
        return Xv
    u = np.random.default_rng(seed).uniform(size=Xv.shape)
    Xc = Xv.copy()
    for j, col in enumerate(Xv.columns):
        mask = u[:, j] < rate
        Xc.loc[mask, col] = np.nan
    return Xc


def part_b(fitted, Xv, yv):
    log("(b) robustness to missing fields")
    rows = []
    for rate in MISSING_RATES:
        for seed in (MASK_SEEDS if rate > 0 else [0]):
            Xc = corrupt(Xv, rate, seed)
            for n in ORDER:
                rows.append({"model": n, "rate": rate, "seed": seed, "f1": macro_f1(yv, predict05(fitted[n], Xc))})
        log(f"    missing rate {rate:.1f} done")
    res = pd.DataFrame(rows)
    agg = res.groupby(["model", "rate"])["f1"].agg(["mean", "std"]).reset_index()
    wide = agg.pivot(index="model", columns="rate", values="mean").loc[ORDER]
    clean = wide[0.0]
    retention = wide[[r for r in MISSING_RATES if r > 0]].div(clean, axis=0).mean(axis=1)
    tab = pd.DataFrame({"Model": ORDER, **{f"{int(r * 100)}% missing": wide[r].to_numpy() for r in MISSING_RATES},
                        "Mean retention": retention.to_numpy()})
    tab = tab.rename(columns={"0% missing": "Clean"})
    U.save_table(tab, "q5_robustness",
                 "Validation Macro-F1 when each feature value is independently set to missing with the given "
                 f"probability at prediction time (mean over {len(MASK_SEEDS)} masks; the same masks for every "
                 "model; models trained on clean data impute as in their pipelines). Mean retention: corrupted "
                 "Macro-F1 divided by clean Macro-F1, averaged over the four corrupted levels.",
                 float_fmt="{:.4f}", size=r"\footnotesize", col_format="lrrrrrr")
    SUMMARY["robustness"] = tab.to_dict(orient="records")

    fig, ax = plt.subplots(figsize=(6, 3.4))
    for n in ORDER:
        g = agg[agg.model == n]
        ax.errorbar(100 * g["rate"], g["mean"], yerr=g["std"].fillna(0), marker="o", ms=3, capsize=2,
                    color=COLORS[n], label=n)
    ax.set_xlabel("share of feature values missing at prediction time (%)")
    ax.set_ylabel("validation Macro-F1")
    ax.set_xticks([int(100 * r) for r in MISSING_RATES])
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    U.save_fig(fig, "q5_robustness")
    return retention


# =====================================================================
# (c) paired bootstrap of Macro-F1 differences on validation predictions
# =====================================================================
def macro_f1_from_counts(tp, fp, fn, tn):
    f1_pos = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    f1_neg = 2 * tn / np.maximum(2 * tn + fn + fp, 1)
    return (f1_pos + f1_neg) / 2


def paired_bootstrap(y, pa, pb, B=BOOTSTRAP_B, seed=C.SEED, chunk=500):
    """Resample validation bookings with replacement (the same resample for both
    models) and return the B differences Macro-F1(a) - Macro-F1(b)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    cells = {}
    for name, p in [("a", pa), ("b", pb)]:
        cells[name] = [((y == 1) & (p == 1)), ((y == 0) & (p == 1)), ((y == 1) & (p == 0)), ((y == 0) & (p == 0))]
    diffs = []
    for start in range(0, B, chunk):
        b = min(chunk, B - start)
        w = np.zeros((b, n), dtype=np.int32)
        idx = rng.integers(0, n, size=(b, n))
        np.add.at(w, (np.repeat(np.arange(b), n), idx.ravel()), 1)
        f = {}
        for name in ["a", "b"]:
            tp, fp, fn, tn = (w @ c.astype(np.int32) for c in cells[name])
            f[name] = macro_f1_from_counts(tp, fp, fn, tn)
        diffs.append(f["a"] - f["b"])
    return np.concatenate(diffs)


def part_c(pairs, preds, yv):
    log("(c) paired bootstrap")
    rows, dists = [], {}
    for a, b in pairs:
        obs = macro_f1(yv, preds[a]) - macro_f1(yv, preds[b])
        d = U.cached(f"q5_boot_{a}_vs_{b}", f"{BOOTSTRAP_B}|{C.SEED}|{hashlib.sha1(preds[a].tobytes() + preds[b].tobytes()).hexdigest()}",
                     lambda a=a, b=b: paired_bootstrap(yv, preds[a], preds[b]))
        lo, hi = np.percentile(d, [2.5, 97.5])
        dists[(a, b)] = d
        rows.append({"Comparison (A - B)": f"{a} - {b}", "Observed diff.": obs, "Bootstrap mean": d.mean(),
                     "95% CI low": lo, "95% CI high": hi, "Share of resamples with A <= B": (d <= 0).mean()})
    tab = pd.DataFrame(rows)
    U.save_table(tab, "q5_bootstrap",
                 f"Paired bootstrap of the difference in validation Macro-F1 (threshold 0.5). Sampling unit: one "
                 f"validation booking ({len(yv):,} per resample, drawn with replacement, the same draw for both "
                 f"models); {BOOTSTRAP_B:,} resamples; percentile intervals.",
                 float_fmt={"Observed diff.": "{:.4f}", "Bootstrap mean": "{:.4f}", "95% CI low": "{:.4f}",
                            "95% CI high": "{:.4f}", "Share of resamples with A <= B": "{:.4f}"},
                 size=r"\footnotesize", col_format=r"lrrrr>{\raggedleft\arraybackslash}p{2.2cm}")
    SUMMARY["bootstrap"] = tab.to_dict(orient="records")

    fig, axes = plt.subplots(1, len(pairs), figsize=(4 * len(pairs), 2.8))
    for ax, (a, b) in zip(np.atleast_1d(axes), pairs):
        d = dists[(a, b)]
        lo, hi = np.percentile(d, [2.5, 97.5])
        ax.hist(d, bins=60, color="#9ecae1")
        ax.axvline(0, color="black", lw=0.8)
        for v in (lo, hi):
            ax.axvline(v, color="#a33b3b", ls="--", lw=1)
        ax.set_title(f"{a} - {b}", fontsize=9)
        ax.set_xlabel("difference in validation Macro-F1")
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    np.atleast_1d(axes)[0].set_ylabel("bootstrap resamples")
    fig.tight_layout()
    U.save_fig(fig, "q5_bootstrap")


# =====================================================================
# (d) multi-criteria selection with weight sensitivity
# =====================================================================
def normalise(series, higher_is_better=True, log=False):
    v = np.log10(series) if log else series
    span = v.max() - v.min()
    z = (v - v.min()) / span if span > 0 else v * 0 + 1
    return z if higher_is_better else 1 - z


def weighted(norm, weights):
    w = pd.Series(weights, dtype=float)
    w = w / w.sum()
    return norm[w.index].mul(w, axis=1).sum(axis=1)


def part_d(cands, cv_scores, retention, times):
    log("(d) multi-criteria selection")
    raw = pd.DataFrame({
        "Fresh CV Macro-F1": pd.Series({n: cv_scores[n].mean() for n in ORDER}),
        "Robustness (retention)": retention,
        "Interpret. (1-5)": pd.Series(INTERPRETABILITY),
        "Fit time (s)": pd.Series({n: times[n][0] for n in ORDER}),
        "Predict (ms/1k rows)": pd.Series({n: times[n][1] for n in ORDER}),
        "Simplicity (1-5)": pd.Series(SIMPLICITY),
    }).loc[ORDER]
    norm = pd.DataFrame({
        "performance": normalise(raw["Fresh CV Macro-F1"]),
        "robustness": normalise(raw["Robustness (retention)"]),
        "interpretability": normalise(raw["Interpret. (1-5)"]),
        "cost": (normalise(raw["Fit time (s)"], False, log=True)
                 + normalise(raw["Predict (ms/1k rows)"], False, log=True)) / 2,
        "simplicity": normalise(raw["Simplicity (1-5)"]),
    })
    score = weighted(norm, WEIGHTS)
    selected = score.idxmax()

    tab = raw.reset_index(names="Model")
    U.save_table(tab, "q5_criteria_raw",
                 "Raw selection criteria. Performance: fresh repeated-CV Macro-F1 (training partition). Robustness: "
                 "mean Macro-F1 retention under missing fields (Table~\\ref{tab:q5_robustness}). Fit and predict "
                 "times: single-threaded, training partition / validation partition. Interpretability and "
                 "simplicity: rubric scores set in the script (student decisions).",
                 float_fmt={"Fresh CV Macro-F1": "{:.4f}", "Robustness (retention)": "{:.4f}",
                            "Fit time (s)": "{:.2f}", "Predict (ms/1k rows)": "{:.2f}"},
                 size=r"\footnotesize\setlength{\tabcolsep}{4pt}",
                 col_format=r"l>{\raggedleft\arraybackslash}p{1.6cm}>{\raggedleft\arraybackslash}p{1.8cm}"
                            r">{\raggedleft\arraybackslash}p{1.9cm}rr>{\raggedleft\arraybackslash}p{1.6cm}")
    w = pd.Series(WEIGHTS) / sum(WEIGHTS.values())
    sel = norm.copy()
    sel["Weighted score"] = score
    sel["Rank"] = score.rank(ascending=False).astype(int)
    sel = sel.reset_index(names="Model")
    U.save_table(sel, "q5_selection",
                 "Min-max normalised criteria (1 = best candidate on that criterion; cost combines fit and predict "
                 "time on a log scale) and the weighted score with weights "
                 + ", ".join(f"{k} {v:.2f}" for k, v in w.items()) + f". Selected: {selected}.",
                 float_fmt="{:.3f}", size=r"\footnotesize", col_format="lrrrrrrr")

    schemes = {
        "default (frozen)": WEIGHTS,
        "performance only": {"performance": 1, "robustness": 0, "interpretability": 0, "cost": 0, "simplicity": 0},
        "equal weights": {k: 1 for k in WEIGHTS},
        "performance + robustness": {"performance": 0.5, "robustness": 0.5, "interpretability": 0, "cost": 0,
                                     "simplicity": 0},
        "interpretability-heavy": {"performance": 0.3, "robustness": 0.1, "interpretability": 0.4, "cost": 0.1,
                                   "simplicity": 0.1},
        "cost-heavy": {"performance": 0.3, "robustness": 0.1, "interpretability": 0.1, "cost": 0.4,
                       "simplicity": 0.1},
    }
    srows = []
    for name, wts in schemes.items():
        sc = weighted(norm, wts).sort_values(ascending=False)
        srows.append({"Weighting scheme": name, "Winner": sc.index[0], "Runner-up": sc.index[1],
                      "Margin": sc.iloc[0] - sc.iloc[1]})
    rng = np.random.default_rng(C.SEED)
    draws = rng.dirichlet(np.ones(len(WEIGHTS)), size=10_000)
    winners = pd.Series([weighted(norm, dict(zip(WEIGHTS, d))).idxmax() for d in draws])
    share = winners.value_counts(normalize=True).reindex(ORDER).fillna(0)
    stab = pd.DataFrame(srows)
    U.save_table(stab, "q5_weight_schemes",
                 "Sensitivity of the selection to the weights: winner and runner-up under alternative weighting "
                 "schemes. Under 10,000 random weight vectors (uniform on the simplex) the candidates win in "
                 + ", ".join(f"{n} {100 * s:.1f}\\%" for n, s in share.items() if s > 0) + " of draws.",
                 float_fmt={"Margin": "{:.3f}"}, size=r"\footnotesize", col_format="lllr")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
    ws = np.linspace(0, 1, 101)
    others = {k: v for k, v in WEIGHTS.items() if k != "performance"}
    tot = sum(others.values())
    for n in ORDER:
        line = [weighted(norm.loc[[n]], {"performance": wp, **{k: (1 - wp) * v / tot for k, v in others.items()}}).iloc[0]
                for wp in ws]
        axes[0].plot(ws, line, color=COLORS[n], label=n)
    axes[0].axvline(w["performance"], color="black", ls=":", lw=0.8)
    axes[0].set_xlabel("weight on performance (others keep their proportions)")
    axes[0].set_ylabel("weighted score")
    axes[0].legend(frameon=False, fontsize=7, ncol=2)
    axes[1].bar(range(len(ORDER)), 100 * share.to_numpy(), color=[COLORS[n] for n in ORDER])
    axes[1].set_xticks(range(len(ORDER)), ORDER, fontsize=7)
    axes[1].set_ylabel("% of random weight vectors won")
    axes[1].set_title("10,000 random weight vectors", fontsize=9)
    fig.tight_layout()
    U.save_fig(fig, "q5_weight_sensitivity")

    SUMMARY["selection"] = {"selected": selected, "scores": score.to_dict(), "win_share": share.to_dict(),
                            "schemes": stab.to_dict(orient="records")}
    return selected, raw, norm, score


def freeze(cands, selected, raw, norm, score):
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    frozen = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "rule": "fit each candidate on the training partition; selected = highest weighted score of min-max "
                "normalised criteria; test labels are used only after this file exists",
        "weights": WEIGHTS, "interpretability": INTERPRETABILITY, "simplicity": SIMPLICITY,
        "candidates": cands, "raw_criteria": raw.to_dict(orient="index"),
        "normalised_criteria": norm.to_dict(orient="index"), "weighted_score": score.to_dict(),
        "selected": selected,
        "code_sha256": {p.name: sha(p) for p in [C.ROOT / "src" / "q5_model_selection.py", C.ROOT / "src" / "models.py",
                                                  C.ROOT / "src" / "preprocess.py", C.ROOT / "src" / "data.py"]},
    }
    FROZEN_FILE.write_text(json.dumps(frozen, indent=2, default=float))
    log(f"frozen selection written to {FROZEN_FILE.relative_to(C.ROOT)} (selected: {selected})")


# =====================================================================
# (e) one-off test evaluation
# =====================================================================
def final_test():
    if not FROZEN_FILE.exists():
        sys.exit("No frozen selection (results/q5_frozen.json). Run the development steps first.")
    if TEST_DONE_FILE.exists() and "--force" not in sys.argv:
        sys.exit("The test set has already been evaluated (results/q5_test_done.json). Refusing to run again.")
    frozen = json.loads(FROZEN_FILE.read_text())
    log(f"FINAL TEST EVALUATION of the candidates frozen at {frozen['created']}")
    df = data.load_dataset()
    tr, te = df[df["partition"] == "train"], df[df["partition"] == "test"]
    X, y = tr[C.FEATURES], tr[C.TARGET].to_numpy()
    Xt, yt = te[C.FEATURES], te[C.TARGET].to_numpy()
    rows, preds = [], {}
    for rec in frozen["candidates"]:
        est = M.make_from_record(rec).fit(X, y)
        proba = est.predict_proba(Xt)[:, 1]
        pred = (proba >= 0.5).astype(int)
        preds[rec["model"]] = pred
        d = paired_bootstrap(yt, pred, np.zeros_like(pred), B=2000)    # bootstrap of Macro-F1(pred) - Macro-F1(all 0)
        base = macro_f1(yt, np.zeros_like(pred))
        lo, hi = np.percentile(d + base, [2.5, 97.5])
        rows.append({"Model": rec["model"] + (" (selected)" if rec["model"] == frozen["selected"] else ""),
                     "Test Macro-F1": macro_f1(yt, pred), "95% CI": f"[{lo:.3f}, {hi:.3f}]",
                     "Accuracy": accuracy_score(yt, pred), "ROC-AUC": roc_auc_score(yt, proba),
                     "PR-AUC": average_precision_score(yt, proba),
                     "Recall canc.": recall_score(yt, pred), "Recall not canc.": recall_score(yt, pred, pos_label=0)})
        log(f"    {rec['model']:<12s} test Macro-F1 {rows[-1]['Test Macro-F1']:.4f}")
    tab = pd.DataFrame(rows)
    U.save_table(tab, "q5_test_metrics",
                 f"One-off evaluation of the frozen candidates on the untouched test partition ({len(te):,} rows), "
                 f"fitted on the training partition with the frozen configurations; the selected model "
                 f"({frozen['selected']}) was fixed before this run. 95\\% CI: percentile bootstrap over test "
                 "bookings (2,000 resamples).",
                 float_fmt="{:.4f}", size=r"\footnotesize\setlength{\tabcolsep}{3pt}", col_format="lrlrrrrr")
    sel = frozen["selected"]
    cm = confusion_matrix(yt, preds[sel], labels=[0, 1])
    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    pct = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({100 * pct[i, j]:.1f}%)", ha="center", va="center", fontsize=8,
                    color="white" if pct[i, j] > 0.6 else "black")
    ax.set_xticks([0, 1], ["not canc.", "canc."]); ax.set_yticks([0, 1], ["not canc.", "canc."])
    ax.set_xlabel("predicted"); ax.set_ylabel("actual"); ax.set_title(f"{sel} on the test partition", fontsize=9)
    U.save_fig(fig, "q5_test_confusion")
    TEST_DONE_FILE.write_text(json.dumps({"evaluated": datetime.now().isoformat(timespec="seconds"),
                                          "frozen_created": frozen["created"], "selected": sel}, indent=2))
    U.save_json({"test": tab.to_dict(orient="records"), "selected": sel}, "q5_test_summary")


# =====================================================================
def main():
    if "--final-test" in sys.argv:
        final_test()
        return
    t0 = time.time()
    df = data.load_dataset()
    tr, va = df[df["partition"] == "train"], df[df["partition"] == "val"]
    X, y = tr[C.FEATURES], tr[C.TARGET].to_numpy()
    Xv, yv = va[C.FEATURES], va[C.TARGET].to_numpy()
    log(f"train {len(tr)}  val {len(va)}  (test not used)")
    cands = load_candidates()
    log("candidates: " + ", ".join(f"{c['model']} ({FAMILY[c['model']]})" for c in cands))

    cv_scores = part_a(cands, X, y)

    fitted, times, preds = {}, {}, {}
    for rec in cands:
        est = single_threaded(M.make_from_record(rec))
        t1 = time.perf_counter(); est.fit(X, y); fit_s = time.perf_counter() - t1
        t1 = time.perf_counter(); p = predict05(est, Xv); pred_s = time.perf_counter() - t1
        fitted[rec["model"]], preds[rec["model"]] = est, p
        times[rec["model"]] = (fit_s, 1e6 * pred_s / len(Xv))      # seconds, ms per 1,000 rows
        log(f"    fitted {rec['model']:<12s} fit {fit_s:6.2f}s  val Macro-F1 {macro_f1(yv, p):.4f}")
    SUMMARY["val_f1"] = {n: macro_f1(yv, p) for n, p in preds.items()}

    retention = part_b(fitted, Xv, yv)
    selected, raw, norm, score = part_d(cands, cv_scores, retention, times)

    ranked = sorted(ORDER, key=lambda n: cv_scores[n].mean(), reverse=True)
    pairs = [(ranked[0], ranked[1])]
    if "LogReg" not in pairs[0]:
        pairs.append((ranked[0], "LogReg"))
    if selected not in (ranked[0],) and (ranked[0], selected) not in pairs:
        pairs.append((ranked[0], selected))
    part_c(pairs, preds, yv)

    freeze(cands, selected, raw, norm, score)
    SUMMARY["runtime_seconds"] = round(time.time() - t0, 1)
    U.save_json(SUMMARY, "q5_summary")
    log(f"done in {SUMMARY['runtime_seconds']}s")


if __name__ == "__main__":
    main()
