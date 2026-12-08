"""Question 2 - Logistic Regression, Naive Bayes, k-NN and a majority-class
baseline on the Q1 split; tuning, validation metrics, class imbalance and a
validation error analysis.

Run from the project root:
    .venv/bin/python -m src.q2_classification

Protocol: every candidate is tuned with the same 5-fold stratified CV on the
training partition (selection metric: Macro-F1), refitted on the full training
partition, and scored once on the validation partition. Test labels are never
loaded here.
"""
from __future__ import annotations

import json
import pickle
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,
                                     cross_validate)

from . import config as C
from . import data
from . import models as M
from . import utils as U

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.preprocessing._discretization")
# Cap the size of k-NN distance blocks per worker (default 1 GB) to avoid swapping
# on a 16 GB machine; the setting is propagated to joblib workers by sklearn.
sklearn.set_config(working_memory=256)

SUMMARY: dict = {}
MODEL_ORDER = ["Dummy", "LogReg", "NaiveBayes", "kNN"]
COLORS = {"Dummy": "#9e9e9e", "LogReg": "#3b75af", "NaiveBayes": "#519e3e", "kNN": "#ef8636"}
N_JOBS = {"LogReg": 8, "NaiveBayes": 8, "kNN": 4}     # k-NN workers hold large distance blocks
# Scoring k-NN on the fitting folds means 42k extra neighbour queries per fold;
# train curves are therefore recorded for the other models only.
TRAIN_SCORES = {"LogReg": True, "NaiveBayes": True, "kNN": False}
CACHE = C.RESULTS / "cache"
SCORING = {"f1_macro": "f1_macro", "accuracy": "accuracy", "roc_auc": "roc_auc"}
CLASS_NAMES = {0: "not cancelled", 1: "cancelled"}
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)
PRED_DIR = C.RESULTS / "predictions"


def log(msg):
    print(f"[Q2] {msg}", flush=True)


def cv():
    return StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.SEED)


def jsonable(params: dict) -> dict:
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}


# =====================================================================
# (a)+(b) tuning with one shared CV protocol
# =====================================================================
def tune(name, X, y) -> pd.DataFrame:
    """Grid search per representation. Results are cached on disk keyed by the
    search space, so re-running later parts of the script does not re-tune."""
    cache_file = CACHE / f"q2_tune_{name}.pkl"
    key = repr(M.SPACES[name]) + repr(M.BUILDERS.keys()) + str(len(X))
    if cache_file.exists():
        cached = pickle.loads(cache_file.read_bytes())
        if cached["key"] == key:
            log(f"    {name:<10s} loaded from cache")
            return cached["table"]
    rows = []
    for rep, grid in M.SPACES[name].items():
        t0 = time.time()
        gs = GridSearchCV(M.make(name, rep), grid, scoring=SCORING, refit=False, cv=cv(),
                          n_jobs=N_JOBS[name], return_train_score=TRAIN_SCORES[name],
                          error_score="raise")
        gs.fit(X, y)
        res = gs.cv_results_
        for i, params in enumerate(res["params"]):
            rows.append({
                "model": name, "representation": rep, "params": jsonable(params),
                "config": M.readable(params),
                "cv_f1": res["mean_test_f1_macro"][i], "cv_f1_sd": res["std_test_f1_macro"][i],
                "train_f1": res["mean_train_f1_macro"][i] if TRAIN_SCORES[name] else np.nan,
                "cv_acc": res["mean_test_accuracy"][i], "cv_auc": res["mean_test_roc_auc"][i],
                "fit_time": res["mean_fit_time"][i], "score_time": res["mean_score_time"][i],
                "folds_f1": [res[f"split{k}_test_f1_macro"][i] for k in range(C.CV_FOLDS)],
            })
        log(f"    {name:<10s} {rep:<46s} {len(res['params']):>2d} configs  {time.time() - t0:6.1f}s")
    table = pd.DataFrame(rows)
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_file.write_bytes(pickle.dumps({"key": key, "table": table}))
    return table


def dummy_cv(X, y) -> pd.DataFrame:
    res = cross_validate(M.make("Dummy"), X, y, cv=cv(), scoring=SCORING, return_train_score=True)
    return pd.DataFrame([{
        "model": "Dummy", "representation": "none", "params": {}, "config": "strategy=most_frequent",
        "cv_f1": res["test_f1_macro"].mean(), "cv_f1_sd": res["test_f1_macro"].std(),
        "train_f1": res["train_f1_macro"].mean(), "cv_acc": res["test_accuracy"].mean(),
        "cv_auc": res["test_roc_auc"].mean(), "fit_time": res["fit_time"].mean(),
        "score_time": res["score_time"].mean(), "folds_f1": list(res["test_f1_macro"]),
    }])


def grid_table():
    rows = []
    for name, reps in M.SPACES.items():
        for rep, grid in reps.items():
            for k, v in grid.items():
                rows.append({"Model": name, "Representation": rep, "Hyperparameter": k.split("__")[-1],
                             "Values": ", ".join(str(x) for x in v)})
    rows.append({"Model": "Dummy", "Representation": "none", "Hyperparameter": "strategy",
                 "Values": "most_frequent"})
    U.save_table(pd.DataFrame(rows), "q2_search_space",
                 f"Search spaces for Question 2. Every configuration is scored by {C.CV_FOLDS}-fold "
                 f"stratified CV on the training partition (seed {C.SEED}); selection metric Macro-F1.",
                 size=r"\footnotesize", col_format=r"ll>{\raggedright\arraybackslash}p{2.6cm}l")


def tuning_curves(all_res: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0))
    # Logistic regression: C x class_weight
    ax = axes[0]
    lr = all_res[all_res["model"] == "LogReg"].copy()
    lr["C"] = lr["params"].map(lambda p: p["clf__C"])
    lr["cw"] = lr["params"].map(lambda p: str(p["clf__class_weight"]))
    for cw, ls_col in [("None", "#3b75af"), ("balanced", "#a33b3b")]:
        g = lr[lr["cw"] == cw].sort_values("C")
        ax.plot(g["C"], g["cv_f1"], "o-", color=ls_col, label=f"class_weight={cw} (CV)", ms=3)
        ax.plot(g["C"], g["train_f1"], "--", color=ls_col, alpha=0.6, label=f"class_weight={cw} (train)")
    ax.set_xscale("log")
    ax.set_xlabel("C (inverse regularisation)")
    ax.set_title("Logistic regression", fontsize=9)
    # Naive Bayes: alpha x n_bins per representation
    ax = axes[1]
    nb = all_res[all_res["model"] == "NaiveBayes"].copy()
    cat = nb[nb["representation"].str.startswith("categorical")].copy()
    cat["alpha"] = cat["params"].map(lambda p: p["clf__alpha"])
    cat["bins"] = cat["params"].map(lambda p: p["pre__num__bin__n_bins"])
    colors = {"categorical: all numerics binned": "#519e3e",
              "categorical: continuous binned, counts kept": "#7a4fa0"}
    for (rep, bins), g in cat.groupby(["representation", "bins"]):
        g = g.sort_values("alpha")
        ls = {5: ":", 10: "-", 20: "--"}[bins]
        ax.plot(g["alpha"], g["cv_f1"], ls, marker="o", ms=3, color=colors[rep],
                label=f"{'counts kept' if 'counts' in rep else 'all binned'}, {bins} bins")
    gauss = nb[nb["representation"].str.startswith("gaussian")]
    ax.text(0.02, 0.03, f"Gaussian NB best: {gauss['cv_f1'].max():.3f} (off scale)",
            transform=ax.transAxes, fontsize=7, color="grey")
    ax.set_xscale("log")
    ax.set_xlabel("alpha (Laplace smoothing)")
    ax.set_title("Naive Bayes (CV)", fontsize=9)
    # k-NN: k x weights
    ax = axes[2]
    kn = all_res[all_res["model"] == "kNN"].copy()
    kn["k"] = kn["params"].map(lambda p: p["clf__n_neighbors"])
    kn["w"] = kn["params"].map(lambda p: p["clf__weights"])
    for w, col in [("uniform", "#ef8636"), ("distance", "#8c564b")]:
        g = kn[kn["w"] == w].sort_values("k")
        ax.plot(g["k"], g["cv_f1"], "o-", color=col, ms=3, label=f"weights={w} (CV)")
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks([5, 11, 21, 41, 81], ["5", "11", "21", "41", "81"])
    ax.set_xlabel("k (neighbours)")
    ax.set_title("k-NN", fontsize=9)
    for ax in axes:
        ax.set_ylabel("Macro-F1")
        ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    U.save_fig(fig, "q2_tuning_curves")


# =====================================================================
# (c) validation metrics
# =====================================================================
def metric_row(y, pred, proba):
    return {"Accuracy": accuracy_score(y, pred),
            "Balanced acc.": balanced_accuracy_score(y, pred),
            "Macro-F1": f1_score(y, pred, average="macro"),
            "ROC-AUC": roc_auc_score(y, proba),
            "PR-AUC (AP)": average_precision_score(y, proba)}


def plot_confusions(y, preds):
    fig, axes = plt.subplots(1, len(preds), figsize=(10, 2.6))
    for ax, (name, pred) in zip(axes, preds.items()):
        cm = confusion_matrix(y, pred, labels=[0, 1])
        pct = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({100 * pct[i, j]:.1f}%)", ha="center", va="center",
                        fontsize=7, color="white" if pct[i, j] > 0.6 else "black")
        ax.set_xticks([0, 1], ["not canc.", "canc."])
        ax.set_yticks([0, 1], ["not canc.", "canc."])
        ax.set_xlabel("predicted")
        if ax is axes[0]:
            ax.set_ylabel("actual")
        ax.set_title(name, fontsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    U.save_fig(fig, "q2_confusion_matrices")


def plot_curves(y, probas):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        axes[0].plot(fpr, tpr, color=COLORS[name], lw=1.3,
                     label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
        if name != "Dummy":   # a constant score has no meaningful PR curve; see the chance line
            axes[1].plot(rec, prec, color=COLORS[name], lw=1.3,
                         label=f"{name} (AP {average_precision_score(y, p):.3f})")
    axes[0].plot([0, 1], [0, 1], ":", color="grey", lw=0.8)
    axes[0].set_xlabel("false positive rate")
    axes[0].set_ylabel("true positive rate (cancelled)")
    axes[0].set_title("ROC (validation)", fontsize=9)
    axes[1].axhline(y.mean(), ls=":", color=COLORS["Dummy"], lw=1,
                    label=f"Dummy / chance (AP {y.mean():.3f})")
    axes[1].set_xlabel("recall (cancelled)")
    axes[1].set_ylabel("precision (cancelled)")
    axes[1].set_title("Precision-recall (validation)", fontsize=9)
    for ax in axes:
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    U.save_fig(fig, "q2_roc_pr_curves")


# =====================================================================
# (d) class imbalance: controlled interventions
# =====================================================================
def imbalance_variants(rec):
    """Variants of a tuned configuration that differ only in how class imbalance
    is handled. Returns (base_params, base_selected, [(label, estimator, selected)])."""
    name, rep, params = rec["model"], rec["representation"], dict(rec["params"])
    if name == "LogReg":
        tuned_cw = params.get("clf__class_weight")
        base = {**params, "clf__class_weight": None}
        alt = M.make(name, rep, {**params, "clf__class_weight": "balanced"})
        return base, tuned_cw is None, [("class weights (balanced)", alt, tuned_cw == "balanced")]
    if name == "NaiveBayes":
        if rep.startswith("categorical"):
            alt = M.make(name, rep, {**params, "clf__fit_prior": False})
        else:
            alt = M.make(name, rep, {**params, "clf__priors": [0.5, 0.5]})
        return params, True, [("uniform class prior", alt, False)]
    if name == "kNN":
        alt = M.RandomUndersampler(M.make(name, rep, params))
        return params, True, [("random undersampling (train folds only)", alt, False)]
    raise ValueError(name)


def best_threshold(y, oof):
    scores = np.array([f1_score(y, (oof >= t).astype(int), average="macro") for t in THRESHOLDS])
    return THRESHOLDS[scores.argmax()], scores


def imbalance_row(model, label, selected, cv_f1, y_val, pred, extra=None):
    cm = confusion_matrix(y_val, pred, labels=[0, 1])
    rec = cm.diagonal() / cm.sum(axis=1)
    row = {"Model": model, "Imbalance handling": label, "Sel.": "yes" if selected else "",
           "CV F1": cv_f1, "Val Acc.": accuracy_score(y_val, pred),
           "Val F1": f1_score(y_val, pred, average="macro"),
           "Rec. not canc.": rec[0], "Rec. canc.": rec[1],
           "FN": int(cm[1, 0]), "FP": int(cm[0, 1])}
    if extra:
        row.update(extra)
    return row


def part_d(best, X, y, X_val, y_val):
    log("(d) class imbalance")
    rows, curves = [], {}
    for rec in best:
        name = rec["model"]
        if name == "Dummy":
            continue
        base_params, base_selected, alts = imbalance_variants(rec)
        base = M.make(name, rec["representation"], base_params)
        oof = cross_val_predict(base, X, y, cv=cv(), method="predict_proba", n_jobs=N_JOBS[name])[:, 1]
        base.fit(X, y)
        p_val = base.predict_proba(X_val)[:, 1]
        cv_f1 = f1_score(y, (oof >= 0.5).astype(int), average="macro")
        rows.append(imbalance_row(name, "none", base_selected, cv_f1, y_val, (p_val >= 0.5).astype(int)))
        for label, est, selected in alts:
            alt_oof = cross_val_predict(est, X, y, cv=cv(), method="predict_proba",
                                        n_jobs=N_JOBS[name])[:, 1]
            est.fit(X, y)
            rows.append(imbalance_row(name, label, selected,
                                      f1_score(y, (alt_oof >= 0.5).astype(int), average="macro"),
                                      y_val, est.predict(X_val)))
        t_star, scores = best_threshold(y, oof)
        curves[name] = scores
        rows.append(imbalance_row(name, f"threshold moved to {t_star:.2f} (chosen on OOF)", False,
                                  scores.max(), y_val, (p_val >= t_star).astype(int)))
        log(f"    {name:<10s} t* = {t_star:.2f}")
    res = pd.DataFrame(rows)
    U.save_table(res, "q2_imbalance",
                 "Controlled class-imbalance interventions. Each block keeps the tuned hyperparameters and "
                 "changes only the imbalance handling. CV: out-of-fold Macro-F1 on the training partition "
                 "(for the threshold rows the threshold was chosen on these same out-of-fold predictions, so "
                 "that CV value is optimistic). FN/FP: validation errors. Selected: configuration chosen by "
                 "the Q2 tuning. F1: Macro-F1; Rec.: recall of each class.",
                 float_fmt={"CV F1": "{:.4f}", "Val Acc.": "{:.4f}", "Val F1": "{:.4f}",
                            "Rec. not canc.": "{:.3f}", "Rec. canc.": "{:.3f}"},
                 size=r"\scriptsize\setlength{\tabcolsep}{3pt}",
                 col_format=r"l>{\raggedright\arraybackslash}p{3.6cm}lrrrrrrr")
    SUMMARY["imbalance"] = res.to_dict(orient="records")

    fig, ax = plt.subplots(figsize=(5, 3))
    for name, sc in curves.items():
        ax.plot(THRESHOLDS, sc, color=COLORS[name], label=name)
        ax.plot(THRESHOLDS[sc.argmax()], sc.max(), "o", color=COLORS[name], ms=4)
    ax.axvline(0.5, ls=":", color="grey", lw=0.8)
    ax.set_xlabel("decision threshold on p(cancelled)")
    ax.set_ylabel("out-of-fold Macro-F1 (train)")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    U.save_fig(fig, "q2_threshold_curves")


# =====================================================================
# (e) validation error analysis
# =====================================================================
ABBREV = {
    "deposit_type": {"No Deposit": "none", "Non Refund": "non-ref.", "Refundable": "refund."},
    "customer_type": {"Transient": "Trans.", "Transient-Party": "T-Party"},
    "hotel": {"City Hotel": "City", "Resort Hotel": "Resort"},
}


def part_e(name, df_tr, df_va, proba, pred):
    log(f"(e) error analysis for {name}")
    va = df_va.copy()
    va["p"] = proba
    va["pred"] = pred
    y = va[C.TARGET]
    va["error"] = np.where((y == 1) & (va["pred"] == 0), "FN", np.where((y == 0) & (va["pred"] == 1), "FP", ""))

    # identical feature vectors in the training partition (and their labels)
    key_tr = data.duplicate_key(df_tr, C.FEATURES)
    labels_by_key = df_tr.assign(_k=key_tr).groupby("_k")[C.TARGET].agg(lambda s: set(s))
    va["key"] = data.duplicate_key(va, C.FEATURES)

    def twin(row):
        labs = labels_by_key.get(row["key"])
        if labs is None:
            return "none"
        if labs == {row[C.TARGET]}:
            return "same label"
        if row[C.TARGET] in labs:
            return "both labels"
        return "other label"

    errs = va[va["error"] != ""].copy()
    errs["twin"] = errs.apply(twin, axis=1)
    SUMMARY["error_twins"] = {"n_errors": int(len(errs)),
                              **{k: int(v) for k, v in errs["twin"].value_counts().items()}}

    fn = errs[errs["error"] == "FN"].nsmallest(10, "p")
    fp = errs[errs["error"] == "FP"].nlargest(10, "p")
    ex = pd.concat([fn, fp])
    show = pd.DataFrame({
        "Err": ex["error"], "Row": ex["row_id"], "p(canc.)": ex["p"],
        "Hotel": ex["hotel"].map(ABBREV["hotel"]),
        "Lead": ex["lead_time"], "Arr.": ex["arrival_date_month"].str[:3],
        "Nights": ex["stays_in_weekend_nights"] + ex["stays_in_week_nights"],
        "Adults": ex["adults"], "Segment": ex["market_segment"],
        "Deposit": ex["deposit_type"].map(ABBREV["deposit_type"]),
        "Customer": ex["customer_type"].replace(ABBREV["customer_type"]),
        "Country": ex["country"].fillna("?"), "Agent": ex["agent"].fillna("-"),
        "Prev.c.": ex["previous_cancellations"], "Req.": ex["total_of_special_requests"],
        "Chg.": ex["booking_changes"], "ADR": ex["adr"].round(0).astype(int),
        "Train twin": ex["twin"],
    })
    U.save_table(show, "q2_error_examples",
                 f"The 10 most confident false negatives and 10 most confident false positives of {name} on "
                 "the validation partition. Train twin: whether an identical feature vector exists in the "
                 "training partition, and with which label.",
                 float_fmt={"p(canc.)": "{:.3f}"}, size=r"\scriptsize\setlength{\tabcolsep}{2.5pt}",
                 col_format="lrrlrlrrllllrrrrrl")
    ex.to_csv(C.TABLES / "q2_error_examples_full.csv", index=False)

    # error rates by segment
    def seg_rows(group, series):
        out = []
        for level, g in va.groupby(series, sort=False, dropna=False):
            pos, neg = g[C.TARGET] == 1, g[C.TARGET] == 0
            out.append({"Group": group, "Level": str(level), "Rows": len(g),
                        "Cancelled %": 100 * pos.mean(),
                        "Error %": 100 * (g["error"] != "").mean(),
                        "Missed canc. %": 100 * (g["error"] == "FN").sum() / max(pos.sum(), 1),
                        "False alarm %": 100 * (g["error"] == "FP").sum() / max(neg.sum(), 1)})
        return sorted(out, key=lambda r: -r["Rows"])

    lead_bins = pd.cut(va["lead_time"], [-1, 7, 30, 90, 180, 365, 1000],
                       labels=["0-7", "8-30", "31-90", "91-180", "181-365", ">365"])
    rows = [{"Group": "all", "Level": "", "Rows": len(va), "Cancelled %": 100 * y.mean(),
             "Error %": 100 * (va["error"] != "").mean(),
             "Missed canc. %": 100 * (va["error"] == "FN").sum() / (y == 1).sum(),
             "False alarm %": 100 * (va["error"] == "FP").sum() / (y == 0).sum()}]
    rows += seg_rows("hotel", va["hotel"])
    rows += seg_rows("market segment", va["market_segment"].fillna("missing"))
    rows += seg_rows("deposit type", va["deposit_type"])
    rows += seg_rows("customer type", va["customer_type"])
    rows += sorted(seg_rows("lead time (days)", lead_bins.astype(str)),
                   key=lambda r: ["0-7", "8-30", "31-90", "91-180", "181-365", ">365"].index(r["Level"]))
    rows += seg_rows("country", np.where(va["country"] == "PRT", "PRT", "other"))
    rows += seg_rows("agent", np.where(va["agent"].isna(), "none", "some agent"))
    rows += seg_rows("previous cancellations", np.where(va["previous_cancellations"] > 0, ">0", "0"))
    rows += seg_rows("special requests", np.where(va["total_of_special_requests"] > 0, ">0", "0"))
    seg = pd.DataFrame(rows)
    U.save_table(seg, "q2_error_by_segment",
                 f"Validation error rates of {name} by segment. Missed canc.: share of actually cancelled "
                 "bookings predicted as not cancelled. False alarm: share of honoured bookings predicted as "
                 "cancelled.", float_fmt="{:.1f}", size=r"\scriptsize",
                 col_format="llrrrrr")
    SUMMARY["error_by_segment"] = seg.to_dict(orient="records")


# =====================================================================
def main():
    t0 = time.time()
    df = data.load_dataset()
    tr, va = df[df["partition"] == "train"], df[df["partition"] == "val"]
    X, y = tr[C.FEATURES], tr[C.TARGET].to_numpy()
    X_val, y_val = va[C.FEATURES], va[C.TARGET].to_numpy()
    log(f"train {len(tr)}  val {len(va)}  (test not used)")

    log("(a,b) tuning")
    grid_table()
    all_res = pd.concat([dummy_cv(X, y)] + [tune(n, X, y) for n in ["LogReg", "NaiveBayes", "kNN"]],
                        ignore_index=True)
    all_res.drop(columns="params").to_csv(C.TABLES / "q2_cv_results_all.csv", index=False)
    tuning_curves(all_res)

    # best configuration per model (by mean CV Macro-F1)
    best = []
    for name in MODEL_ORDER:
        r = all_res[all_res["model"] == name].sort_values("cv_f1", ascending=False).iloc[0]
        best.append({"model": name, "representation": r["representation"], "params": r["params"],
                     "cv_f1": r["cv_f1"], "cv_f1_sd": r["cv_f1_sd"], "train_f1": r["train_f1"],
                     "cv_acc": r["cv_acc"], "cv_auc": r["cv_auc"], "folds_f1": r["folds_f1"]})

    # NB: best configuration of every representation (the representation comparison)
    nb = all_res[all_res["model"] == "NaiveBayes"]
    nb_best = nb.loc[nb.groupby("representation")["cv_f1"].idxmax()]
    U.save_table(pd.DataFrame({"Representation": nb_best["representation"], "Best config": nb_best["config"],
                               "CV Macro-F1": nb_best["cv_f1"], "sd": nb_best["cv_f1_sd"],
                               "CV ROC-AUC": nb_best["cv_auc"]}).sort_values("CV Macro-F1", ascending=False),
                 "q2_nb_representations",
                 "Naive Bayes: best configuration of each feature representation (5-fold CV, training "
                 "partition).", float_fmt="{:.4f}", size=r"\footnotesize",
                 col_format=r">{\raggedright\arraybackslash}p{4.8cm}>{\raggedright\arraybackslash}p{3.8cm}rrr")

    # refit on the full training partition, score on validation
    log("(c) validation metrics")
    val_rows, per_class, preds, probas, pred_frame = [], [], {}, {}, {"row_id": va["row_id"].to_numpy(),
                                                                       "y": y_val}
    for rec in best:
        est = M.make_from_record(rec)
        t1 = time.perf_counter()
        est.fit(X, y)
        rec["fit_seconds"] = time.perf_counter() - t1
        t1 = time.perf_counter()
        proba = est.predict_proba(X_val)[:, 1]
        rec["predict_seconds"] = time.perf_counter() - t1
        pred = (proba >= 0.5).astype(int)
        name = rec["model"]
        preds[name], probas[name] = pred, proba
        pred_frame[f"{name}_proba"], pred_frame[f"{name}_pred"] = proba, pred
        rec["val"] = metric_row(y_val, pred, proba)
        val_rows.append({"Model": name, **rec["val"]})
        p, r, f, s = precision_recall_fscore_support(y_val, pred, labels=[0, 1], zero_division=0)
        for c in [0, 1]:
            per_class.append({"Model": name, "Class": CLASS_NAMES[c], "Precision": p[c], "Recall": r[c],
                              "F1": f[c], "Support": int(s[c])})
        log(f"    {name:<10s} CV {rec['cv_f1']:.4f}  val macro-F1 {rec['val']['Macro-F1']:.4f}  "
            f"fit {rec['fit_seconds']:.2f}s predict {rec['predict_seconds']:.2f}s")

    U.save_table(pd.DataFrame([{
        "Model": b["model"], "Representation": b["representation"],
        "Selected configuration": M.readable(b["params"]) or "strategy=most_frequent",
        "CV F1": b["cv_f1"], "sd": b["cv_f1_sd"], "Train F1": b["train_f1"],
        "CV AUC": b["cv_auc"]} for b in best]),
        "q2_best_configs",
        "Configuration selected for each model by mean 5-fold CV Macro-F1 on the training partition. "
        "F1: Macro-F1; Train F1: mean score on the fitting folds (not computed for k-NN); "
        "AUC: ROC-AUC.", float_fmt="{:.4f}", size=r"\footnotesize",
        col_format=r"l>{\raggedright\arraybackslash}p{3.0cm}>{\raggedright\arraybackslash}p{3.4cm}rrrr")
    U.save_table(pd.DataFrame(val_rows), "q2_val_metrics",
                 "Validation metrics of the selected configurations (refitted on the training partition, "
                 "threshold 0.5). ROC-AUC and PR-AUC use p(cancelled).", float_fmt="{:.4f}",
                 col_format="lrrrrr")
    U.save_table(pd.DataFrame(per_class), "q2_per_class",
                 "Per-class precision, recall and F1 on the validation partition.", float_fmt="{:.4f}",
                 col_format="llrrrr")
    plot_confusions(y_val, preds)
    plot_curves(y_val, probas)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pred_frame).to_csv(PRED_DIR / "q2_val_predictions.csv", index=False)

    part_d(best, X, y, X_val, y_val)

    finalized = max((b for b in best if b["model"] != "Dummy"), key=lambda b: b["cv_f1"])
    SUMMARY["finalized_candidate"] = finalized["model"]
    part_e(finalized["model"], tr, va, probas[finalized["model"]], preds[finalized["model"]])

    (C.RESULTS / "q2_best_configs.json").write_text(json.dumps(best, indent=2, default=float))
    SUMMARY["best"] = best
    SUMMARY["runtime_seconds"] = round(time.time() - t0, 1)
    U.save_json(SUMMARY, "q2_summary")
    log(f"done in {SUMMARY['runtime_seconds']}s")


if __name__ == "__main__":
    main()
