"""
Vehicle-Loan Default Prediction for First-Time Borrowers
Problem No. 42 | Khushveer Kaur | University of Delhi

Single reproducible script. Every number, table and figure used in the paper is
produced here from the data and written to ./outputs/. Nothing is hard-coded.

Pipeline (leakage-free):
    1. Row-wise feature engineering (no statistics learned from data).
    2. Stratified 80:20 split.
    3. sklearn Pipeline = median imputation -> winsorisation (1st/99th pct)
       -> z-score scaling -> classifier. Every statistic is fitted on training
       folds only.
    4. 5-fold stratified CV grid search (scoring = ROC-AUC) on the training set.
    5. The test set is used ONCE, for final evaluation, bootstrap CIs and the
       fairness audit.

Usage:
    python run_experiments.py                  # full run
    python run_experiments.py --bootstrap 200  # faster CIs
    python run_experiments.py --quick          # 20k-row smoke test
"""
import argparse
import json
import os
import re
import sys
import time
import warnings
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

SEED = 42
CSV_FILE = "train.csv"
OUT = "outputs"
KNN_SUBSAMPLE = 30000
REFERENCE_YEAR = 2018          # dataset snapshot year used for Age


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each feature to the [lower, upper] percentiles learned on TRAIN."""

    def __init__(self, lower=1, upper=99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_, self.hi_ = np.nanpercentile(X, [self.lower, self.upper], axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


def make_pipe(clf):
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("winsor", Winsorizer(1, 99)),
        ("scale", StandardScaler()),
        ("clf", clf),
    ])


def parse_duration_to_months(text):
    """'2yrs 5mon' -> 29. Missing -> NaN (imputed later, inside the pipeline)."""
    if pd.isna(text):
        return np.nan
    yrs = re.findall(r"(\d+)\s*yrs?", str(text))
    mon = re.findall(r"(\d+)\s*mon", str(text))
    return (int(yrs[0]) if yrs else 0) * 12 + (int(mon[0]) if mon else 0)


def find_col(df, must, exclude=(), default=None):
    for c in df.columns:
        u = c.upper()
        if all(m in u for m in must) and not any(e in u for e in exclude):
            return c
    return default


def scores_of(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)       # Perceptron (rank-based AUC is fine)


def binary_metrics(y, pred):
    tp = np.sum((y == 1) & (pred == 1))
    fp = np.sum((y == 0) & (pred == 1))
    fn = np.sum((y == 1) & (pred == 0))
    tn = np.sum((y == 0) & (pred == 0))
    acc = (tp + tn) / len(y)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return acc, prec, rec, f1


def ci(arr):
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return lo, hi


def fmt(v, lo=None, hi=None, d=3):
    return f"{v:.{d}f}" if lo is None else f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def group_metrics(y, pred, thin):
    out = {}
    for name, m in (("thin", thin), ("scored", ~thin)):
        yy, pp = y[m], pred[m]
        neg = (yy == 0).sum()
        pos = (yy == 1).sum()
        out[name] = {
            "n": int(m.sum()),
            "default_rate": float(yy.mean()),
            "flag_rate": float(pp.mean()),                  # rejection rate
            "fpr": float(((yy == 0) & (pp == 1)).sum() / neg) if neg else np.nan,
            "tpr": float(((yy == 1) & (pp == 1)).sum() / pos) if pos else np.nan,
            "approval_rate": float(1 - pp.mean()),
        }
    out["dir"] = out["thin"]["approval_rate"] / out["scored"]["approval_rate"]
    return out


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main(args):
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.RandomState(SEED)

    if not os.path.exists(CSV_FILE):
        sys.exit(f"'{CSV_FILE}' not found. Download it from Kaggle "
                 "(see README, 'Dataset setup') and place it in this folder.")

    # ---- 1. Load + row-wise feature engineering ---------------------------
    print("[1/7] Loading data and engineering features ...")
    df = pd.read_csv(CSV_FILE)
    if args.quick:
        df = df.sample(n=min(20000, len(df)), random_state=SEED).reset_index(drop=True)
    n_total = len(df)

    desc_col = find_col(df, ["DESCRIPTION"])
    score_col = find_col(df, ["CNS.SCORE"], exclude=["DESCRIPTION"]) or \
        find_col(df, ["CNS_SCORE"], exclude=["DESCRIPTION"])
    inquiry_col = find_col(df, ["INQUIRIES"])
    delinq_col = find_col(df, ["DELINQUENT"])
    new_accts_col = find_col(df, ["NEW.ACCTS"]) or find_col(df, ["NEW_ACCTS"])
    avg_age_col = find_col(df, ["AVERAGE.ACCT.AGE"]) or find_col(df, ["AVERAGE_ACCT_AGE"])
    credit_len_col = find_col(df, ["CREDIT.HISTORY.LENGTH"]) or find_col(df, ["CREDIT_HISTORY_LENGTH"])
    dob_col = find_col(df, ["BIRTH"])
    emp_col = find_col(df, ["EMPLOYMENT"])
    target_col = find_col(df, ["DEFAULT"])

    # raw missingness (computed, not typed in) -> Fig. 1
    miss_pct = (df.isna().mean() * 100).round(2)

    # Age: two-digit years > reference year belong to the previous century
    dob = pd.to_datetime(df[dob_col], format="%d-%m-%y", errors="coerce")
    by = dob.dt.year
    by = by.where(by <= REFERENCE_YEAR, by - 100)
    df["Age"] = REFERENCE_YEAR - by                       # NaN stays NaN

    df["Avg_Loan_Tenure_Months"] = df[avg_age_col].apply(parse_duration_to_months)
    df["Credit_History_Months"] = df[credit_len_col].apply(parse_duration_to_months)

    if desc_col:
        df["Is_Thin_File"] = df[desc_col].astype(str).str.contains(
            "No Bureau History|Not Scored", case=False, na=False).astype(int)
    else:
        df["Is_Thin_File"] = (df[score_col] <= 0).astype(int)

    # Missing Employment.Type is kept as its OWN category (a constant label,
    # not a statistic learned from data, so doing it before the split is safe).
    emp = df[emp_col].fillna("Missing")
    df["Employment_Salaried"] = (emp == "Salaried").astype(int)
    df["Employment_SelfEmployed"] = (emp == "Self employed").astype(int)
    df["Employment_Missing"] = (emp == "Missing").astype(int)

    wanted = [
        "disbursed_amount", "asset_cost", "ltv", "Age", score_col,
        "PRI.NO.OF.ACCTS", "PRI.ACTIVE.ACCTS", "PRI.OVERDUE.ACCTS",
        "PRI.CURRENT.BALANCE", "PRI.SANCTIONED.AMOUNT", "PRI.DISBURSED.AMOUNT",
        "PRIMARY.INSTAL.AMT", new_accts_col, delinq_col, inquiry_col,
        "Avg_Loan_Tenure_Months", "Credit_History_Months",
        "Employment_Salaried", "Employment_SelfEmployed", "Employment_Missing",
        "Is_Thin_File",
    ]
    features = [c for c in wanted if c in df.columns]
    skipped = sorted(set(wanted) - set(features))
    if skipped:
        print("  WARNING: features not found and skipped:", skipped)

    X = df[features].copy()           # NaNs kept: imputed inside the Pipeline
    y = df[target_col].astype(int).copy()

    # ---- 2. Split FIRST ----------------------------------------------------
    print("[2/7] Stratified 80:20 split ...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y)
    thin_test = (X_test["Is_Thin_File"] == 1).values
    ytr, yte = y_train.values, y_test.values

    summary = {
        "n_total": int(n_total), "n_raw_columns": int(df.shape[1] - 7),
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "default_rate": float(y.mean()), "n_defaults": int(y.sum()),
        "n_non_defaults": int((1 - y).sum()),
        "train_positives": int(ytr.sum()), "test_positives": int(yte.sum()),
        "thin_file_share_all": float(df["Is_Thin_File"].mean()),
        "n_thin_test": int(thin_test.sum()), "n_scored_test": int((~thin_test).sum()),
        "features_used": features, "features_skipped": skipped,
        "seed": SEED, "quick_mode": bool(args.quick),
    }

    # ---- EDA on TRAINING data only -> Fig. 5 -------------------------------
    print("[3/7] Exploratory analysis (training data only) ...")
    corr = X_train.apply(lambda s: s.rank().corr(pd.Series(ytr, index=s.index).rank())
                         if s.notna().sum() > 1 and s.nunique() > 1 else np.nan)
    corr = corr.dropna().sort_values()
    corr.rename("spearman_with_default").to_csv(f"{OUT}/eda_feature_target_correlation.csv")

    tmp = pd.DataFrame({"ltv": X_train["ltv"], "thin": X_train["Is_Thin_File"], "y": ytr})
    tmp["ltv_bin"] = pd.qcut(tmp["ltv"], 10, duplicates="drop")
    ltv_tab = tmp.groupby(["ltv_bin", "thin"])["y"].mean().unstack() * 100
    ltv_tab.to_csv(f"{OUT}/eda_default_rate_by_ltv_decile.csv")

    emp_tab = pd.DataFrame({"cat": emp.loc[X_train.index], "y": ytr}) \
        .groupby("cat")["y"].agg(["mean", "size"])
    emp_tab.to_csv(f"{OUT}/eda_default_rate_by_employment.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    axes[0].barh(corr.index, corr.values, color=["#c0504d" if v > 0 else "#1f497d" for v in corr.values])
    axes[0].set_xlabel("Spearman correlation with default (training set)")
    axes[0].set_title("(a) Feature-target association")
    axes[0].grid(axis="x", ls=":", alpha=.6)
    xs = np.arange(len(ltv_tab))
    for col, lab, c in ((1, "Thin-file", "#1f497d"), (0, "Bureau-scored", "#d97724")):
        if col in ltv_tab.columns:
            axes[1].plot(xs, ltv_tab[col].values, marker="o", label=lab, color=c)
    axes[1].set_xlabel("LTV decile (1 = lowest)")
    axes[1].set_ylabel("Observed default rate (%)")
    axes[1].set_title("(b) Default rate by LTV decile")
    axes[1].set_xticks(xs); axes[1].set_xticklabels(xs + 1)
    axes[1].legend(); axes[1].grid(ls=":", alpha=.6)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig5_relationships.png", dpi=300); plt.close(fig)

    # Fig. 1: missingness, computed from the raw file
    show = miss_pct[[c for c in set(features + [emp_col, dob_col]) if c in miss_pct.index]]
    show = show.sort_values()
    show.rename("missing_pct").to_csv(f"{OUT}/missingness.csv")
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(show) + 1.6))
    ax.barh(show.index, show.values, color=["#1a446c" if v > 0 else "#5b9bd5" for v in show.values])
    ax.set_xlabel("Missing values in raw train.csv (%)")
    ax.set_xlim(0, max(6, show.max() * 1.3))
    for i, v in enumerate(show.values):
        ax.text(v + 0.05, i, f"{v:.2f}%", va="center", fontsize=8)
    ax.grid(axis="x", ls=":", alpha=.6)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig1_missingness.png", dpi=300); plt.close(fig)

    # ---- 3. Models + grids (Table 2) ---------------------------------------
    print("[4/7] 5-fold stratified CV grid search (this is the slow step) ...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    mlp_iter = 15 if args.quick else 50
    specs = {
        "Logistic Regression (balanced)": (
            LogisticRegression(class_weight="balanced", solver="liblinear", max_iter=300, random_state=SEED),
            {"clf__C": [0.01, 0.1, 1.0, 10.0], "clf__penalty": ["l1", "l2"]}, False),
        "Gaussian Naive Bayes": (
            GaussianNB(), {"clf__var_smoothing": [1e-9, 1e-8, 1e-7]}, False),
        "Decision Tree (balanced)": (
            DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
            {"clf__max_depth": [4, 6, 8, 12], "clf__min_samples_leaf": [20, 50, 100]}, False),
        "k-NN": (
            KNeighborsClassifier(n_jobs=1),
            {"clf__n_neighbors": [15, 31, 51], "clf__metric": ["euclidean", "manhattan"]}, True),
        "Perceptron (balanced)": (
            Perceptron(class_weight="balanced", random_state=SEED),
            {"clf__alpha": [1e-4, 1e-3, 1e-2], "clf__penalty": [None, "l2", "elasticnet"]}, False),
        "MLP": (
            MLPClassifier(early_stopping=True, max_iter=mlp_iter, random_state=SEED),
            {"clf__hidden_layer_sizes": [(64,), (64, 32)], "clf__alpha": [1e-4, 1e-2]}, False),
    }
    scoring = {"roc_auc": "roc_auc", "recall": "recall", "f1": "f1"}

    fitted, cv_rows = {}, []
    sub_idx = rng.choice(len(X_train), size=min(KNN_SUBSAMPLE, len(X_train)), replace=False)
    for name, (clf, grid, subsample) in specs.items():
        print(f"  tuning {name} ...")
        gs = GridSearchCV(make_pipe(clf), grid, scoring=scoring, refit="roc_auc",
                          cv=cv, n_jobs=-1)
        if subsample:
            gs.fit(X_train.iloc[sub_idx], ytr[sub_idx])
        else:
            gs.fit(X_train, ytr)
        b = gs.best_index_
        fitted[name] = gs.best_estimator_
        cv_rows.append({
            "Model": name,
            "Grid": "; ".join(f"{k.replace('clf__','')} in {v}" for k, v in grid.items()),
            "Best parameters": ", ".join(f"{k.replace('clf__','')}={v}" for k, v in gs.best_params_.items()),
            "CV ROC-AUC (mean ± sd)": f"{gs.cv_results_['mean_test_roc_auc'][b]:.3f} ± {gs.cv_results_['std_test_roc_auc'][b]:.3f}",
            "CV Recall (mean ± sd)": f"{gs.cv_results_['mean_test_recall'][b]:.3f} ± {gs.cv_results_['std_test_recall'][b]:.3f}",
            "CV F1 (mean ± sd)": f"{gs.cv_results_['mean_test_f1'][b]:.3f} ± {gs.cv_results_['std_test_f1'][b]:.3f}",
            "Trained on": f"{len(sub_idx):,} (subsample)" if subsample else f"{len(X_train):,}",
        })
    pd.DataFrame(cv_rows).to_csv(f"{OUT}/table2_cv_tuning.csv", index=False)

    # baselines (not tuned)
    for name, strat in (("Prior baseline (stratified random)", "stratified"),
                        ("Majority-class baseline", "most_frequent")):
        m = make_pipe(DummyClassifier(strategy=strat, random_state=SEED))
        m.fit(X_train, ytr)
        fitted[name] = m

    # ---- 4. Test-set evaluation (used once) + bootstrap --------------------
    print(f"[5/7] Test evaluation with {args.bootstrap} bootstrap resamples ...")
    order = ["Prior baseline (stratified random)", "Majority-class baseline"] + list(specs)
    preds, probs = {}, {}
    for name in order:
        preds[name] = fitted[name].predict(X_test)
        probs[name] = scores_of(fitted[name], X_test)

    n = len(yte)
    boot_idx = [rng.randint(0, n, n) for _ in range(args.bootstrap)]
    rows, boot_auc = [], {}
    for name in order:
        acc, prec, rec, f1 = binary_metrics(yte, preds[name])
        auc = roc_auc_score(yte, probs[name])
        bs = np.array([[*binary_metrics(yte[i], preds[name][i])[1:], roc_auc_score(yte[i], probs[name][i])]
                       for i in boot_idx])           # cols: prec, rec, f1, auc
        boot_auc[name] = bs[:, 3]
        rows.append({
            "Model": name,
            "Accuracy": round(acc, 3), "Precision": round(prec, 3),
            "Recall (95% CI)": fmt(rec, *ci(bs[:, 1])),
            "F1 (95% CI)": fmt(f1, *ci(bs[:, 2])),
            "ROC-AUC (95% CI)": fmt(auc, *ci(bs[:, 3])),
            "_auc": auc, "_recall": rec,
        })
    t3 = pd.DataFrame(rows)
    t3.drop(columns=["_auc", "_recall"]).to_csv(f"{OUT}/table3_test_metrics.csv", index=False)

    lr_name, mlp_name = "Logistic Regression (balanced)", "MLP"
    d = boot_auc[lr_name] - boot_auc[mlp_name]
    paired = {"auc_lr": float(roc_auc_score(yte, probs[lr_name])),
              "auc_mlp": float(roc_auc_score(yte, probs[mlp_name])),
              "diff_lr_minus_mlp": float(np.mean(d)), "ci": [float(x) for x in ci(d)]}

    pd.DataFrame({"y_true": yte, "thin_file": thin_test.astype(int),
                  **{k: probs[k] for k in order}}, index=X_test.index) \
        .to_csv(f"{OUT}/predictions_test.csv.gz", compression="gzip", index_label="row_id")

    fig, ax = plt.subplots(figsize=(8, 6))
    for name in order[2:]:
        f, t, _ = roc_curve(yte, probs[name])
        ax.plot(f, t, lw=2, label=f"{name} (AUC = {roc_auc_score(yte, probs[name]):.3f})")
    f, t, _ = roc_curve(yte, probs[order[0]])
    ax.plot(f, t, "k--", lw=1.5, label=f"Prior baseline (AUC = {roc_auc_score(yte, probs[order[0]]):.3f})")
    ax.plot([0, 1], [0, 1], "k:", alpha=.4)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC curves on the holdout test set (n = {n:,})")
    ax.legend(loc="lower right", fontsize=8); ax.grid(ls=":", alpha=.6)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig3_roc_curves.png", dpi=300); plt.close(fig)

    # ---- 5. Coefficients ----------------------------------------------------
    lr_pipe = fitted[lr_name]
    kept = list(X_train.columns[~X_train.isna().all()])
    coefs = pd.Series(lr_pipe.named_steps["clf"].coef_[0], index=kept)
    coefs.reindex(coefs.abs().sort_values(ascending=False).index) \
        .rename("standardised_coefficient").to_csv(f"{OUT}/lr_coefficients.csv")

    # ---- 6. Fairness audit --------------------------------------------------
    print("[6/7] Fairness audit with bootstrap CIs ...")
    pred_lr = preds[lr_name]
    g = group_metrics(yte, pred_lr, thin_test)
    bs_g = [group_metrics(yte[i], pred_lr[i], thin_test[i]) for i in boot_idx]

    def bci(f):
        return ci(np.array([f(b) for b in bs_g]))

    metric_defs = [
        ("Subgroup size (n)", "n", None),
        ("Observed default rate", "default_rate", True),
        ("Model-flagged / rejection rate", "flag_rate", True),
        ("False positive rate (FPR)", "fpr", True),
        ("True positive rate (recall)", "tpr", True),
        ("Approval (selection) rate", "approval_rate", True),
    ]
    t4 = []
    for label, key, pct in metric_defs:
        if pct is None:
            t4.append({"Metric": label, "Thin-file": f"{g['thin'][key]:,}", "Bureau-scored": f"{g['scored'][key]:,}"})
        else:
            lt, ls = bci(lambda b: b["thin"][key]), bci(lambda b: b["scored"][key])
            t4.append({"Metric": label,
                       "Thin-file": f"{g['thin'][key]*100:.1f}% [{lt[0]*100:.1f}, {lt[1]*100:.1f}]",
                       "Bureau-scored": f"{g['scored'][key]*100:.1f}% [{ls[0]*100:.1f}, {ls[1]*100:.1f}]"})
    ld = bci(lambda b: b["dir"])
    t4.append({"Metric": "Disparate impact ratio (DIR)",
               "Thin-file": f"{g['dir']:.3f} [{ld[0]:.3f}, {ld[1]:.3f}]", "Bureau-scored": "1.000 (reference)"})
    gap = bci(lambda b: b["thin"]["default_rate"] - b["scored"]["default_rate"])
    pd.DataFrame(t4).to_csv(f"{OUT}/table4_fairness.csv", index=False)

    # Ablation: remove the bureau score and the thin-file flag
    drop = [c for c in (score_col, "Is_Thin_File") if c in X_train.columns]
    keep = [c for c in X_train.columns if c not in drop]
    abl = make_pipe(LogisticRegression(C=fitted[lr_name].named_steps["clf"].C,
                                       penalty=fitted[lr_name].named_steps["clf"].penalty,
                                       class_weight="balanced", solver="liblinear",
                                       max_iter=300, random_state=SEED))
    abl.fit(X_train[keep], ytr)
    pa = abl.predict(X_test[keep])
    ga = group_metrics(yte, pa, thin_test)
    abl_auc = roc_auc_score(yte, abl.predict_proba(X_test[keep])[:, 1])
    pd.DataFrame([{
        "Model": "LR without bureau score and thin-file flag", "Test ROC-AUC": round(abl_auc, 3),
        "Thin-file approval rate": f"{ga['thin']['approval_rate']*100:.1f}%",
        "Scored approval rate": f"{ga['scored']['approval_rate']*100:.1f}%",
        "Thin-file FPR": f"{ga['thin']['fpr']*100:.1f}%", "Scored FPR": f"{ga['scored']['fpr']*100:.1f}%",
        "DIR": round(ga["dir"], 3)}]).to_csv(f"{OUT}/table5_fairness_ablation.csv", index=False)

    labels = ["Observed\ndefault rate", "Model-flagged\nrejection rate", "False positive\nrate", "Approval\nrate"]
    keys = ["default_rate", "flag_rate", "fpr", "approval_rate"]
    thin_v = [g["thin"][k] * 100 for k in keys]
    sc_v = [g["scored"][k] * 100 for k in keys]
    xs = np.arange(4)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    r1 = ax.bar(xs - .18, thin_v, .36, label="Thin-file", color="#1f497d")
    r2 = ax.bar(xs + .18, sc_v, .36, label="Bureau-scored", color="#d97724")
    for rs in (r1, r2):
        for r in rs:
            ax.annotate(f"{r.get_height():.1f}%", (r.get_x() + r.get_width() / 2, r.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels(labels); ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, max(thin_v + sc_v) * 1.2)
    ax.set_title(f"Fairness audit, tuned Logistic Regression (DIR = {g['dir']:.3f})")
    ax.legend(); ax.grid(axis="y", ls=":", alpha=.6)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig4_fairness.png", dpi=300); plt.close(fig)

    # ---- 7. Single JSON with every number quoted in the text ---------------
    print("[7/7] Writing paper_numbers.json ...")
    summary.update({
        "best_params": {r["Model"]: r["Best parameters"] for r in cv_rows},
        "fairness": g, "fairness_dir_ci": [float(x) for x in ld],
        "default_rate_gap_thin_minus_scored": float(g["thin"]["default_rate"] - g["scored"]["default_rate"]),
        "default_rate_gap_ci": [float(x) for x in gap],
        "ablation": ga, "ablation_auc": float(abl_auc),
        "paired_auc_lr_vs_mlp": paired,
        "majority_baseline_accuracy": float(1 - yte.mean()),
        "bootstrap_resamples": args.bootstrap,
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
        "runtime_seconds": round(time.time() - t0, 1),
    })
    with open(f"{OUT}/paper_numbers.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=str)

    print("\n" + "=" * 78)
    print(t3.drop(columns=["_auc", "_recall"]).to_string(index=False))
    print("-" * 78)
    print(pd.DataFrame(t4).to_string(index=False))
    print("=" * 78)
    print(f"Done in {time.time()-t0:.0f}s. All outputs are in ./{OUT}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=500, help="bootstrap resamples (default 500)")
    ap.add_argument("--quick", action="store_true", help="20k-row smoke test (NOT for the paper)")
    main(ap.parse_args())
