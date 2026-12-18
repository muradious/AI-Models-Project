"""Phase 4: fairness audit (Fairlearn), fairness through unawareness, and proxy analysis.

    python src/fairness.py                  # ~6 min on 2 cores
    python src/fairness.py --figures-only   # re-plot and rewrite summary.md from the saved tables

Nothing is trained or tuned on the test set here. The audit reads the frozen test predictions written
once by evaluate.py (outputs/evaluation/predictions_{full,unaware}.csv). The proxy models are fitted
with cross-validation on the TRAINING set only.

1. GROUP METRICS (Fairlearn MetricFrame), for the six models, full and unaware variants
   Groups from data_prep.audit_groups(): SEX, AGE_GROUP (<30, 30-44, 45+), EDUCATION, MARRIAGE.
   "Flagged" = predicted default = the adverse decision for the client.
   * selection rate  P(flagged)                         -> demographic parity
   * FPR             P(flagged | did not default)       -> good clients wrongly flagged (harm to clients)
   * TPR / FNR       P(flagged | defaulted) / missed    -> equal opportunity (risk for the lender)
   * precision       P(default | flagged)               -> predictive parity
   * AUC             ranking quality inside each group
   * base rate       actual default rate, for context: when base rates differ, even a perfect model has
                     unequal selection rates, so selection-rate gaps are read against base-rate gaps.
2. GAPS WITH UNCERTAINTY
   Rule fixed before looking at results: a group enters the gap calculations only if it has >= 100
   clients, >= 30 defaults and >= 30 non-defaults in the test set (EDUCATION 'other', 5 defaults, and
   MARRIAGE 'other', 65 clients, are reported but not compared). Each group is compared with the
   largest group of its attribute (the reference). 95% intervals from 1,000 bootstrap resamples of
   the test clients; the same resamples are used for every model and both variants, so the
   unaware-minus-full changes are paired. Fairlearn's summary metrics (demographic parity difference
   and ratio, equalized odds difference) are reported too, for comparison with the literature.
3. FAIRNESS THROUGH UNAWARENESS
   Same models trained without SEX and AGE (Phase 2 'unaware' variant). Does hiding them shrink
   the gaps? Paired bootstrap of the change in every gap.
4. PROXIES (can the hidden attributes be recovered from what the unaware models still see?)
   * Predictability: a gradient-boosting classifier predicts SEX and AGE_GROUP from (a) all 21
     features the unaware models see, (b) MARRIAGE + EDUCATION only, (c) the 19 financial features
     only. 5-fold CV ROC AUC on TRAIN; 0.5 = no information.
   * Association: Cramer's V between MARRIAGE / EDUCATION and SEX / AGE_GROUP (TRAIN).
   * Importance shift: permutation importance (test AUC drop) of the unaware models vs the full ones.
   * Score dependence: how well each model's P(default) alone separates the groups (test), next to
     how well the ACTUAL outcome does. A model whose score separates the groups more than the outcome
     itself does is adding group information of its own.
"""
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from fairlearn.metrics import (MetricFrame, count, demographic_parity_difference,  # noqa: E402
                               demographic_parity_ratio, equalized_odds_difference, false_negative_rate,
                               false_positive_rate, selection_rate, true_positive_rate)
from scipy.stats import chi2_contingency, spearmanr  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import precision_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_validate  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (AGE_LABELS, BILL_COLS, FEATURES, FIGURES_DIR, ID_COL, MODELS_DIR, OUTPUTS_DIR,  # noqa: E402
                    PAY_COLS, PAYAMT_COLS, SEED)
from data_prep import audit_groups, load_split  # noqa: E402
from eda import INK, INK2, MUTED, SURFACE, set_style  # noqa: E402
from models import MAIN_MODELS, load_bundle  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

OUT = OUTPUTS_DIR / "fairness"
VARIANTS = ["full", "unaware"]
ATTRS = ["SEX", "AGE_GROUP", "EDUCATION", "MARRIAGE"]
PRIMARY = ["SEX", "AGE_GROUP"]
MIN_N, MIN_POS, MIN_NEG = 100, 30, 30
N_BOOT = 1000
SHORT = {"logreg": "LR", "tree": "DT", "lda": "LDA", "rf": "RF", "svm": "SVM", "mlp": "MLP"}
GROUP_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4"]     # categorical slots 1-4
GAP_METRICS = ["selection_rate", "base_rate", "FPR", "TPR", "precision", "AUC"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def base_rate(y_true, y_pred) -> float:
    return float(np.mean(y_true))


def precision(y_true, y_pred) -> float:
    return float(precision_score(y_true, y_pred, zero_division=0))


def auc(y_true, y_score) -> float:
    return float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) == 2 else np.nan


# ================================================================== data
def load() -> dict:
    X_train, X_test, y_train, y_test = load_split()
    preds = {v: pd.read_csv(OUTPUTS_DIR / "evaluation" / f"predictions_{v}.csv").set_index(ID_COL).loc[X_test.index]
             for v in VARIANTS}
    for v, p in preds.items():
        if not (p["y"].to_numpy() == y_test.to_numpy()).all():
            raise RuntimeError(f"predictions_{v}.csv does not match the test labels")
    return {"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test, "preds": preds,
            "G_test": audit_groups(X_test), "G_train": audit_groups(X_train)}


def eligible_groups(G: pd.DataFrame, y: pd.Series) -> dict[str, list[str]]:
    out = {}
    for a in ATTRS:
        t = pd.DataFrame({"g": G[a], "y": y}).groupby("g")["y"].agg(["size", "sum"])
        ok = t[(t["size"] >= MIN_N) & (t["sum"] >= MIN_POS) & (t["size"] - t["sum"] >= MIN_NEG)]
        out[a] = ok.sort_values("size", ascending=False).index.tolist()   # first = reference (largest)
    return out


# ================================================================== 1. group metrics
def group_metrics(d: dict, elig: dict) -> pd.DataFrame:
    y = d["y_test"]
    rows = []
    for v in VARIANTS:
        for m in MAIN_MODELS:
            pred, proba = d["preds"][v][f"pred_{m}"], d["preds"][v][f"proba_{m}"]
            for a in ATTRS:
                g = d["G_test"][a]
                mf = MetricFrame(metrics={"n": count, "base_rate": base_rate, "selection_rate": selection_rate,
                                          "TPR": true_positive_rate, "FPR": false_positive_rate,
                                          "FNR": false_negative_rate, "precision": precision},
                                 y_true=y, y_pred=pred, sensitive_features=g)
                mfa = MetricFrame(metrics={"AUC": auc}, y_true=y, y_pred=proba, sensitive_features=g)
                by = mf.by_group.join(mfa.by_group)
                for grp, r in by.iterrows():
                    rows.append({"variant": v, "model": m, "attribute": a, "group": grp, **r.to_dict(),
                                 "defaults": int(round(r["n"] * r["base_rate"])),
                                 "eligible": grp in elig[a], "reference": grp == elig[a][0]})
    return pd.DataFrame(rows)


def fairlearn_summary(d: dict, elig: dict) -> pd.DataFrame:
    """Fairlearn's standard summary metrics on the eligible groups (point estimates)."""
    y = d["y_test"]
    rows = []
    for v in VARIANTS:
        for m in MAIN_MODELS:
            pred = d["preds"][v][f"pred_{m}"]
            for a in ATTRS:
                keep = d["G_test"][a].isin(elig[a])
                s = d["G_test"][a][keep]
                br = pd.Series(y[keep]).groupby(s.to_numpy()).mean()
                rows.append({"variant": v, "model": m, "attribute": a, "groups": len(elig[a]),
                             "base_rate_difference": float(br.max() - br.min()),
                             "base_rate_ratio": float(br.min() / br.max()),
                             "demographic_parity_difference": demographic_parity_difference(y[keep], pred[keep], sensitive_features=s),
                             "demographic_parity_ratio": demographic_parity_ratio(y[keep], pred[keep], sensitive_features=s),
                             "equalized_odds_difference": equalized_odds_difference(y[keep], pred[keep], sensitive_features=s)})
    return pd.DataFrame(rows)


# ================================================================== 2-3. gaps with paired bootstrap
def _rates(g, y, p, k):
    n = np.bincount(g, minlength=k).astype(float)
    pos = np.bincount(g, weights=y, minlength=k)
    sel = np.bincount(g, weights=p, minlength=k)
    tp = np.bincount(g, weights=p * y, minlength=k)
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"selection_rate": sel / n, "base_rate": pos / n, "TPR": tp / pos,
                "FPR": (sel - tp) / (n - pos), "precision": np.where(sel > 0, tp / sel, np.nan)}


def _aucs(g, y, s, k):
    out = np.full(k, np.nan)
    for j in range(k):
        mask = g == j
        if mask.any() and 0 < y[mask].sum() < mask.sum():
            out[j] = roc_auc_score(y[mask], s[mask])
    return out


def gaps(d: dict, elig: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Gap = metric(group) - metric(reference group), per attribute, model and variant.
    Also Fairlearn-style max-min summaries, and the unaware-minus-full change, all with bootstrap CIs."""
    y_all = d["y_test"].to_numpy().astype(float)
    rng = np.random.default_rng(SEED)
    idx_boot = rng.integers(0, len(y_all), size=(N_BOOT, len(y_all)))
    gap_rows, summ_rows, change_rows = [], [], []
    for a in ATTRS:
        groups = elig[a]
        k = len(groups)
        if k < 2:
            continue
        keep = d["G_test"][a].isin(groups).to_numpy()
        code = d["G_test"][a].map({gname: i for i, gname in enumerate(groups)}).to_numpy()
        with_auc = a in PRIMARY
        # point estimates and bootstrap draws for every (variant, model)
        draws = {}
        for v in VARIANTS:
            for m in MAIN_MODELS:
                p = d["preds"][v][f"pred_{m}"].to_numpy().astype(float)
                s = d["preds"][v][f"proba_{m}"].to_numpy()
                point = _rates(code[keep].astype(int), y_all[keep], p[keep], k)
                point["AUC"] = _aucs(code[keep].astype(int), y_all[keep], s[keep], k) if with_auc else np.full(k, np.nan)
                B = {mt: np.empty((N_BOOT, k)) for mt in GAP_METRICS}
                for b, ib in enumerate(idx_boot):
                    ib = ib[keep[ib]]
                    gb, yb = code[ib].astype(int), y_all[ib]
                    r = _rates(gb, yb, p[ib], k)
                    for mt in GAP_METRICS[:-1]:
                        B[mt][b] = r[mt]
                    B["AUC"][b] = _aucs(gb, yb, s[ib], k) if with_auc else np.nan
                draws[(v, m)] = (point, B)
                for j in range(1, k):
                    for mt in GAP_METRICS:
                        if mt == "AUC" and not with_auc:
                            continue
                        diff = B[mt][:, j] - B[mt][:, 0]
                        lo, hi = np.nanpercentile(diff, [2.5, 97.5])
                        gap_rows.append({"variant": v, "model": m, "attribute": a,
                                         "comparison": f"{groups[j]} - {groups[0]}", "metric": mt,
                                         "gap": point[mt][j] - point[mt][0], "ci_low": lo, "ci_high": hi,
                                         "clear": bool(lo > 0 or hi < 0)})
                for mt in ("selection_rate", "FPR", "TPR"):
                    mm = np.nanmax(B[mt], 1) - np.nanmin(B[mt], 1)
                    lo, hi = np.percentile(mm, [2.5, 97.5])
                    summ_rows.append({"variant": v, "model": m, "attribute": a, "metric": f"{mt} max-min",
                                      "value": np.nanmax(point[mt]) - np.nanmin(point[mt]), "ci_low": lo, "ci_high": hi,
                                      "highest_group": groups[int(np.nanargmax(point[mt]))]})
        log(f"{a}: bootstrap done for {len(VARIANTS) * len(MAIN_MODELS)} model variants")
        # unaware - full, paired (same resamples)
        for m in MAIN_MODELS:
            (pf, Bf), (pu, Bu) = draws[("full", m)], draws[("unaware", m)]
            for j in range(1, k):
                for mt in ["selection_rate", "FPR", "TPR", "precision"] + (["AUC"] if with_auc else []):
                    gf = Bf[mt][:, j] - Bf[mt][:, 0]
                    gu = Bu[mt][:, j] - Bu[mt][:, 0]
                    ch = np.abs(gu) - np.abs(gf)                       # < 0 = the gap shrank
                    lo, hi = np.nanpercentile(ch, [2.5, 97.5])
                    change_rows.append({"model": m, "attribute": a, "comparison": f"{groups[j]} - {groups[0]}",
                                        "metric": mt, "gap_full": pf[mt][j] - pf[mt][0], "gap_unaware": pu[mt][j] - pu[mt][0],
                                        "abs_gap_change": abs(pu[mt][j] - pu[mt][0]) - abs(pf[mt][j] - pf[mt][0]),
                                        "ci_low": lo, "ci_high": hi, "clear": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(gap_rows), pd.DataFrame(summ_rows), pd.DataFrame(change_rows)


# ================================================================== 4. proxies
PROXY_SETS = {
    "all 21 features the unaware models see": [f for f in FEATURES if f not in ("SEX", "AGE")],
    "MARRIAGE + EDUCATION only": ["MARRIAGE", "EDUCATION"],
    "19 financial features only": ["LIMIT_BAL"] + PAY_COLS + BILL_COLS + PAYAMT_COLS,
}


def proxy_predictability(d: dict) -> pd.DataFrame:
    X, G = d["X_train"], d["G_train"]
    targets = {"SEX (female)": ((G["SEX"] == "female").astype(int), "roc_auc"),
               "AGE_GROUP": (G["AGE_GROUP"], "roc_auc_ovr")}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for tname, (target, scoring) in targets.items():
        for sname, cols in PROXY_SETS.items():
            clf = HistGradientBoostingClassifier(random_state=SEED)
            r = cross_validate(clf, X[cols], target, cv=cv, scoring={"auc": scoring, "bal_acc": "balanced_accuracy"}, n_jobs=-1)
            rows.append({"target": tname, "features": sname, "n_features": len(cols),
                         "cv_auc": r["test_auc"].mean(), "cv_auc_std": r["test_auc"].std(ddof=1),
                         "balanced_accuracy": r["test_bal_acc"].mean(),
                         "chance_balanced_accuracy": 1 / target.nunique()})
        log(f"proxy predictability: {tname}")
    return pd.DataFrame(rows)


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    t = pd.crosstab(a, b)
    chi2 = chi2_contingency(t, correction=False)[0]
    return float(np.sqrt(chi2 / (t.to_numpy().sum() * (min(t.shape) - 1))))


def proxy_association(d: dict) -> pd.DataFrame:
    G = d["G_train"]
    rows = [{"feature": f, "protected": p, "cramers_v": cramers_v(G[f], G[p])}
            for f in ("MARRIAGE", "EDUCATION") for p in ("SEX", "AGE_GROUP")]
    X = d["X_train"]
    for f in ["LIMIT_BAL"] + PAY_COLS[:1] + BILL_COLS[:1] + PAYAMT_COLS[:1]:
        rows.append({"feature": f, "protected": "AGE (Spearman)", "cramers_v": float(spearmanr(X[f], X["AGE"]).statistic)})
    return pd.DataFrame(rows)


def importance_shift(d: dict) -> pd.DataFrame:
    from explain_common import make_predict
    from explain_posthoc import permutation_importance
    rows = []
    for m in MAIN_MODELS:
        full = pd.read_csv(OUTPUTS_DIR / "explain" / "posthoc" / m / "perm_importance.csv").set_index("feature")["auc_drop"]
        t = time.time()
        una = permutation_importance(make_predict(m, "unaware"), d["X_test"], d["y_test"]).set_index("feature")["auc_drop"]
        for f in FEATURES:
            rows.append({"model": m, "feature": f, "auc_drop_full": float(full[f]), "auc_drop_unaware": float(una[f])})
        log(f"permutation importance, unaware {m} ({time.time() - t:.0f}s)")
    df = pd.DataFrame(rows)
    for col in ("auc_drop_full", "auc_drop_unaware"):
        pos = df[col].clip(lower=0)
        df[col.replace("auc_drop", "share")] = pos / pos.groupby(df["model"]).transform("sum")
    return df


def score_dependence(d: dict) -> pd.DataFrame:
    female = (d["G_test"]["SEX"] == "female").astype(int)
    old = (d["G_test"]["AGE_GROUP"] == "45+").astype(int)
    y = d["y_test"]
    rows = [{"variant": "actual outcome (reference)", "model": "-", "auc_score_vs_female": roc_auc_score(female, y),
             "auc_score_vs_45plus": roc_auc_score(old, y), "spearman_score_vs_age": float(spearmanr(y, d["X_test"]["AGE"]).statistic)}]
    for v in VARIANTS:
        for m in MAIN_MODELS:
            s = d["preds"][v][f"proba_{m}"]
            rows.append({"variant": v, "model": m, "auc_score_vs_female": roc_auc_score(female, s),
                         "auc_score_vs_45plus": roc_auc_score(old, s),
                         "spearman_score_vs_age": float(spearmanr(s, d["X_test"]["AGE"]).statistic)})
    return pd.DataFrame(rows)


# ================================================================== figures
def _label(m: str) -> str:
    return load_bundle(MODELS_DIR / "full" / f"{m}.joblib")["label"]


def fig_group_rates(gm: pd.DataFrame, labels: dict) -> None:
    panels = [("selection_rate", "Flagged as default (selection rate)"),
              ("FPR", "Good clients wrongly flagged (FPR)"), ("FNR", "Defaulters missed (FNR)")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), sharey=True)
    for r, a in enumerate(PRIMARY):
        sub = gm[(gm.variant == "full") & (gm.attribute == a)]
        groups = (sub[sub.model == MAIN_MODELS[0]].sort_values("n", ascending=False)["group"].tolist())
        if a == "AGE_GROUP":
            groups = [g for g in AGE_LABELS if g in groups]
        base = sub[sub.model == MAIN_MODELS[0]].set_index("group")["base_rate"]
        for c, (mt, title) in enumerate(panels):
            ax = axes[r, c]
            for i, m in enumerate(MAIN_MODELS):
                vals = sub[sub.model == m].set_index("group").loc[groups, mt]
                ax.plot([vals.min(), vals.max()], [i, i], color=MUTED, lw=2.2, solid_capstyle="round", zorder=1)
                for gname, col in zip(groups, GROUP_COLORS):
                    ax.scatter(vals[gname], i, s=58, color=col, edgecolor=SURFACE, linewidth=1.8, zorder=3)
            ax.set_yticks(range(len(MAIN_MODELS)), [labels[m] for m in MAIN_MODELS], fontsize=9)
            ax.invert_yaxis()
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
            ax.set_title(title if r == 0 else "", fontsize=10.5)
            ax.grid(axis="y", visible=False)
        handles = [plt.Line2D([0], [0], marker="o", lw=0, color=col, markersize=8,
                              label=f"{g} (default rate {base[g]:.1%})") for g, col in zip(groups, GROUP_COLORS)]
        axes[r, 2].legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8.5,
                          title=a, title_fontsize=9, frameon=False)
    fig.text(0.01, -0.02, "Test set, full models, frozen thresholds. Grey bar = spread between groups for that model. "
             "Base rates differ, so equal selection rates are not expected; FPR and FNR are the fairer comparison.",
             fontsize=8.5, color=INK2)
    fig.tight_layout()
    _save(fig, "fair_group_rates.png")


def fig_unaware(gp: pd.DataFrame, labels: dict) -> None:
    rows = [("SEX", "male - female"), ("AGE_GROUP", "45+ - 30-44"), ("AGE_GROUP", "<30 - 30-44")]
    cols = [("selection_rate", "Gap in selection rate"), ("FPR", "Gap in FPR (wrongly flagged)"), ("TPR", "Gap in TPR (defaulters caught)")]
    fig, axes = plt.subplots(len(rows), 3, figsize=(13, 9.5), sharey=True)
    for r, (a, comp) in enumerate(rows):
        for c, (mt, title) in enumerate(cols):
            ax = axes[r, c]
            ax.axvline(0, color=MUTED, lw=1)
            if mt == "selection_rate":
                br = gp[(gp.attribute == a) & (gp.comparison == comp) & (gp.metric == "base_rate")]["gap"].iloc[0]
                ax.axvline(br, color=INK2, lw=1, ls=(0, (4, 3)))
            for i, m in enumerate(MAIN_MODELS):
                for v, off, filled in (("full", -0.15, True), ("unaware", 0.15, False)):
                    t = gp[(gp.variant == v) & (gp.model == m) & (gp.attribute == a) & (gp.comparison == comp) & (gp.metric == mt)].iloc[0]
                    color = "#2a78d6"
                    ax.plot([t.ci_low, t.ci_high], [i + off, i + off], color=color, lw=1.8, alpha=0.9)
                    ax.scatter(t.gap, i + off, s=40, color=color if filled else SURFACE, edgecolor=color, linewidth=1.6, zorder=3)
            ax.set_yticks(range(len(MAIN_MODELS)), [labels[m] for m in MAIN_MODELS], fontsize=9)
            ax.invert_yaxis()
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:+.0f} pp"))
            ax.set_title(f"{title}\n{a}: {comp}" if r == 0 else f"{a}: {comp}", fontsize=10)
            ax.grid(axis="y", visible=False)
    handles = [plt.Line2D([0], [0], marker="o", lw=0, color="#2a78d6", markersize=7, label="full model"),
               plt.Line2D([0], [0], marker="o", lw=0, color="#2a78d6", markerfacecolor=SURFACE, markersize=7,
                          label="unaware (SEX and AGE hidden)"),
               plt.Line2D([0], [0], color=INK2, ls=(0, (4, 3)), label="gap in actual default rate")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02), fontsize=9.5, frameon=False)
    fig.text(0.01, -0.02, "Gap = first group minus second group, in percentage points, with 95% bootstrap intervals "
             "(1,000 resamples of the 5,993 test clients).", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, "fair_unaware_vs_full.png")


def fig_proxies(pp: pd.DataFrame, assoc: pd.DataFrame) -> None:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.5, 3.9), gridspec_kw={"width_ratios": [1.7, 1]})
    order = list(PROXY_SETS)
    y = 0
    ticks, names = [], []
    for t_i, target in enumerate(pp["target"].unique()):
        for s_i, sname in enumerate(order):
            r = pp[(pp.target == target) & (pp.features == sname)].iloc[0]
            ax.barh(y, r.cv_auc - 0.5, left=0.5, color=GROUP_COLORS[t_i], height=0.7, alpha=0.85)
            ax.errorbar(r.cv_auc, y, xerr=r.cv_auc_std, color=INK, capsize=2, lw=1)
            ax.text(r.cv_auc + 0.012, y, f"{r.cv_auc:.2f}", va="center", fontsize=8.5, color=INK)
            ticks.append(y)
            names.append(f"{target} from {sname}")
            y += 1
        y += 0.6
    ax.axvline(0.5, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.set_yticks(ticks, names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("5-fold CV ROC AUC on the training set (0.5 = no information)")
    ax.set_title("Can the hidden attributes be recovered?", fontsize=10.5)
    ax.grid(axis="y", visible=False)
    cv = assoc[assoc.protected.isin(["SEX", "AGE_GROUP"])].pivot(index="feature", columns="protected", values="cramers_v")
    ax2.imshow(cv.to_numpy(), cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("s", ["#f7f7f5", "#2a78d6"]),
               vmin=0, vmax=0.6, aspect="auto")
    for (i, j), v in np.ndenumerate(cv.to_numpy()):
        ax2.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10, color=INK)
    ax2.set_xticks(range(cv.shape[1]), cv.columns)
    ax2.set_yticks(range(cv.shape[0]), cv.index)
    ax2.set_title("Association (Cramér's V, training set)", fontsize=10.5)
    ax2.grid(False)
    for s in ax2.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    _save(fig, "fair_proxies.png")


def _save(fig, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved figures/{name}")



def write_summary() -> None:
    """outputs/fairness/summary.md: the tables the report needs, built from the saved CSVs."""
    fl = pd.read_csv(OUT / "fairlearn_summary.csv")
    gp = pd.read_csv(OUT / "gaps.csv")
    pp = pd.read_csv(OUT / "proxy_predictability.csv")
    assoc = pd.read_csv(OUT / "proxy_association.csv")
    dep = pd.read_csv(OUT / "score_dependence.csv")
    lab = {m: SHORT[m] for m in MAIN_MODELS}
    parts = ["# Fairness audit summary (test set, frozen models)\n"]

    t = fl[fl.attribute.isin(PRIMARY + ["EDUCATION", "MARRIAGE"])].pivot_table(
        index=["attribute"], columns=["variant", "model"], values="demographic_parity_ratio")
    rows = []
    for a in ["SEX", "AGE_GROUP", "EDUCATION", "MARRIAGE"]:
        br = fl[(fl.attribute == a)]["base_rate_ratio"].iloc[0]
        for v in VARIANTS:
            rows.append({"attribute": a, "variant": v, "actual default rates": round(br, 3),
                         **{lab[m]: round(t.loc[a, (v, m)], 3) for m in MAIN_MODELS}})
    parts += ["## 1. Selection-rate ratio (lowest / highest group; four-fifths rule = 0.80)\n",
              "A perfect model reproduces the ratio of the actual default rates; below it = more disparate than the data.\n",
              pd.DataFrame(rows).to_markdown(index=False), ""]

    def gap_table(a, comp, metrics):
        rows = []
        for mt in metrics:
            for v in VARIANTS:
                r = {"metric": mt, "variant": v}
                for m in MAIN_MODELS:
                    x = gp[(gp.variant == v) & (gp.model == m) & (gp.attribute == a) & (gp.comparison == comp) & (gp.metric == mt)].iloc[0]
                    r[lab[m]] = f"{x.gap * 100:+.1f}" + ("*" if x.clear else "")
                rows.append(r)
        return pd.DataFrame(rows).to_markdown(index=False)

    parts += ["## 2. Gaps in percentage points (* = 95% bootstrap interval excludes 0)\n",
              "### SEX: male - female (actual default-rate gap +3.7 pp)\n",
              gap_table("SEX", "male - female", ["selection_rate", "FPR", "TPR", "AUC"]), "",
              "### AGE_GROUP: 45+ - 30-44 (actual gap +5.5 pp)\n",
              gap_table("AGE_GROUP", "45+ - 30-44", ["selection_rate", "FPR", "TPR", "AUC"]), "",
              "### AGE_GROUP: <30 - 30-44 (actual gap +0.8 pp)\n",
              gap_table("AGE_GROUP", "<30 - 30-44", ["selection_rate", "FPR", "TPR"]), ""]
    parts += ["## 3. Proxies (training set, 5-fold CV)\n", pp.round(3).to_markdown(index=False), "",
              assoc.round(3).to_markdown(index=False), ""]
    parts += ["## 4. How strongly each model's score depends on sex and age (test)\n",
              "AUC of P(default) for telling female from male (0.5 = no dependence) and 45+ from the rest; "
              "compare with the actual outcome's own dependence in the first row.\n",
              dep.round(3).to_markdown(index=False), ""]
    (OUT / "summary.md").write_text("\n".join(parts) + "\n")
    print(f"saved {OUT / 'summary.md'}")

# ================================================================== main
def main() -> None:
    set_style()
    OUT.mkdir(parents=True, exist_ok=True)
    if "--figures-only" in sys.argv:                      # re-plot from saved tables, no recomputation
        labels = {m: _label(m) for m in MAIN_MODELS}
        fig_group_rates(pd.read_csv(OUT / "group_metrics.csv"), labels)
        fig_unaware(pd.read_csv(OUT / "gaps.csv"), labels)
        fig_proxies(pd.read_csv(OUT / "proxy_predictability.csv"), pd.read_csv(OUT / "proxy_association.csv"))
        write_summary()
        return
    d = load()
    elig = eligible_groups(d["G_test"], d["y_test"])
    log("eligible groups (reference first): " + "; ".join(f"{a}: {', '.join(g)}" for a, g in elig.items()))
    labels = {m: _label(m) for m in MAIN_MODELS}

    gm = group_metrics(d, elig)
    gm.to_csv(OUT / "group_metrics.csv", index=False)
    fl = fairlearn_summary(d, elig)
    fl.to_csv(OUT / "fairlearn_summary.csv", index=False)
    gp, sm, ch = gaps(d, elig)
    gp.to_csv(OUT / "gaps.csv", index=False)
    sm.to_csv(OUT / "gaps_max_min.csv", index=False)
    ch.to_csv(OUT / "unaware_vs_full.csv", index=False)
    pp = proxy_predictability(d)
    pp.to_csv(OUT / "proxy_predictability.csv", index=False)
    assoc = proxy_association(d)
    assoc.to_csv(OUT / "proxy_association.csv", index=False)
    shift = importance_shift(d)
    shift.to_csv(OUT / "importance_shift.csv", index=False)
    dep = score_dependence(d)
    dep.to_csv(OUT / "score_dependence.csv", index=False)

    fig_group_rates(gm, labels)
    fig_unaware(gp, labels)
    fig_proxies(pp, assoc)
    write_summary()

    pd.set_option("display.width", 230)
    full = gm[(gm.variant == "full") & gm.attribute.isin(PRIMARY)]
    print("\n=== Group metrics, full models (test) ===")
    print(full.pivot_table(index=["attribute", "group"], columns="model", values=["selection_rate", "FPR", "TPR"])
          .reindex(columns=MAIN_MODELS, level=1).rename(columns=SHORT, level=1).round(3).to_string())
    key = gp[(gp.metric.isin(["selection_rate", "base_rate", "FPR", "TPR", "AUC"])) & gp.attribute.isin(PRIMARY)]
    print("\n=== Gaps (group - reference) with 95% CI ===")
    for (v, a, comp), t in key.groupby(["variant", "attribute", "comparison"], sort=False):
        print(f"\n[{v}] {a}: {comp}")
        print(t.pivot(index="metric", columns="model", values="gap")[MAIN_MODELS].rename(columns=SHORT)
              .apply(lambda col: col.map(lambda x: f"{x * 100:+.1f}")).to_string())
        clear = t[t.clear & (t.metric != "base_rate")]
        print("   clear (CI excludes 0): " + (", ".join(f"{SHORT[r.model]} {r.metric}" for r in clear.itertuples()) or "none"))
    print("\n=== Fairlearn summary (eligible groups) ===\n" + fl.round(3).to_string(index=False))
    print("\n=== Unaware - full: change in |gap| (clear ones) ===")
    c = ch[ch.clear]
    print(c.round(4).to_string(index=False) if len(c) else "none")
    print("\n=== Proxy predictability (TRAIN, 5-fold CV) ===\n" + pp.round(3).to_string(index=False))
    print("\n=== Association ===\n" + assoc.round(3).to_string(index=False))
    s = shift[shift.feature.isin(["SEX", "AGE", "MARRIAGE", "EDUCATION", "LIMIT_BAL"])]
    print("\n=== Importance share, full vs unaware ===\n" + s.pivot(index="feature", columns="model",
          values=["share_full", "share_unaware"]).reindex(columns=MAIN_MODELS, level=1).rename(columns=SHORT, level=1)
          .round(3).to_string())
    print("\n=== Score dependence ===\n" + dep.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
