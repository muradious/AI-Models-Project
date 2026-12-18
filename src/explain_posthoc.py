"""Phase 3, post-hoc (model-agnostic) explanations for the six frozen models.

    python src/explain_posthoc.py --models logreg tree lda rf mlp   # compute; each model is independent
    python src/explain_posthoc.py --models svm                      # slowest (~25 min): run in parallel
    python src/explain_posthoc.py --reference                       # exact TreeSHAP for tree / RF
    python src/explain_posthoc.py --summarize                       # tables + figures from saved results

What is computed per model (outputs/explain/posthoc/<model>/)
--------------------------------------------------------------
shap_global.npz     Permutation SHAP for N_EXPLAIN=200 stratified TEST rows. Same background (50 TRAIN
                    rows), same rows, same settings for all six models, so explanations are comparable.
                    Exactly additive: base value + sum of SHAP values = P(default) of that client.
shap_cases.npz      The six local cases, with 5x more permutations (less estimator noise).
perm_importance.csv Drop in TEST ROC AUC when one original column is shuffled (5 repeats, all 5,993 rows).
lime_global.csv     LIME weights for the first N_LIME=100 of the SHAP rows (seed 42), all 23 features.
lime_cases.csv      LIME for the six local cases (seed 42).
lime_meta.csv       Per explanation: LIME's local R^2 (fidelity of its linear surrogate), intercept, etc.

Why these choices
-----------------
* SHAP: the permutation estimator works for any model (it only calls f(X) -> P(default)); with an
  "independent" masker it estimates interventional SHAP values relative to the background rows.
  For the tree and the forest, --reference computes the same quantity exactly with TreeExplainer,
  which tells us how much estimator noise the permutation approximation adds.
* LIME: LimeTabularExplainer on the original features. SEX, EDUCATION and MARRIAGE are categorical;
  the other 20 features are discretized into training quartiles (PAY_0 becomes <= -1 / 0 / > 0).
  A LIME weight is the effect of "this client's bin" in a local linear surrogate fitted on 5,000
  perturbed samples, so its scale differs from SHAP. Compare signs and rankings, not magnitudes.
* Correlated features (BILL_AMT1..6, r ~0.9) are masked independently by SHAP and permuted
  independently by permutation importance. Both then evaluate unrealistic clients, and credit can
  be split or shifted among the correlated columns. Group-level totals (explain_common.GROUPS) are
  more stable than single-column ranks; keep this caveat in the report.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CATEGORICAL, FEATURES, ID_COL, SEED, TARGET  # noqa: E402
from explain_common import (CATEGORICAL_LABELS, CASE_RULES, GROUPS, LIME_SAMPLES,  # noqa: E402
                            N_LIME, SHAP_PERMUTATIONS, SHAP_PERMUTATIONS_LOCAL, background,
                            bundle, describe_value, explained_rows, label, load_data, local_cases,
                            make_predict, out_dir, save_fig)
from models import MAIN_MODELS  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def max_evals(n_permutations: int) -> int:
    return n_permutations * (2 * len(FEATURES) + 1)   # one antithetic pass costs 2M+1 evaluations


# ------------------------------------------------------------------ SHAP
def shap_explain(f, X: pd.DataFrame, n_permutations: int, bg: pd.DataFrame, seed: int = SEED):
    import shap
    masker = shap.maskers.Independent(bg.to_numpy(dtype=float), max_samples=len(bg))
    explainer = shap.PermutationExplainer(f, masker, seed=seed)
    return explainer(X.to_numpy(dtype=float), max_evals=max_evals(n_permutations), silent=True)


# ------------------------------------------------------------------ permutation importance
def permutation_importance(f, X: pd.DataFrame, y: pd.Series, n_repeats: int = 5) -> pd.DataFrame:
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(SEED)
    base = roc_auc_score(y, f(X))
    rows = []
    for feat in FEATURES:
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[feat] = rng.permutation(Xp[feat].to_numpy())
            drops.append(base - roc_auc_score(y, f(Xp)))
        rows.append({"feature": feat, "auc_drop": float(np.mean(drops)), "auc_drop_std": float(np.std(drops, ddof=1)),
                     "base_auc": float(base)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ LIME
def lime_explainer(seed: int = SEED):
    from lime.lime_tabular import LimeTabularExplainer
    X_train = load_data()[0]
    cat_idx = [FEATURES.index(c) for c in CATEGORICAL]
    names = {FEATURES.index(c): [labels.get(i, str(i)) for i in range(max(labels) + 1)]
             for c, labels in CATEGORICAL_LABELS.items()}
    return LimeTabularExplainer(X_train.to_numpy(dtype=float), mode="classification", feature_names=FEATURES,
                                categorical_features=cat_idx, categorical_names=names,
                                class_names=["no default", "default"], discretize_continuous=True,
                                discretizer="quartile", random_state=seed)


def lime_explain(explainer, f, X: pd.DataFrame, tag: str = ""):
    def proba2(A):
        p = f(A)
        return np.column_stack([1 - p, p])

    weights, meta = [], []
    for cid, x in zip(X.index, X.to_numpy(dtype=float)):
        e = explainer.explain_instance(x, proba2, labels=(1,), num_features=len(FEATURES), num_samples=LIME_SAMPLES)
        for (idx, w), (rule, _) in zip(e.as_map()[1], e.as_list(label=1)):
            weights.append({ID_COL: cid, "feature": FEATURES[idx], "rule": rule, "weight": float(w)})
        score = e.score[1] if isinstance(e.score, dict) else e.score
        meta.append({ID_COL: cid, "set": tag, "lime_r2": float(score), "lime_intercept": float(e.intercept[1]),
                     "lime_local_pred": float(np.ravel(e.local_pred)[0]), "model_proba": float(f(x[None, :])[0])})
    return pd.DataFrame(weights), pd.DataFrame(meta)


# ------------------------------------------------------------------ per-model computation
def compute(name: str) -> None:
    d = out_dir(f"posthoc/{name}")
    f = make_predict(name)
    bg = background()
    Xe, ye = explained_rows()
    cases = local_cases()
    Xc = cases.set_index(ID_COL)[FEATURES]
    _, X_test, _, y_test = load_data()
    timing = {}

    t = time.time()
    sv = shap_explain(f, Xe, SHAP_PERMUTATIONS, bg)
    p = f(Xe)
    np.savez_compressed(d / "shap_global.npz", values=sv.values, base=sv.base_values, data=Xe.to_numpy(dtype=float),
                        ids=Xe.index.to_numpy(), y=ye.to_numpy(), proba=p, background_ids=bg.index.to_numpy())
    timing["shap_global_s"] = round(time.time() - t, 1)
    timing["shap_additivity_max_error"] = float(np.abs(sv.base_values + sv.values.sum(1) - p).max())
    log(f"{name}: SHAP global {len(Xe)} rows ({timing['shap_global_s']}s, additivity error "
        f"{timing['shap_additivity_max_error']:.1e})")

    t = time.time()
    svc = shap_explain(f, Xc, SHAP_PERMUTATIONS_LOCAL, bg)
    np.savez_compressed(d / "shap_cases.npz", values=svc.values, base=svc.base_values, data=Xc.to_numpy(dtype=float),
                        ids=Xc.index.to_numpy(), cases=cases["case"].to_numpy(), proba=f(Xc))
    timing["shap_cases_s"] = round(time.time() - t, 1)
    log(f"{name}: SHAP local cases ({timing['shap_cases_s']}s)")

    t = time.time()
    permutation_importance(f, X_test, y_test).to_csv(d / "perm_importance.csv", index=False)
    timing["perm_importance_s"] = round(time.time() - t, 1)
    log(f"{name}: permutation importance ({timing['perm_importance_s']}s)")

    t = time.time()
    w1, m1 = lime_explain(lime_explainer(SEED), f, Xe.iloc[:N_LIME], "global")
    w2, m2 = lime_explain(lime_explainer(SEED), f, Xc, "cases")
    w1.to_csv(d / "lime_global.csv", index=False)
    w2.to_csv(d / "lime_cases.csv", index=False)
    pd.concat([m1, m2]).to_csv(d / "lime_meta.csv", index=False)
    timing["lime_s"] = round(time.time() - t, 1)
    log(f"{name}: LIME {len(m1)} + {len(m2)} explanations ({timing['lime_s']}s), "
        f"median local R2 {m1['lime_r2'].median():.3f}")

    (d / "timing.json").write_text(json.dumps(timing, indent=2))


# ------------------------------------------------------------------ exact TreeSHAP reference
def reference() -> None:
    import shap
    from preprocessing import original_feature
    bg = background()
    Xe, _ = explained_rows()
    for name in ("tree", "rf"):
        t = time.time()
        pipe = bundle(name)["pipeline"]
        prep, clf = pipe[:-1], pipe[-1]
        te = shap.TreeExplainer(clf, data=prep.transform(bg), feature_perturbation="interventional",
                                model_output="probability")
        vals = np.asarray(te.shap_values(prep.transform(Xe)))
        if vals.ndim == 3:                              # (rows, columns, classes) -> class 1
            vals = vals[..., 1] if vals.shape[-1] == 2 else vals[1]
        cols = list(prep.get_feature_names_out())
        agg = pd.DataFrame(vals, columns=cols).T.groupby(lambda c: original_feature(c)).sum().T[FEATURES]
        base = np.ravel(te.expected_value)[-1]
        err = float(np.abs(base + agg.to_numpy().sum(1) - pipe.predict_proba(Xe)[:, 1]).max())
        np.savez_compressed(out_dir(f"posthoc/{name}") / "shap_tree_exact.npz", values=agg.to_numpy(), base=base,
                            ids=Xe.index.to_numpy())
        log(f"{name}: exact interventional TreeSHAP ({time.time() - t:.0f}s, additivity error {err:.1e})")


# ------------------------------------------------------------------ summary tables and figures
SHORT = {"logreg": "LR", "tree": "DT", "lda": "LDA", "rf": "RF", "svm": "SVM", "mlp": "MLP"}


def load_shap(name: str, kind: str = "global") -> dict:
    with np.load(out_dir(f"posthoc/{name}") / f"shap_{kind}.npz", allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def importance_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    from scipy.stats import spearmanr
    from explain_common import FEATURE_GROUP
    rows, grows = [], []
    for m in MAIN_MODELS:
        s = load_shap(m)
        v, data = s["values"], s["data"]
        mean_abs = np.abs(v).mean(0)
        perm = pd.read_csv(out_dir(f"posthoc/{m}") / "perm_importance.csv").set_index("feature")
        lime = pd.read_csv(out_dir(f"posthoc/{m}") / "lime_global.csv")
        lime_abs = lime.assign(a=lime["weight"].abs()).groupby("feature")["a"].mean()
        for j, f in enumerate(FEATURES):
            used = np.ptp(data[:, j]) > 0 and np.ptp(v[:, j]) > 0    # NaN = the model never uses it
            direction = spearmanr(data[:, j], v[:, j]).statistic if used else np.nan
            rows.append({"model": m, "feature": f, "group": FEATURE_GROUP[f], "shap_mean_abs": mean_abs[j],
                         "shap_share": mean_abs[j] / mean_abs.sum(), "shap_direction": direction,
                         "perm_auc_drop": perm.loc[f, "auc_drop"], "perm_auc_drop_std": perm.loc[f, "auc_drop_std"],
                         "lime_mean_abs": lime_abs.get(f, 0.0)})
        for g, feats in GROUPS.items():
            idx = [FEATURES.index(f) for f in feats]
            grows.append({"model": m, "group": g, "mean_abs": float(np.abs(v[:, idx].sum(1)).mean())})
    imp = pd.DataFrame(rows)
    for col, rk in [("shap_mean_abs", "shap_rank"), ("perm_auc_drop", "perm_rank"), ("lime_mean_abs", "lime_rank")]:
        imp[rk] = imp.groupby("model")[col].rank(ascending=False, method="min").astype(int)
    grp = pd.DataFrame(grows)
    grp["share"] = grp["mean_abs"] / grp.groupby("model")["mean_abs"].transform("sum")
    return imp, grp


def estimator_check() -> pd.DataFrame:
    """Permutation SHAP (10 passes) vs exact interventional TreeSHAP, same background and rows."""
    from scipy.stats import spearmanr
    rows = []
    for m in ("tree", "rf"):
        p = out_dir(f"posthoc/{m}") / "shap_tree_exact.npz"
        if not p.exists():
            continue
        approx = load_shap(m)["values"]
        with np.load(p) as z:
            exact = z["values"]
        r = [np.corrcoef(a, e)[0, 1] for a, e in zip(approx, exact)]
        ga, ge = np.abs(approx).mean(0), np.abs(exact).mean(0)
        top = lambda x: set(np.argsort(-x)[:5])  # noqa: E731
        rows.append({"model": m, "rows": len(exact), "per_row_corr_median": float(np.median(r)),
                     "per_row_corr_min": float(np.min(r)),
                     "mean_abs_error_vs_mean_abs_shap": float(np.abs(approx - exact).mean() / np.abs(exact).mean()),
                     "global_rank_spearman": float(spearmanr(ga, ge).statistic),
                     "global_top5_overlap": len(top(ga) & top(ge)) / 5})
    return pd.DataFrame(rows)


def lime_fidelity() -> pd.DataFrame:
    rows = []
    for m in MAIN_MODELS:
        meta = pd.read_csv(out_dir(f"posthoc/{m}") / "lime_meta.csv")
        g = meta[meta["set"] == "global"]
        rows.append({"model": m, "n": len(g), "lime_r2_median": g["lime_r2"].median(),
                     "lime_r2_q25": g["lime_r2"].quantile(0.25), "lime_r2_q75": g["lime_r2"].quantile(0.75),
                     "share_r2_below_0.3": (g["lime_r2"] < 0.3).mean(),
                     "surrogate_vs_model_mae": (g["lime_local_pred"] - g["model_proba"]).abs().mean()})
    return pd.DataFrame(rows)


def heatmap(ax, values: pd.DataFrame, fmt, bold: pd.DataFrame | None = None, vmax=None):
    from matplotlib.colors import LinearSegmentedColormap
    from eda import INK, SURFACE
    cmap = LinearSegmentedColormap.from_list("seq", ["#f7f7f5", "#cde2fb", "#6da7ec", "#2a78d6", "#184f95"])
    vmax = vmax or values.to_numpy().max()
    ax.imshow(values.to_numpy(), cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    for (i, j), v in np.ndenumerate(values.to_numpy()):
        heavy = bold is not None and bool(bold.iat[i, j])
        ax.text(j, i, fmt(v), ha="center", va="center", fontsize=8.5, fontweight="bold" if heavy else "normal",
                color=SURFACE if v > 0.55 * vmax else INK)
    ax.set_xticks(range(values.shape[1]), [SHORT.get(c, c) for c in values.columns])
    ax.set_yticks(range(values.shape[0]), values.index)
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def importance_figures(imp: pd.DataFrame, grp: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    from eda import INK2
    share = imp.pivot(index="feature", columns="model", values="shap_share")[MAIN_MODELS]
    order = share.mean(axis=1).sort_values(ascending=False).index
    rank = imp.pivot(index="feature", columns="model", values="shap_rank")[MAIN_MODELS].loc[order]
    fig, ax = plt.subplots(figsize=(7.5, 9.5))
    heatmap(ax, share.loc[order], lambda v: f"{v:.0%}" if v >= 0.005 else "<1%", bold=rank <= 5)
    ax.set_title("Share of each model's total |SHAP| (bold = model's top 5)")
    fig.text(0.01, -0.02, "Permutation SHAP on 200 test clients, same 50-row training background for every model. "
             "Shares (not raw values) because\nthe models' probability scales differ.", fontsize=8.5, color=INK2)
    save_fig(fig, "xai_shap_importance.png")

    g = grp.pivot(index="group", columns="model", values="share")[MAIN_MODELS]
    g = g.loc[g.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    heatmap(ax, g, lambda v: f"{v:.0%}")
    ax.set_title("Share of total |SHAP| by feature group (signed SHAP summed within a group first)")
    save_fig(fig, "xai_shap_groups.png")


def beeswarms() -> None:
    import matplotlib.pyplot as plt
    import shap
    for m in ("rf", "tree"):
        s = load_shap(m)
        ex = shap.Explanation(values=s["values"], base_values=s["base"], data=s["data"], feature_names=FEATURES)
        plt.figure()
        shap.plots.beeswarm(ex, max_display=12, show=False)
        fig = plt.gcf()
        fig.set_size_inches(8.5, 6)
        fig.axes[0].set_title(f"{label(m)}: SHAP values on 200 test clients (impact on P(default))", fontsize=11)
        save_fig(fig, f"xai_shap_beeswarm_{m}.png")


def case_cards() -> pd.DataFrame:
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from eda import DIVERGING, INK, INK2, SURFACE
    cases = local_cases().set_index("case")
    shap_c = {m: load_shap(m, "cases") for m in MAIN_MODELS}
    lime_c = {m: pd.read_csv(out_dir(f"posthoc/{m}") / "lime_cases.csv") for m in MAIN_MODELS}
    tops = []
    for i, (case, row) in enumerate(cases.iterrows()):
        cid = row[ID_COL]
        S = pd.DataFrame({m: shap_c[m]["values"][i] for m in MAIN_MODELS}, index=FEATURES)
        L = pd.DataFrame({m: lime_c[m][lime_c[m][ID_COL] == cid].set_index("feature")["weight"] for m in MAIN_MODELS}
                         ).reindex(FEATURES).fillna(0.0)
        norm_s = S.abs() / S.abs().sum()
        feats = norm_s.mean(axis=1).sort_values(ascending=False).index[:8]
        for m in MAIN_MODELS:
            tops.append({"case": case, ID_COL: cid, "model": m,
                         "shap_top3": ", ".join(S[m].abs().sort_values(ascending=False).index[:3]),
                         "lime_top3": ", ".join(L[m].abs().sort_values(ascending=False).index[:3]),
                         "proba": row[f"proba_{m}"], "pred": row[f"pred_{m}"]})
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        for ax, M, title, fmt in [(axes[0], S, "SHAP (change in P(default))", "{:+.3f}"),
                                  (axes[1], L, "LIME weight (local linear surrogate)", "{:+.3f}")]:
            Mv = M.loc[feats]
            scaled = Mv / Mv.abs().max().replace(0, 1)          # colour scaled within each model
            ax.imshow(scaled.to_numpy(), cmap=DIVERGING, norm=TwoSlopeNorm(0, -1, 1), aspect="auto")
            for (r, c), v in np.ndenumerate(Mv.to_numpy()):
                ax.text(c, r, fmt.format(v), ha="center", va="center", fontsize=8,
                        color=SURFACE if abs(scaled.iat[r, c]) > 0.6 else INK)
            cols = [f"{SHORT[m]}\nP={row[f'proba_{m}']:.2f}\n{'default' if row[f'pred_{m}'] else 'no def.'}"
                    for m in MAIN_MODELS]
            ax.set_xticks(range(len(cols)), cols, fontsize=8)
            ax.set_yticks(range(len(feats)), [describe_value(f, row[f]) for f in feats], fontsize=8.5)
            ax.set_title(title, fontsize=10)
            ax.tick_params(length=0)
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
        outcome = "DEFAULTED" if row[TARGET] == 1 else "did NOT default"
        fig.suptitle(f"Case {case}: client {cid} {outcome}.  Rule: {CASE_RULES[case]}", fontsize=10.5, x=0.01,
                     ha="left", color=INK)
        fig.text(0.01, -0.03, "Red pushes towards default, blue away from it. Colour is scaled within each model "
                 "(scales differ); numbers are the raw values.", fontsize=8.5, color=INK2)
        fig.tight_layout()
        save_fig(fig, f"xai_case_{case}.png")
    return pd.DataFrame(tops)


def summarize() -> None:
    from eda import set_style
    set_style()
    d = out_dir("posthoc")
    imp, grp = importance_tables()
    imp.to_csv(d / "global_importance.csv", index=False)
    grp.to_csv(d / "group_importance.csv", index=False)
    est = estimator_check()
    est.to_csv(d / "estimator_check.csv", index=False)
    fid = lime_fidelity()
    fid.to_csv(d / "lime_fidelity.csv", index=False)
    importance_figures(imp, grp)
    beeswarms()
    tops = case_cards()
    tops.to_csv(d / "case_top_features.csv", index=False)

    print("\nTop 5 features by mean |SHAP| (share of total):")
    for m in MAIN_MODELS:
        t = imp[imp.model == m].nsmallest(5, "shap_rank")
        print(f"  {SHORT[m]:4s} " + ", ".join(f"{r.feature} {r.shap_share:.0%}" for r in t.itertuples()))
    print("\nTop 5 by permutation importance (test AUC drop):")
    for m in MAIN_MODELS:
        t = imp[imp.model == m].nsmallest(5, "perm_rank")
        print(f"  {SHORT[m]:4s} " + ", ".join(f"{r.feature} {r.perm_auc_drop:.3f}" for r in t.itertuples()))
    print("\nGroup shares of |SHAP|:\n" + grp.pivot(index="group", columns="model", values="share")[MAIN_MODELS]
          .rename(columns=SHORT).round(2).to_string())
    print("\nEstimator check (permutation SHAP vs exact TreeSHAP):\n" + est.round(3).to_string(index=False))
    print("\nLIME fidelity (local R^2 of the surrogate):\n" + fid.round(3).to_string(index=False))
    print("\nLocal cases, top 3 features:\n" + tops.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=MAIN_MODELS)
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    for m in args.models or []:
        compute(m)
    if args.reference:
        reference()
    if args.summarize:
        summarize()
