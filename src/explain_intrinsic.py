"""Phase 3, intrinsic explanations of the three interpretable models (no post-hoc method needed).

    python src/explain_intrinsic.py            # ~3 min (200 bootstrap refits of LR and LDA on TRAIN)

Logistic Regression and LDA (outputs/explain/intrinsic/linear_coefficients.csv)
------------------------------------------------------------------------------
* Numeric inputs are standardized inside the pipeline, so each coefficient is the change in
  log-odds of default for a ONE STANDARD DEVIATION increase, other features held fixed.
  exp(coef) is the odds ratio per SD. The SD in original units is reported next to it.
* SEX is coded female vs male. EDUCATION and MARRIAGE are one-hot with ALL levels, so a single
  dummy's coefficient is not identified on its own (only differences are). We therefore report
  contrasts against a reference level: EDUCATION vs graduate school, MARRIAGE vs married.
  These are log-odds differences, not per-SD effects.
* Stability: the whole pipeline is refitted on 200 bootstrap resamples of the TRAINING set
  (the test set is not used). We report a 95% interval and the share of resamples in which the
  coefficient keeps the sign of the full-data fit. Wide intervals / sign flips on BILL_AMT* are
  expected: those six columns are highly correlated, so the model can trade weight between them.
* Same coefficients for the unaware and full_nodoc variants (point estimates), to check
  (a) what changes when SEX/AGE are hidden and (b) whether the 'EDUCATION = other' effect is an
  artifact of merging the undocumented codes 0/5/6 into 'other'.

Decision Tree (tree_rules.txt, tree_leaves.csv)
-----------------------------------------------
Every leaf as a plain-language rule, with its REAL default rate on the training rows that reach it
(the tree's own leaf values are class-weighted and overstate the rate), its decision at the frozen
threshold, and the same numbers on the test rows as a check that the rule generalizes.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.tree import export_text, plot_tree  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import EDUCATION_LABELS, FEATURES, MARRIAGE_LABELS, SEED, SEX_LABELS  # noqa: E402
from eda import INK, INK2, MUTED, SURFACE, set_style  # noqa: E402
from explain_common import MODEL_COLORS, bundle, load_data, out_dir, save_fig  # noqa: E402
from preprocessing import original_feature  # noqa: E402

N_BOOT = 200
CONTRASTS = {  # one-hot group -> reference level
    "EDUCATION": (1, EDUCATION_LABELS),
    "MARRIAGE": (1, MARRIAGE_LABELS),
}


# ------------------------------------------------------------------ linear models
def readable_coefficients(pipe) -> pd.Series:
    """Coefficient vector -> numeric per-SD effects + SEX + contrasts vs reference levels."""
    names = list(pipe[:-1].get_feature_names_out())
    coef = pd.Series(np.ravel(pipe[-1].coef_), index=names)
    out = {}
    for n in names:
        feat = original_feature(n)
        if feat == n:
            out[n] = coef[n]                                         # numeric, per SD
        elif feat == "SEX":
            out["SEX: female vs male"] = coef[n]
    for feat, (ref, labels) in CONTRASTS.items():
        for lvl, text in labels.items():
            if lvl != ref and f"{feat}_{lvl}" in coef:
                out[f"{feat}: {text} vs {labels[ref]}"] = coef[f"{feat}_{lvl}"] - coef[f"{feat}_{ref}"]
    return pd.Series(out)


def _refit(pipe, X, y, seed):
    idx = np.random.default_rng(seed).integers(0, len(X), len(X))
    return readable_coefficients(clone(pipe).fit(X.iloc[idx], y.iloc[idx]))


def linear_table() -> pd.DataFrame:
    X_train, _, y_train, _ = load_data()
    rows = []
    for name in ("logreg", "lda"):
        pipe = bundle(name)["pipeline"]
        full = readable_coefficients(pipe)
        boots = Parallel(n_jobs=2)(delayed(_refit)(pipe, X_train, y_train, SEED + b) for b in range(N_BOOT))
        B = pd.DataFrame(boots)[full.index]
        scaler = pipe.named_steps["prep"].named_transformers_["num"]
        sd = pd.Series(scaler.scale_, index=scaler.feature_names_in_)
        variants = {v: readable_coefficients(bundle(name, v)["pipeline"]) for v in ("unaware", "full_nodoc")}
        for term in full.index:
            rows.append({
                "model": name, "term": term, "feature": term.split(":")[0],
                "kind": "per SD" if term in sd.index else "contrast",
                "sd_original_units": float(sd.get(term, np.nan)),
                "coef": float(full[term]), "odds_ratio": float(np.exp(full[term])),
                "ci_low": float(B[term].quantile(0.025)), "ci_high": float(B[term].quantile(0.975)),
                "sign_stability": float((np.sign(B[term]) == np.sign(full[term])).mean()),
                "coef_unaware": float(variants["unaware"].get(term, np.nan)),
                "coef_nodoc": float(variants["full_nodoc"].get(term, np.nan)),
            })
        print(f"{name}: {len(full)} terms, {N_BOOT} bootstrap refits on TRAIN")
    t = pd.DataFrame(rows)
    t["ci_excludes_0"] = (t["ci_low"] > 0) | (t["ci_high"] < 0)
    t["rank_abs"] = t.groupby("model")["coef"].transform(lambda s: s.abs().rank(ascending=False)).astype(int)
    return t.sort_values(["model", "rank_abs"])


def coefficient_figure(t: pd.DataFrame) -> None:
    order = t[t.model == "logreg"].sort_values("coef", key=np.abs)["term"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(11, 9), sharey=True)
    for ax, name in zip(axes, ("logreg", "lda")):
        s = t[t.model == name].set_index("term").loc[order]
        color = MODEL_COLORS[name]
        ax.axvline(0, color=MUTED, lw=1)
        for i, (term, r) in enumerate(s.iterrows()):
            ax.plot([r.ci_low, r.ci_high], [i, i], color=color, lw=2, solid_capstyle="round", zorder=2)
            filled = bool(r.ci_excludes_0)
            ax.scatter(r.coef, i, s=40, color=color if filled else SURFACE, edgecolor=color, linewidth=1.6, zorder=3)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order, fontsize=8.5, color=INK)
        ax.set_title(f"{bundle(name)['label']}")
        ax.set_xlabel("Change in log-odds of default (per SD, or vs reference level)")
        ax.grid(axis="y", visible=False)
    fig.text(0.01, -0.02, "Dots: full-data fit. Whiskers: 95% interval over 200 bootstrap refits on the training set. "
             "Hollow dot: interval crosses 0 (sign not stable). Positive = raises the risk of default.",
             fontsize=8.5, color=INK2)
    fig.tight_layout()
    save_fig(fig, "xai_linear_coefficients.png")


# ------------------------------------------------------------------ decision tree
def _fmt(feat: str, v: float) -> str:
    return f"{v:,.0f}" if feat in ("LIMIT_BAL",) or feat.startswith(("BILL_AMT", "PAY_AMT")) else f"{v:g}"


def leaf_paths(clf, names) -> dict[int, list[tuple[str, str, float]]]:
    t = clf.tree_
    paths = {}

    def walk(node, conds):
        if t.children_left[node] == -1:
            paths[node] = conds
            return
        f, thr = names[t.feature[node]], t.threshold[node]
        walk(t.children_left[node], conds + [(f, "<=", thr)])
        walk(t.children_right[node], conds + [(f, ">", thr)])

    walk(0, [])
    return paths


def rule_text(conds) -> str:
    """Merge the conditions on each feature and write them for integers / categories."""
    bounds, cats = {}, {}
    for f, op, thr in conds:
        feat = original_feature(f)
        if feat != f:                                   # one-hot column, threshold 0.5
            level = int(f.rsplit("_", 1)[1])
            labels = {"SEX": SEX_LABELS, "EDUCATION": EDUCATION_LABELS, "MARRIAGE": MARRIAGE_LABELS}[feat]
            if feat == "SEX":
                cats[feat] = f"SEX = {labels[level] if op == '>' else labels[1]}"
            else:
                cats.setdefault(feat, []).append(("=" if op == ">" else "≠", labels[level]))
            continue
        lo, hi = bounds.get(f, (-np.inf, np.inf))
        if op == "<=":
            hi = min(hi, np.floor(thr))                 # integer features: x <= 1.5  ->  x <= 1
        else:
            lo = max(lo, np.floor(thr) + 1)             # x > 1.5  ->  x >= 2
        bounds[f] = (lo, hi)
    parts = []
    for f in FEATURES:
        if f in bounds:
            lo, hi = bounds[f]
            if np.isfinite(lo) and np.isfinite(hi):
                parts.append(f"{f} = {_fmt(f, lo)}" if lo == hi else f"{_fmt(f, lo)} ≤ {f} ≤ {_fmt(f, hi)}")
            elif np.isfinite(lo):
                parts.append(f"{f} ≥ {_fmt(f, lo)}")
            else:
                parts.append(f"{f} ≤ {_fmt(f, hi)}")
        if f in cats:
            c = cats[f]
            if isinstance(c, str):
                parts.append(c)
            else:
                eq = [lbl for op, lbl in c if op == "="]
                parts.append(f"{f} = {eq[0]}" if eq else f"{f} ≠ " + " / ".join(lbl for _, lbl in c))
    return " AND ".join(parts) if parts else "(all clients)"


def tree_outputs() -> pd.DataFrame:
    X_train, X_test, y_train, y_test = load_data()
    b = bundle("tree")
    pipe, thr = b["pipeline"], b["threshold"]
    prep, clf = pipe[:-1], pipe[-1]
    names = list(prep.get_feature_names_out())
    d = out_dir("intrinsic")
    (d / "tree_rules_raw.txt").write_text(export_text(clf, feature_names=names, decimals=1))

    paths = leaf_paths(clf, names)
    leaf_tr = pd.Series(clf.apply(prep.transform(X_train)), index=X_train.index)
    leaf_te = pd.Series(clf.apply(prep.transform(X_test)), index=X_test.index)
    rows = []
    for leaf, conds in paths.items():
        tr, te = y_train[leaf_tr == leaf], y_test[leaf_te == leaf]
        p_leaf = float(clf.tree_.value[leaf].ravel()[1] / clf.tree_.value[leaf].sum())
        rows.append({"leaf": leaf, "rule": rule_text(conds), "depth": len(conds),
                     "n_train": len(tr), "default_rate_train": float(tr.mean()),
                     "n_test": len(te), "default_rate_test": float(te.mean()) if len(te) else np.nan,
                     "tree_score": p_leaf, "decision": "default" if p_leaf >= thr else "no default"})
    leaves = pd.DataFrame(rows).sort_values("default_rate_train", ascending=False).reset_index(drop=True)
    leaves.insert(0, "rank", range(1, len(leaves) + 1))
    leaves.to_csv(d / "tree_leaves.csv", index=False)

    lines = [f"Decision Tree (depth {clf.get_depth()}, {clf.get_n_leaves()} leaves, threshold {thr:.2f}).",
             "Real default rates on the training rows reaching each leaf; test rates as a check.", ""]
    for _, r in leaves.iterrows():
        lines.append(f"{r['rank']:>2}. IF {r['rule']}\n    THEN {r['decision'].upper()}  |  train: {r['default_rate_train']:.0%} "
                     f"of {r['n_train']:,}  |  test: {r['default_rate_test']:.0%} of {r['n_test']:,}")
    (d / "tree_rules.txt").write_text("\n".join(lines) + "\n")

    imp = pd.Series(clf.feature_importances_, index=names).groupby(original_feature).sum().reindex(FEATURES).fillna(0)
    imp.sort_values(ascending=False).rename("gini_importance").to_csv(d / "tree_importance.csv")
    used = imp[imp > 0].index.tolist()
    print(f"tree: {clf.get_n_leaves()} leaves; uses {len(used)} of 23 features: {used}")
    return leaves


def tree_figures(leaves: pd.DataFrame) -> None:
    b = bundle("tree")
    # 1) the tree as a ranked rule list with REAL default rates
    n = len(leaves)
    fig, ax = plt.subplots(figsize=(11, 0.36 * n + 1.4))
    y = np.arange(n)[::-1]
    colors = ["#e34948" if d == "default" else "#2a78d6" for d in leaves["decision"]]
    ax.barh(y, leaves["default_rate_train"], color=colors, height=0.62, zorder=2)
    ax.scatter(leaves["default_rate_test"], y, marker="|", s=90, color=INK, zorder=3, label="test default rate")
    for yi, (_, r) in zip(y, leaves.iterrows()):
        ax.text(1.01, yi, f"{r['rule']}  (n={r['n_train']:,})", va="center", fontsize=7.5, color=INK,
                transform=ax.get_yaxis_transform())
    ax.axvline(load_data()[2].mean(), color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.set_xlim(0, 1)
    ax.set_yticks(y, [f"#{r}" for r in leaves["rank"]], fontsize=8)
    ax.set_xlabel("Default rate of training clients in the leaf")
    ax.set_title(f"Decision Tree as {n} rules (red = predicted default at t = {b['threshold']:.2f})")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8)
    fig.text(0.01, -0.01, "Dashed: overall default rate (22.1%).", fontsize=8.5, color=INK2)
    save_fig(fig, "xai_tree_rules.png")

    # 2) the top of the tree as a diagram (node values are class-weighted, see note)
    pipe = b["pipeline"]
    fig, ax = plt.subplots(figsize=(16, 7))
    plot_tree(pipe[-1], max_depth=2, feature_names=list(pipe[:-1].get_feature_names_out()),
              class_names=["no default", "default"], filled=True, impurity=False, rounded=True,
              proportion=True, precision=2, fontsize=9, ax=ax)
    fig.text(0.01, 0.0, "First three levels. Node 'value' = class-WEIGHTED proportions (balanced class weights), "
             "not real default rates; see the rule list for real rates.", fontsize=9, color=INK2)
    save_fig(fig, "xai_tree_top.png")


def main() -> None:
    set_style()
    d = out_dir("intrinsic")
    t = linear_table()
    t.to_csv(d / "linear_coefficients.csv", index=False)
    coefficient_figure(t)
    leaves = tree_outputs()
    tree_figures(leaves)
    show = t[t.model == "logreg"].head(8)[["term", "coef", "odds_ratio", "ci_low", "ci_high", "sign_stability"]]
    print("\nLogistic Regression, largest effects:\n" + show.round(3).to_string(index=False))
    edu = t[t.term.str.startswith("EDUCATION: other")][["model", "term", "coef", "coef_nodoc", "ci_low", "ci_high"]]
    print("\n'EDUCATION = other' contrast, full vs full_nodoc model:\n" + edu.round(3).to_string(index=False))
    print("\nTop tree rules:\n" + "\n".join((d / "tree_rules.txt").read_text().splitlines()[3:13]))


if __name__ == "__main__":
    main()
