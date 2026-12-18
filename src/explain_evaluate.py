"""Phase 3, part B: critical evaluation of the explanations produced in part A.

    python src/explain_evaluate.py --models logreg tree lda rf mlp   # re-runs for stability + faithfulness (~4 min)
    python src/explain_evaluate.py --models svm                      # slowest (~12 min): run in parallel
    python src/explain_evaluate.py --summarize                       # tables, figures, scorecard (~1 min)

Four questions, each answered with numbers per model (outputs/explain/evaluation/):

1. AGREEMENT  Do different methods and different models point to the same features?
   * Global, within a model: Spearman rank correlation and top-5 overlap (Jaccard) between SHAP,
     LIME, permutation importance and the model's intrinsic importance (|coefficients| for LR/LDA,
     Gini importance for the tree, MDI for the forest).
   * Global, across models: the same on mean |SHAP|.
   * Local: for each of the 100 clients explained by both, LIME vs SHAP top-5 overlap, rank
     correlation, top-1 match and sign agreement.
2. STABILITY  Does an explanation survive a re-run that should not matter?
   * SHAP with a different 50-row background (and permutation seed) on the same 100 clients.
   * LIME with a different random seed on the same 100 clients, and 10 seeds on the 6 local cases.
   * Bootstrap of the 200 explained clients: how certain is each feature's global rank?
   * Intrinsic: LR/LDA bootstrap coefficient intervals (part A) and 200 bootstrap refits of the
     tree (does the same structure come back?).
3. FAITHFULNESS  Do the features an explanation ranks first really drive the prediction?
   Deletion test on the 100 clients: remove the top-k features (k = 1..10) in the order given by
   SHAP, LIME, the global SHAP ranking, or at random, and measure how far P(default) moves AWAY
   from the model's decision. Features are ranked by their support for the predicted class.
   "Removing" uses two references: (a) 50 training rows not used by any SHAP run (marginal,
   like SHAP itself, so SHAP has a home advantage: report it), (b) the training median / mode
   (a single point, closer to neither method). AOPC = mean drop over k = 1..10.
   Plus LIME's own fidelity: R^2 of its local surrogate (part A).
4. DOMAIN SANITY  Do directions and the features used make sense for credit risk?
   Expected signs (a real delay raises risk, higher limit and larger payments lower it), the
   PAY_0 threshold shape, contradictory signs on collinear bill amounts, reliance on SEX / AGE /
   EDUCATION / MARRIAGE, and sign stability of the top linear terms.

Nothing here changes a model. Re-runs use TRAIN for references and the same TEST clients as part A.
"""
import argparse
import sys
import time
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CATEGORICAL, FEATURES, ID_COL, PAY_COLS, SEED  # noqa: E402
from explain_common import (N_LIME, SENSITIVE_FEATURES, SHAP_PERMUTATIONS, TOP_K, background, bundle,  # noqa: E402
                            explained_rows, label, load_data, local_cases, make_predict, out_dir, save_fig)
from explain_posthoc import SHORT, lime_explain, lime_explainer, load_shap, shap_explain  # noqa: E402
from models import MAIN_MODELS  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

K_DELETE = 10
N_RANDOM_ORDERS = 5
N_LIME_SEEDS = 10
N_RANK_BOOT = 1000
N_TREE_BOOT = 200
METHOD_COLORS = {"SHAP": "#2a78d6", "LIME": "#eb6834"}   # faithfulness curves


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def top(v: np.ndarray, k: int = TOP_K) -> set:
    return set(np.argsort(-np.abs(v), kind="stable")[:k])


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b)


def rho(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(spearmanr(a, b).statistic)


def lime_matrix(df: pd.DataFrame, ids) -> np.ndarray:
    return df.pivot_table(index=ID_COL, columns="feature", values="weight").reindex(index=ids, columns=FEATURES).fillna(0).to_numpy()


# ================================================================== re-runs (per model)
def compute(name: str) -> None:
    d = out_dir(f"evaluation/{name}")
    f = make_predict(name)
    Xe, _ = explained_rows()
    X100 = Xe.iloc[:N_LIME]
    Xc = local_cases().set_index(ID_COL)

    t = time.time()
    w, m = lime_explain(lime_explainer(SEED + 1), f, X100, "seed2")
    w.to_csv(d / "lime_seed2.csv", index=False)
    m.to_csv(d / "lime_seed2_meta.csv", index=False)
    frames = []
    for s in range(N_LIME_SEEDS):
        ws, _ = lime_explain(lime_explainer(SEED + 100 + s), f, Xc[FEATURES], "cases")
        frames.append(ws.assign(seed=s))
    pd.concat(frames).to_csv(d / "lime_cases_seeds.csv", index=False)
    log(f"{name}: LIME re-runs ({time.time() - t:.0f}s)")

    t = time.time()
    sv = shap_explain(f, X100, SHAP_PERMUTATIONS, background(seed=SEED + 1), seed=SEED + 1)
    np.savez_compressed(d / "shap_bg2.npz", values=sv.values, base=sv.base_values, ids=X100.index.to_numpy())
    log(f"{name}: SHAP with a second background ({time.time() - t:.0f}s)")

    t = time.time()
    deletion(name, f, X100).to_csv(d / "deletion.csv", index=False)
    log(f"{name}: deletion test ({time.time() - t:.0f}s)")


N_LARGE_BACKGROUND = 200


def large_background(name: str) -> None:
    """Reference SHAP run with a 4x larger background (200 TRAIN rows) on the same 100 clients.

    The 50-row backgrounds are small samples: their share of late payers differs from the population.
    Comparing both 50-row runs with this larger one shows which global ranks are background noise.
    Skipped for the SVM by default (it would take ~30 min).
    """
    d = out_dir(f"evaluation/{name}")
    X100 = explained_rows()[0].iloc[:N_LIME]
    t = time.time()
    sv = shap_explain(make_predict(name), X100, SHAP_PERMUTATIONS, background(N_LARGE_BACKGROUND, seed=SEED + 3),
                      seed=SEED + 3)
    np.savez_compressed(d / "shap_bg_large.npz", values=sv.values, base=sv.base_values, ids=X100.index.to_numpy())
    log(f"{name}: SHAP with a {N_LARGE_BACKGROUND}-row background ({time.time() - t:.0f}s)")


def deletion(name: str, f, X: pd.DataFrame) -> pd.DataFrame:
    s_all = load_shap(name)
    if not (s_all["ids"][:len(X)] == X.index.to_numpy()).all():
        raise RuntimeError("explained rows changed since part A")
    shap_vals = s_all["values"][:len(X)]
    lime_vals = lime_matrix(pd.read_csv(out_dir(f"posthoc/{name}") / "lime_global.csv"), X.index)
    global_order = np.argsort(-np.abs(s_all["values"]).mean(0), kind="stable")
    thr = bundle(name)["threshold"]
    ref_bg = background(seed=SEED + 2).to_numpy(dtype=float)       # not used by any SHAP run
    X_train = load_data()[0]
    ref_med = np.array(X_train.median(), dtype=float)     # writable copy
    for c in CATEGORICAL:
        ref_med[FEATURES.index(c)] = X_train[c].mode()[0]
    rng = np.random.default_rng(SEED)
    Xv = X.to_numpy(dtype=float)
    p0 = f(X)
    sgn = np.where(p0 >= thr, 1.0, -1.0)                            # +1: predicted default
    rows = []
    for i in range(len(Xv)):
        orders = {"SHAP": np.argsort(-(sgn[i] * shap_vals[i]), kind="stable"),
                  "LIME": np.argsort(-(sgn[i] * lime_vals[i]), kind="stable"),
                  "Global SHAP order": global_order}
        for r in range(N_RANDOM_ORDERS):
            orders[f"Random#{r}"] = rng.permutation(len(FEATURES))
        bg_batch, med_batch, meta = [], [], []
        for oname, order in orders.items():
            for k in range(1, K_DELETE + 1):
                idx = order[:k]
                Z = np.repeat(Xv[i][None, :], len(ref_bg), axis=0)
                Z[:, idx] = ref_bg[:, idx]
                bg_batch.append(Z)
                z = Xv[i].copy()
                z[idx] = ref_med[idx]
                med_batch.append(z)
                meta.append((oname.split("#")[0], k))
        pb = f(np.vstack(bg_batch)).reshape(len(meta), len(ref_bg)).mean(axis=1)
        pm = f(np.vstack(med_batch))
        for (oname, k), vb, vm in zip(meta, pb, pm):
            rows.append({ID_COL: X.index[i], "order": oname, "k": k,
                         "drop_bg": sgn[i] * (p0[i] - vb), "drop_median": sgn[i] * (p0[i] - vm)})
    return pd.DataFrame(rows).groupby([ID_COL, "order", "k"], as_index=False).mean()


# ================================================================== 1. agreement
def intrinsic_importance(name: str) -> pd.Series | None:
    from preprocessing import original_feature
    if name in ("logreg", "lda"):
        t = pd.read_csv(out_dir("intrinsic") / "linear_coefficients.csv")
        t = t[t["model"] == name]
        return t.assign(a=t["coef"].abs()).groupby("feature")["a"].max().reindex(FEATURES).fillna(0)
    if name == "tree":
        return pd.read_csv(out_dir("intrinsic") / "tree_importance.csv", index_col=0).iloc[:, 0].reindex(FEATURES).fillna(0)
    if name == "rf":
        pipe = bundle("rf")["pipeline"]
        s = pd.Series(pipe[-1].feature_importances_, index=pipe[:-1].get_feature_names_out())
        return s.groupby(original_feature).sum().reindex(FEATURES).fillna(0)
    return None


INTRINSIC_NAME = {"logreg": "|coefficient|", "lda": "|coefficient|", "tree": "Gini importance", "rf": "MDI importance"}


def method_vectors(imp: pd.DataFrame, name: str) -> dict[str, np.ndarray]:
    g = imp[imp["model"] == name].set_index("feature").loc[FEATURES]
    vec = {"SHAP": g["shap_mean_abs"].to_numpy(), "LIME": g["lime_mean_abs"].to_numpy(),
           "Permutation": g["perm_auc_drop"].to_numpy()}
    intr = intrinsic_importance(name)
    if intr is not None:
        vec["Intrinsic"] = intr.to_numpy()
    return vec


def method_agreement(imp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in MAIN_MODELS:
        vec = method_vectors(imp, m)
        for a, b in combinations(vec, 2):
            rows.append({"model": m, "pair": f"{a} vs {b}", "spearman": rho(vec[a], vec[b]),
                         "top5_jaccard": jaccard(top(vec[a]), top(vec[b])),
                         "same_top1": int(np.argmax(np.abs(vec[a])) == np.argmax(np.abs(vec[b])))})
    return pd.DataFrame(rows)


def model_agreement(imp: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    v = imp.pivot(index="feature", columns="model", values="shap_mean_abs").loc[FEATURES, MAIN_MODELS]
    r = pd.DataFrame(index=MAIN_MODELS, columns=MAIN_MODELS, dtype=float)
    j = r.copy()
    for a in MAIN_MODELS:
        for b in MAIN_MODELS:
            r.loc[a, b] = rho(v[a], v[b])
            j.loc[a, b] = jaccard(top(v[a].to_numpy()), top(v[b].to_numpy()))
    return r, j


def local_agreement() -> pd.DataFrame:
    rows = []
    for m in MAIN_MODELS:
        s = load_shap(m)
        S, ids = s["values"][:N_LIME], s["ids"][:N_LIME]
        L = lime_matrix(pd.read_csv(out_dir(f"posthoc/{m}") / "lime_global.csv"), ids)
        for i, cid in enumerate(ids):
            ts, tl = top(S[i]), top(L[i])
            common = sorted(ts & tl)
            rows.append({"model": m, ID_COL: cid, "top5_jaccard": jaccard(ts, tl),
                         "spearman_abs": rho(np.abs(S[i]), np.abs(L[i])),
                         "same_top1": int(np.argmax(np.abs(S[i])) == np.argmax(np.abs(L[i]))),
                         "sign_agreement_common": float(np.mean(np.sign(S[i][common]) == np.sign(L[i][common])))
                         if common else np.nan})
    return pd.DataFrame(rows)


def cross_model_local() -> pd.DataFrame:
    vals = {m: load_shap(m)["values"] for m in MAIN_MODELS}
    ids = load_shap(MAIN_MODELS[0])["ids"]
    rows = []
    for i, cid in enumerate(ids):
        pairs = [jaccard(top(vals[a][i]), top(vals[b][i])) for a, b in combinations(MAIN_MODELS, 2)]
        rows.append({ID_COL: cid, "mean_pairwise_top5_jaccard": float(np.mean(pairs))})
    return pd.DataFrame(rows)


# ================================================================== 2. stability
def stability() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    shap_rows, lime_rows, case_rows, glob_rows = [], [], [], []
    cases = local_cases()
    for m in MAIN_MODELS:
        d = out_dir(f"evaluation/{m}")
        s1 = load_shap(m)
        S1, ids = s1["values"][:N_LIME], s1["ids"][:N_LIME]
        with np.load(d / "shap_bg2.npz") as z:
            S2 = z["values"]
        for i, cid in enumerate(ids):
            shap_rows.append({"model": m, ID_COL: cid, "top5_jaccard": jaccard(top(S1[i]), top(S2[i])),
                              "spearman_abs": rho(np.abs(S1[i]), np.abs(S2[i]))})
        L1 = lime_matrix(pd.read_csv(out_dir(f"posthoc/{m}") / "lime_global.csv"), ids)
        L2 = lime_matrix(pd.read_csv(d / "lime_seed2.csv"), ids)
        for i, cid in enumerate(ids):
            lime_rows.append({"model": m, ID_COL: cid, "top5_jaccard": jaccard(top(L1[i]), top(L2[i])),
                              "spearman_abs": rho(np.abs(L1[i]), np.abs(L2[i]))})
        g1, g2 = np.abs(S1).mean(0), np.abs(S2).mean(0)
        l1, l2 = np.abs(L1).mean(0), np.abs(L2).mean(0)
        row = {"model": m, "shap_global_spearman": rho(g1, g2), "shap_global_top5_jaccard": jaccard(top(g1), top(g2)),
               "lime_global_spearman": rho(l1, l2), "lime_global_top5_jaccard": jaccard(top(l1), top(l2))}
        big = d / "shap_bg_large.npz"
        if big.exists():
            with np.load(big) as z:
                gl = np.abs(z["values"]).mean(0)
            row.update({"bg1_vs_large_spearman": rho(g1, gl), "bg2_vs_large_spearman": rho(g2, gl),
                        "bg1_vs_large_top5_jaccard": jaccard(top(g1), top(gl)),
                        "bg2_vs_large_top5_jaccard": jaccard(top(g2), top(gl))})
        glob_rows.append(row)
        seeds = pd.read_csv(d / "lime_cases_seeds.csv")
        for _, c in cases.iterrows():
            W = [lime_matrix(seeds[seeds["seed"] == s], [c[ID_COL]])[0] for s in range(N_LIME_SEEDS)]
            tops1 = [int(np.argmax(np.abs(w))) for w in W]
            pair_j = [jaccard(top(a), top(b)) for a, b in combinations(W, 2)]
            case_rows.append({"model": m, "case": c["case"], ID_COL: c[ID_COL],
                              "mean_pairwise_top5_jaccard": float(np.mean(pair_j)),
                              "min_pairwise_top5_jaccard": float(np.min(pair_j)),
                              "top1_modal_share": max(tops1.count(t) for t in set(tops1)) / N_LIME_SEEDS,
                              "top1_modal_feature": FEATURES[max(set(tops1), key=tops1.count)]})
    return pd.DataFrame(shap_rows), pd.DataFrame(lime_rows), pd.DataFrame(case_rows), pd.DataFrame(glob_rows)


def rank_bootstrap() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for m in MAIN_MODELS:
        V = np.abs(load_shap(m)["values"])
        idx = rng.integers(0, len(V), size=(N_RANK_BOOT, len(V)))
        imp_b = V[idx].mean(axis=1)                                   # (boot, features)
        ranks = (-imp_b).argsort(axis=1).argsort(axis=1) + 1
        full_rank = (-V.mean(0)).argsort().argsort() + 1
        for j, f in enumerate(FEATURES):
            rows.append({"model": m, "feature": f, "rank": int(full_rank[j]),
                         "rank_ci_low": int(np.percentile(ranks[:, j], 2.5)),
                         "rank_ci_high": int(np.percentile(ranks[:, j], 97.5)),
                         "p_top1": float((ranks[:, j] == 1).mean()), "p_top5": float((ranks[:, j] <= 5).mean())})
    return pd.DataFrame(rows)


def tree_stability() -> tuple[pd.DataFrame, dict]:
    from sklearn.base import clone
    from preprocessing import original_feature
    X_train, X_test, y_train, _ = load_data()
    b = bundle("tree")
    pipe, thr = b["pipeline"], b["threshold"]
    names = list(pipe[:-1].get_feature_names_out())
    base_imp = intrinsic_importance("tree").to_numpy()
    base_used = {FEATURES[j] for j in np.flatnonzero(base_imp > 0)}
    base_pred = (pipe.predict_proba(X_test)[:, 1] >= thr).astype(int)
    rng = np.random.default_rng(SEED)
    rows = []
    for r in range(N_TREE_BOOT):
        idx = rng.integers(0, len(X_train), len(X_train))
        mdl = clone(pipe).fit(X_train.iloc[idx], y_train.iloc[idx])
        clf = mdl[-1]
        imp = pd.Series(clf.feature_importances_, index=names).groupby(original_feature).sum().reindex(FEATURES).fillna(0)
        used = set(imp[imp > 0].index)
        rows.append({"refit": r, "root_feature": original_feature(names[clf.tree_.feature[0]]),
                     "used_jaccard": jaccard(used, base_used), "importance_spearman": rho(imp.to_numpy(), base_imp),
                     "uses_sensitive": int(bool(used & {"SEX", "AGE", "MARRIAGE"})),
                     "test_label_agreement": float(((mdl.predict_proba(X_test)[:, 1] >= thr).astype(int) == base_pred).mean())})
    t = pd.DataFrame(rows)
    summary = {"refits": N_TREE_BOOT, "root_is_PAY_0": float((t["root_feature"] == "PAY_0").mean()),
               "used_features_jaccard_median": float(t["used_jaccard"].median()),
               "importance_spearman_median": float(t["importance_spearman"].median()),
               "share_using_SEX_AGE_or_MARRIAGE": float(t["uses_sensitive"].mean()),
               "test_label_agreement_median": float(t["test_label_agreement"].median()),
               "test_label_agreement_min": float(t["test_label_agreement"].min())}
    return t, summary


def linear_stability() -> pd.DataFrame:
    t = pd.read_csv(out_dir("intrinsic") / "linear_coefficients.csv")
    rows = []
    for m, g in t.groupby("model", sort=False):
        top5 = g.nsmallest(5, "rank_abs")
        rows.append({"model": m, "terms": len(g), "ci_crosses_0": int((~g["ci_excludes_0"]).sum()),
                     "top5_terms": "; ".join(top5["term"]),
                     "top5_with_ci_crossing_0": "; ".join(top5.loc[~top5["ci_excludes_0"], "term"]) or "none",
                     "min_sign_stability_top5": float(top5["sign_stability"].min())})
    return pd.DataFrame(rows)


# ================================================================== 3. faithfulness
def faithfulness() -> tuple[pd.DataFrame, pd.DataFrame]:
    curves, summ = [], []
    rng = np.random.default_rng(SEED)
    for m in MAIN_MODELS:
        df = pd.read_csv(out_dir(f"evaluation/{m}") / "deletion.csv")
        c = df.groupby(["order", "k"], as_index=False)[["drop_bg", "drop_median"]].mean().assign(model=m)
        curves.append(c)
        aopc = df.groupby([ID_COL, "order"])[["drop_bg", "drop_median"]].mean().unstack("order")
        for base in ("drop_bg", "drop_median"):
            a = aopc[base]
            diff = (a["SHAP"] - a["LIME"]).to_numpy()
            boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(1000)]
            summ.append({"model": m, "reference": "background" if base == "drop_bg" else "median",
                         **{f"aopc_{o.split(' ')[0].lower()}": float(a[o].mean()) for o in a.columns},
                         "shap_minus_lime": float(diff.mean()),
                         "shap_minus_lime_ci_low": float(np.percentile(boots, 2.5)),
                         "shap_minus_lime_ci_high": float(np.percentile(boots, 97.5)),
                         "share_rows_shap_better": float((diff > 1e-9).mean()),
                         "share_rows_tie": float((np.abs(diff) <= 1e-9).mean()),
                         "share_rows_lime_better": float((diff < -1e-9).mean())})
    return pd.concat(curves, ignore_index=True), pd.DataFrame(summ)


# ================================================================== 4. domain sanity
def domain_sanity(imp: pd.DataFrame) -> pd.DataFrame:
    pdp = pd.read_csv(out_dir("pdp") / "pdp_summary.csv").set_index(["model", "feature"])
    lin = pd.read_csv(out_dir("intrinsic") / "linear_coefficients.csv")
    rows = []
    for m in MAIN_MODELS:
        g = imp[imp["model"] == m].set_index("feature")
        share, dirn = g["shap_share"], g["shap_direction"]

        def check(name, status, detail):
            rows.append({"model": m, "check": name, "status": status, "detail": detail})

        # PAY_* codes -2 / -1 / 0 are different kinds of "not late" (no use, paid in full, revolving),
        # not an ordinal scale, so the check compares actual delays (>= 1 month) with everything else.
        s = load_shap(m)
        delay = {}
        for c in PAY_COLS:
            j = FEATURES.index(c)
            late = s["data"][:, j] >= 1
            if late.sum() >= 5:
                delay[c] = s["values"][late, j].mean() - s["values"][~late, j].mean()
        used = [c for c in PAY_COLS if share[c] >= 0.02 and c in delay]
        bad = [c for c in used if delay[c] <= 0]
        check("A real payment delay raises risk (PAY_*)", "flag" if bad else "pass",
              ("violations: " + ", ".join(bad) + "; " if bad else "")
              + "late minus not-late mean SHAP: " + ", ".join(f"{c} {delay[c]:+.3f}" for c in used))
        ok = dirn["LIMIT_BAL"] < 0 and pdp.loc[(m, "LIMIT_BAL"), "spearman_value_vs_pd"] < 0
        check("Higher limit lowers risk (LIMIT_BAL)", "pass" if ok else "flag",
              f"SHAP direction {dirn['LIMIT_BAL']:+.2f}, PDP Spearman {pdp.loc[(m, 'LIMIT_BAL'), 'spearman_value_vs_pd']:+.2f}")
        bad = [f for f in g.index if f.startswith("PAY_AMT") and share[f] >= 0.02 and dirn[f] >= 0]
        check("Paying more lowers risk (PAY_AMT*)", "flag" if bad else "pass",
              "violations: " + ", ".join(bad) if bad else "all PAY_AMT* with share >= 2% lower the risk")
        p = pdp.loc[(m, "PAY_0")]
        ratio = p["pay0_jump_0_to_2"] / max(p["pay0_jump_-2_to_0"], 1e-9)
        check("PAY_0 effect starts at real delays (PDP)", "pass" if p["pay0_jump_0_to_2"] >= 3 * max(p["pay0_jump_-2_to_0"], 0) else "flag",
              f"rise -2 to 0: {p['pay0_jump_-2_to_0']:+.3f}, rise 0 to 2: {p['pay0_jump_0_to_2']:+.3f}"
              + (f" (ratio {ratio:.1f})" if p["pay0_jump_-2_to_0"] > 0 else ""))
        bills = [f for f in g.index if f.startswith("BILL_AMT") and share[f] >= 0.03 and not np.isnan(dirn[f])]
        signs = {np.sign(dirn[f]) for f in bills}
        check("No contradictory signs on correlated bill amounts", "flag" if len(signs) > 1 else "pass",
              ", ".join(f"{f} {dirn[f]:+.2f}" for f in bills) or "no BILL_AMT* with share >= 3%")
        top5 = g["shap_rank"].nsmallest(5).index
        sens_top = [f for f in top5 if f in SENSITIVE_FEATURES]
        check("No sensitive feature in the top 5", "flag" if sens_top else "pass",
              ", ".join(f"{f} (#{int(g.loc[f, 'shap_rank'])})" for f in sens_top) or "none")
        tot = share[SENSITIVE_FEATURES].sum()
        check("Sensitive features' share of |SHAP| below 10%", "review" if tot >= 0.10 else "pass",
              f"SEX+AGE+EDUCATION+MARRIAGE = {tot:.1%}")
        if m in ("logreg", "lda"):
            t = lin[lin["model"] == m].nsmallest(5, "rank_abs")
            unstable = t.loc[~t["ci_excludes_0"], "term"].tolist()
            check("Top-5 coefficients have a stable sign", "flag" if unstable else "pass",
                  "CI crosses 0: " + ", ".join(unstable) if unstable else "all five CIs exclude 0")
        else:
            check("Top-5 coefficients have a stable sign", "n/a", "no coefficients")
    return pd.DataFrame(rows)


# ================================================================== figures
def fig_agreement(meth: pd.DataFrame, r_models: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    from eda import INK2
    from explain_posthoc import heatmap
    pairs = ["SHAP vs LIME", "SHAP vs Permutation", "LIME vs Permutation", "SHAP vs Intrinsic",
             "LIME vs Intrinsic", "Permutation vs Intrinsic"]
    M = meth.pivot(index="model", columns="pair", values="spearman").reindex(index=MAIN_MODELS, columns=pairs)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
    heatmap(axes[0], M.rename(index=SHORT, columns=lambda c: c.replace(" vs ", "\nvs ")).fillna(0),
            lambda v: f"{v:.2f}" if v else "–", vmax=1)
    axes[0].set_title("Methods agree within each model? (Spearman, 23 features)", fontsize=10.5)
    axes[0].tick_params(axis="x", labelsize=8)
    heatmap(axes[1], r_models.rename(index=SHORT, columns=SHORT).astype(float), lambda v: f"{v:.2f}", vmax=1)
    axes[1].set_title("Models agree with each other? (Spearman of mean |SHAP|)", fontsize=10.5)
    fig.text(0.01, -0.03, "Intrinsic = |coefficients| (LR, LDA), Gini importance (DT), MDI importance (RF); "
             "none for SVM and MLP (–). 1 = identical ranking of the 23 features.", fontsize=8.5, color=INK2)
    fig.tight_layout()
    save_fig(fig, "xai_eval_agreement.png")


def fig_overlap(data: dict, title: str, fname: str, note: str) -> None:
    """Top-5 overlap is discrete (5, 4, 3, ... shared features), so show the share of clients at each level."""
    import matplotlib.pyplot as plt
    from eda import INK, INK2, SURFACE
    levels = [("5 of 5 shared", lambda k: k == 5), ("4 of 5", lambda k: k == 4), ("3 of 5", lambda k: k == 3),
              ("2 or fewer", lambda k: k <= 2)]
    colors = ["#104281", "#2a78d6", "#5598e7", "#86b6ef"]          # ordinal blue ramp, darker = more stable
    rows = []
    for m in MAIN_MODELS:
        for method, df in data.items():
            j = df.loc[df["model"] == m, "top5_jaccard"].dropna().to_numpy()
            k = np.rint(10 * j / (1 + j)).astype(int)                   # Jaccard k/(10-k) -> k shared features
            name = label(m) if len(data) == 1 else f"{label(m)} ({method})"
            rows.append((name, [float(np.mean(test(k))) for _, test in levels], float(k.mean())))
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(rows) + 1.3))
    for i, (name, shares, avg) in enumerate(rows):
        left = 0.0
        for (lvl, _), c, sh in zip(levels, colors, shares):
            ax.barh(i, sh, left=left, color=c, height=0.72, edgecolor=SURFACE, linewidth=1.5)
            if sh >= 0.08:
                ax.text(left + sh / 2, i, f"{sh:.0%}", ha="center", va="center", fontsize=8,
                        color=SURFACE if c in colors[:2] else INK)
            left += sh
        ax.text(1.01, i, f"avg {avg:.1f} of 5", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Share of the 100 clients")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=c, label=lv) for (lv, _), c in zip(levels, colors)],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=9, frameon=False)
    ax.set_title(title, fontsize=11, pad=28)
    fig.text(0.01, -0.02, note, fontsize=8.5, color=INK2)
    fig.tight_layout()
    save_fig(fig, fname)


def fig_faithfulness(curves: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from eda import INK2, MUTED
    style = {"SHAP": (METHOD_COLORS["SHAP"], "-", 2.2), "LIME": (METHOD_COLORS["LIME"], "-", 2.2),
             "Global SHAP order": ("#52514e", (0, (5, 2)), 1.6), "Random": (MUTED, (0, (1, 2)), 1.6)}
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True)
    for ax, m in zip(axes.ravel(), MAIN_MODELS):
        c = curves[curves["model"] == m]
        for o, (col, ls, lw) in style.items():
            s = c[c["order"] == o].sort_values("k")
            ax.plot(np.r_[0, s["k"]], np.r_[0, s["drop_bg"]], color=col, ls=ls, lw=lw)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title(label(m), fontsize=10.5)
        ax.set_xticks([0, 2, 4, 6, 8, 10])
    for ax in axes[1]:
        ax.set_xlabel("Number of top features removed (k)")
    for ax in axes[:, 0]:
        ax.set_ylabel("P(default) moved away\nfrom the decision")
    handles = [Line2D([0], [0], color=c, ls=ls, lw=lw, label=o) for o, (c, ls, lw) in style.items()]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.03), fontsize=9.5)
    fig.text(0.01, -0.02, "Deletion test on 100 test clients: features ranked by their support for the model's own decision "
             "are replaced by values from 50 training\nrows (not used by SHAP). Higher curve = the explanation found the "
             "features that really drive the decision. Scales differ by model.", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save_fig(fig, "xai_eval_faithfulness.png")


def fig_sanity(san: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from eda import INK, INK2
    status = {"pass": ("#0ca30c", "✓ pass"), "flag": ("#ec835a", "✗ flag"), "review": ("#fab219", "! review"),
              "n/a": ("#e1e0d9", "n/a")}
    checks = list(dict.fromkeys(san["check"]))
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(checks) + 1.2))
    for i, chk in enumerate(checks):
        for j, m in enumerate(MAIN_MODELS):
            s = san[(san["check"] == chk) & (san["model"] == m)]["status"].iloc[0]
            color, text = status[s]
            ax.add_patch(Rectangle((j + 0.04, i + 0.08), 0.92, 0.84, color=color, alpha=0.35 if s != "n/a" else 0.6, lw=0))
            ax.text(j + 0.5, i + 0.5, text, ha="center", va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, len(MAIN_MODELS))
    ax.set_ylim(len(checks), 0)
    ax.set_xticks(np.arange(len(MAIN_MODELS)) + 0.5, [label(m) for m in MAIN_MODELS], fontsize=9)
    ax.set_yticks(np.arange(len(checks)) + 0.5, checks, fontsize=9)
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.xaxis.tick_top()
    fig.text(0.01, -0.02, "Rules and numbers behind each cell: outputs/explain/evaluation/domain_sanity.csv. "
             "'review' = a judgement threshold, not an error.", fontsize=8.5, color=INK2)
    fig.tight_layout()
    save_fig(fig, "xai_eval_domain_sanity.png")


# ================================================================== summary
def summarize() -> None:
    from eda import set_style
    set_style()
    d = out_dir("evaluation")
    imp = pd.read_csv(out_dir("posthoc") / "global_importance.csv")

    meth = method_agreement(imp)
    r_models, j_models = model_agreement(imp)
    local = local_agreement()
    xlocal = cross_model_local()
    stab_shap, stab_lime, stab_cases, stab_glob = stability()
    ranks = rank_bootstrap()
    tree_t, tree_s = tree_stability()
    lin = linear_stability()
    curves, faith = faithfulness()
    san = domain_sanity(imp)
    fid = pd.read_csv(out_dir("posthoc") / "lime_fidelity.csv").set_index("model")

    for name, df in [("agreement_methods", meth), ("agreement_local_lime_vs_shap", local),
                     ("agreement_local_across_models", xlocal), ("stability_shap_rows", stab_shap),
                     ("stability_lime_rows", stab_lime), ("stability_lime_cases", stab_cases),
                     ("stability_global", stab_glob), ("rank_bootstrap", ranks), ("tree_refits", tree_t),
                     ("linear_stability", lin), ("faithfulness_curves", curves), ("faithfulness_summary", faith),
                     ("domain_sanity", san)]:
        df.to_csv(d / f"{name}.csv", index=False)
    r_models.to_csv(d / "agreement_models_spearman.csv")
    j_models.to_csv(d / "agreement_models_top5_jaccard.csv")
    pd.Series(tree_s).to_csv(d / "tree_stability_summary.csv", header=["value"])

    fb = faith[faith["reference"] == "background"].set_index("model")
    fm = faith[faith["reference"] == "median"].set_index("model")
    score = pd.DataFrame({
        "methods_agree (mean Spearman, SHAP vs others)": meth[meth["pair"].str.startswith("SHAP")].groupby("model")["spearman"].mean(),
        "LIME~SHAP local top-5 overlap (mean)": local.groupby("model")["top5_jaccard"].mean(),
        "SHAP stability, new background (mean top-5)": stab_shap.groupby("model")["top5_jaccard"].mean(),
        "LIME stability, new seed (mean top-5)": stab_lime.groupby("model")["top5_jaccard"].mean(),
        "LIME local R2 (median)": fid["lime_r2_median"],
        "AOPC SHAP (bg)": fb["aopc_shap"], "AOPC LIME (bg)": fb["aopc_lime"], "AOPC global (bg)": fb["aopc_global"],
        "AOPC random (bg)": fb["aopc_random"], "AOPC SHAP (median)": fm["aopc_shap"], "AOPC LIME (median)": fm["aopc_lime"],
        "AOPC random (median)": fm["aopc_random"],
        "domain flags": san[san["status"] == "flag"].groupby("model").size().reindex(MAIN_MODELS).fillna(0).astype(int),
        "domain reviews": san[san["status"] == "review"].groupby("model").size().reindex(MAIN_MODELS).fillna(0).astype(int),
    }).loc[MAIN_MODELS]
    score.to_csv(d / "scorecard.csv")
    (d / "scorecard.md").write_text(score.rename(index=SHORT).round(3).to_markdown() + "\n")

    fig_agreement(meth, r_models)
    fig_overlap({"SHAP": stab_shap, "LIME": stab_lime}, "Stability: how many of a client's top-5 features survive a re-run",
                "xai_eval_stability.png",
            "SHAP: same 100 clients with a different 50-row training background and permutation seed. "
            "LIME: same 100 clients with a different random seed.")
    fig_overlap({"LIME vs SHAP": local}, "Local agreement: how many top-5 features LIME and SHAP share for the same client",
                "xai_eval_local_agreement.png", "100 test clients per model, same model explained by both methods.")
    fig_faithfulness(curves)
    fig_sanity(san)

    pd.set_option("display.width", 220)
    print("\n=== SCORECARD ===\n" + score.rename(index=SHORT).round(3).T.to_string())
    print("\n=== Method agreement (Spearman) ===\n" + meth.pivot(index="model", columns="pair", values="spearman")
          .reindex(MAIN_MODELS).rename(index=SHORT).round(2).to_string())
    print("\n=== Model agreement (Spearman of mean |SHAP|) ===\n" + r_models.rename(index=SHORT, columns=SHORT).round(2).to_string())
    print(f"\nCross-model local agreement (SHAP top-5, mean over 15 model pairs): median "
          f"{xlocal['mean_pairwise_top5_jaccard'].median():.2f}")
    print("\n=== Local LIME vs SHAP (means over 100 clients) ===\n" + local.groupby("model")[["top5_jaccard", "spearman_abs",
          "same_top1", "sign_agreement_common"]].mean().reindex(MAIN_MODELS).rename(index=SHORT).round(2).to_string())
    print("\n=== Global stability ===\n" + stab_glob.set_index("model").rename(index=SHORT).round(2).to_string())
    print("\n=== LIME 10 seeds on the 6 cases (mean pairwise top-5 Jaccard) ===\n" +
          stab_cases.pivot(index="case", columns="model", values="mean_pairwise_top5_jaccard")[MAIN_MODELS]
          .rename(columns=SHORT).round(2).to_string())
    r = ranks[ranks["rank"] <= 6].sort_values(["model", "rank"])
    print("\n=== Rank uncertainty (bootstrap of 200 clients), top 6 per model ===")
    for m in MAIN_MODELS:
        t = r[r["model"] == m]
        print(f"  {SHORT[m]:4s} " + ", ".join(f"{x.feature} #{x.rank} [{x.rank_ci_low}-{x.rank_ci_high}]" for x in t.itertuples()))
    print("\n=== Tree refits (200 bootstrap) ===\n" + pd.Series(tree_s).round(3).to_string())
    print("\n=== Linear stability ===\n" + lin.to_string(index=False))
    print("\n=== Faithfulness (AOPC, k = 1..10) ===\n" + faith.round(4).to_string(index=False))
    print("\n=== Domain sanity ===\n" + san.pivot(index="check", columns="model", values="status")[MAIN_MODELS]
          .rename(columns=SHORT).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=MAIN_MODELS)
    ap.add_argument("--large-background", nargs="+", choices=MAIN_MODELS, default=[],
                    help="extra SHAP run with a 200-row background (reference for the stability check)")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    for mdl in args.models or []:
        compute(mdl)
    for mdl in args.large_background:
        large_background(mdl)
    if args.summarize:
        summarize()
