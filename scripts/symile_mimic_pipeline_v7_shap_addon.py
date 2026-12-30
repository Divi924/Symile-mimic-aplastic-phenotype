"""
Symile-MIMIC pipeline, v7 add-on: grouped SHAP and SHAP rank stability (Reviewer 3, point 9)
============================================================================================
Reuses the v4 script unchanged (cohort, ICD composite label, models, SHAP settings) and adds:

  G0  Correlation structure of the nine indices (Spearman) and the a-priori feature groups:
        Red-cell mass   = Hb, Hct, RBC
        Red-cell size   = MCV, MCH
        MCHC, RDW, WBC, Platelet count (single features)
      A data-driven check (average-linkage clustering on 1 - |rho|, cut at |rho| = 0.7) is
      printed beside it so the grouping can be justified in the paper.
  G1  Grouped SHAP on the v4 primary admission-level split (same models, same explanation
      sample as v4): for every admission, the SHAP values of the features in a group are
      summed (SHAP values are additive, so this is the group's attribution), then the mean
      absolute grouped value and its rank are reported for each model.
  G2  Grouped permutation importance (model-agnostic): the features of a group are permuted
      together in the test set and the drop in average precision is recorded (20 repeats).
  G3  Rank stability: the training patients are resampled with replacement (patient-level
      bootstrap, all admissions of a drawn patient kept), the models are refitted, and SHAP is
      recomputed on a fixed set of test admissions. For each feature and each group: median
      rank, 2.5th-97.5th percentile of rank, % of resamples ranked first and in the top three;
      agreement between resamples as mean pairwise Spearman correlation and Kendall's W.

Colab (after the v4 files are in /content):
    !python symile_mimic_pipeline_v7_shap_addon.py --input symile_mimic_data.csv \
        --diagnoses_icd diagnoses_icd.csv --v4 symile_mimic_pipeline_v4.py --outdir outputs_v7
Options: --n_boot 50 (rank-stability resamples), --stab_models "Gradient Boosting,XGBoost,
Logistic Regression,Random Forest", --n_perm 20, --no_svm (skip KernelSHAP for the SVM),
--fast (5 resamples, 3 permutations, 300 explained admissions).
"""
import argparse
import importlib.util
import itertools
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
RS = 42

GROUPS = {"Red-cell mass (Hb, Hct, RBC)": ["Hemoglobin", "Hematocrit", "Red Blood Cells"],
          "Red-cell size (MCV, MCH)": ["MCV", "MCH"],
          "MCHC": ["MCHC"], "RDW": ["RDW"], "WBC": ["White Blood Cells"],
          "Platelet count": ["Platelet Count"]}


def load_v4(path):
    spec = importlib.util.spec_from_file_location("v4", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def banner(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78, flush=True)


def group_shap(sv, feats):
    """sv: n x p SHAP matrix (columns in feats order) -> n x g grouped matrix."""
    idx = {f: i for i, f in enumerate(feats)}
    return np.column_stack([sv[:, [idx[f] for f in members]].sum(axis=1)
                            for members in GROUPS.values()])


def ranks_from_importance(imp):
    """imp: 1-D array; rank 1 = most important."""
    order = np.argsort(-np.asarray(imp))
    r = np.empty(len(imp), dtype=int)
    r[order] = np.arange(1, len(imp) + 1)
    return r


def kendalls_w(R):
    """R: m raters x n items matrix of ranks."""
    m, n = R.shape
    S = ((R.sum(axis=0) - m * (n + 1) / 2) ** 2).sum()
    return 12 * S / (m ** 2 * (n ** 3 - n))


def mean_pairwise_spearman(R):
    vals = [spearmanr(R[i], R[j])[0] for i, j in itertools.combinations(range(len(R)), 2)]
    return float(np.nanmean(vals)) if vals else np.nan


def summarise_ranks(R, names, model, level):
    rows = []
    for j, nm in enumerate(names):
        r = R[:, j]
        rows.append({"Model": model, "Level": level, "Feature_or_group": nm,
                     "Median_rank": float(np.median(r)),
                     "Rank_P2.5-P97.5": f"{np.percentile(r, 2.5):.0f}-{np.percentile(r, 97.5):.0f}",
                     "Ranked_first_%": round((r == 1).mean() * 100, 1),
                     "Top_three_%": round((r <= 3).mean() * 100, 1)})
    return rows


# ----------------------------------------------------------------------------
def g0_correlation(cc, v4, W):
    feats = v4.CORE9
    rho = cc[feats].corr(method="spearman")
    rho.index = rho.columns = [v4.SHORT[f] for f in feats]
    rho.round(3).to_csv(W("G0_spearman_matrix.csv"))
    print("Spearman correlation of the nine indices:\n" + rho.round(2).to_string())
    D = 1 - rho.abs().values
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), method="average")
    lab = fcluster(Z, t=0.3, criterion="distance")          # |rho| >= 0.7 within a group
    dd = {}
    for f, l in zip(rho.index, lab):
        dd.setdefault(l, []).append(f)
    print("\nData-driven groups (average linkage on 1-|rho|, cut at |rho| = 0.7): "
          + "; ".join("{" + ", ".join(v) + "}" for v in dd.values()))
    print("A-priori groups used below: " + "; ".join(GROUPS))
    pd.DataFrame([{"Group": g, "Members": ", ".join(v4.SHORT[f] for f in m)}
                  for g, m in GROUPS.items()]).to_csv(W("G0_feature_groups.csv"), index=False)


def g1_g2_primary(cc, v4, W, include_svm, n_perm, n_explain):
    feats = v4.CORE9
    y = cc["ICD_Any_Cytopenia"].astype(int)
    tr, te = train_test_split(np.arange(len(cc)), test_size=0.2, random_state=RS, stratify=y)
    Xtr, Xte, ytr, yte = cc[feats].iloc[tr], cc[feats].iloc[te], y.iloc[tr], y.iloc[te]
    models = v4.make_models(ytr)
    names = [m for m in v4.MODEL_ORDER if include_svm or m != "SVM (RBF)"]
    fitted = {n: models[n].fit(Xtr, ytr) for n in names}
    print(f"Primary admission-level split: train {len(tr)}, test {len(te)} "
          f"({int(yte.sum())} positive)")

    # G1 grouped SHAP
    rows_f, rows_g = [], []
    for name in names:
        t0 = time.time()
        sv, Xs = v4.compute_shap(name, fitted[name], Xtr, Xte.iloc[:n_explain] if n_explain
                                 else Xte, feats)
        sv = np.asarray(sv)
        mf = np.abs(sv).mean(0)
        G = group_shap(sv, feats)
        mg = np.abs(G).mean(0)
        sum_single = [np.abs(sv[:, [feats.index(f) for f in m]]).mean(0).sum()
                      for m in GROUPS.values()]
        for f, v, r in zip(feats, mf, ranks_from_importance(mf)):
            rows_f.append({"Model": name, "Feature": v4.SHORT[f], "Mean_abs_SHAP": round(v, 4),
                           "Rank": int(r)})
        for g, v, s, r in zip(GROUPS, mg, sum_single, ranks_from_importance(mg)):
            rows_g.append({"Model": name, "SHAP_scale": v4.SHAP_SCALE[name], "Group": g,
                           "Mean_abs_grouped_SHAP": round(v, 4),
                           "Share_of_total_%": round(v / mg.sum() * 100, 1),
                           "Sum_of_member_mean_abs_SHAP": round(s, 4),
                           "Grouped_rank": int(r), "Explained_admissions": len(Xs)})
        print(f"  grouped SHAP: {name} ({len(Xs)} admissions, {time.time()-t0:.0f} s)", flush=True)
    F = pd.DataFrame(rows_f); Gd = pd.DataFrame(rows_g)
    F.to_csv(W("G1_single_feature_SHAP_primary_split.csv"), index=False)
    Gd.to_csv(W("G1_grouped_SHAP_primary_split.csv"), index=False)
    print("\nGrouped SHAP (mean |sum of member SHAP values| per admission), primary split:")
    print(Gd.pivot(index="Group", columns="Model", values="Grouped_rank")
          .loc[list(GROUPS)].to_string())
    print("\nShare of total grouped attribution (%):")
    print(Gd.pivot(index="Group", columns="Model", values="Share_of_total_%")
          .loc[list(GROUPS)].to_string())

    # G2 grouped permutation importance
    rng = np.random.default_rng(RS)
    rows = []
    for name in names:
        base = average_precision_score(yte, v4.scores(name, fitted[name], Xte))
        for g, members in GROUPS.items():
            drops = []
            for _ in range(n_perm):
                Xp = Xte.copy()
                perm = rng.permutation(len(Xp))
                Xp[members] = Xte[members].values[perm]          # permute the group jointly
                drops.append(base - average_precision_score(yte, v4.scores(name, fitted[name], Xp)))
            rows.append({"Model": name, "Group": g, "Baseline_AP": round(base, 3),
                         "Mean_AP_drop": round(float(np.mean(drops)), 4),
                         "AP_drop_P2.5-P97.5": f"{np.percentile(drops,2.5):.4f} to {np.percentile(drops,97.5):.4f}",
                         "Repeats": n_perm})
        print(f"  grouped permutation: {name}", flush=True)
    P = pd.DataFrame(rows)
    P["Rank"] = P.groupby("Model")["Mean_AP_drop"].rank(ascending=False).astype(int)
    P.to_csv(W("G2_grouped_permutation_importance.csv"), index=False)
    print("\nGrouped permutation importance (mean drop in test-set AP), primary split:")
    print(P.pivot(index="Group", columns="Model", values="Mean_AP_drop")
          .loc[list(GROUPS)].round(3).to_string())
    return Xte


def g3_rank_stability(cc, v4, W, stab_models, n_boot, n_explain):
    feats = v4.CORE9
    y = cc["ICD_Any_Cytopenia"].astype(int)
    tr, te = train_test_split(np.arange(len(cc)), test_size=0.2, random_state=RS, stratify=y)
    train = cc.iloc[tr].reset_index(drop=True)
    Xte = cc[feats].iloc[te]
    Xexp = Xte.sample(n=min(n_explain, len(Xte)), random_state=RS)   # fixed explanation set
    pats = train["subject_id"].unique()
    rows_by_pat = train.groupby("subject_id").indices
    rng = np.random.default_rng(RS)
    Rf = {m: [] for m in stab_models}; Rg = {m: [] for m in stab_models}
    raw = []
    t0 = time.time()
    for b in range(n_boot):
        draw = rng.choice(pats, len(pats), replace=True)
        ix = np.concatenate([rows_by_pat[p] for p in draw])
        Xb, yb = train[feats].iloc[ix], train["ICD_Any_Cytopenia"].astype(int).iloc[ix]
        models = v4.make_models(yb)
        for name in stab_models:
            m = models[name].fit(Xb, yb)
            sv, _ = v4.compute_shap(name, m, Xb, Xexp, feats)
            sv = np.asarray(sv)
            mf = np.abs(sv).mean(0); mg = np.abs(group_shap(sv, feats)).mean(0)
            Rf[name].append(ranks_from_importance(mf)); Rg[name].append(ranks_from_importance(mg))
            raw.append({"Resample": b, "Model": name,
                        **{f"rank|{v4.SHORT[f]}": int(r) for f, r in zip(feats, Rf[name][-1])},
                        **{f"grouprank|{g}": int(r) for g, r in zip(GROUPS, Rg[name][-1])}})
        if (b + 1) % 5 == 0 or b == 0:
            print(f"  resample {b+1}/{n_boot} ({time.time()-t0:.0f} s)", flush=True)
    pd.DataFrame(raw).to_csv(W("G3_rank_stability_raw.csv"), index=False)
    rows, agree = [], []
    for name in stab_models:
        A, B = np.array(Rf[name]), np.array(Rg[name])
        rows += summarise_ranks(A, [v4.SHORT[f] for f in feats], name, "single feature")
        rows += summarise_ranks(B, list(GROUPS), name, "feature group")
        agree.append({"Model": name, "Resamples": len(A),
                      "Single_features_mean_pairwise_Spearman": round(mean_pairwise_spearman(A), 3),
                      "Single_features_Kendalls_W": round(kendalls_w(A), 3),
                      "Groups_mean_pairwise_Spearman": round(mean_pairwise_spearman(B), 3),
                      "Groups_Kendalls_W": round(kendalls_w(B), 3)})
    S = pd.DataFrame(rows); Ag = pd.DataFrame(agree)
    S.to_csv(W("G3_rank_stability_summary.csv"), index=False)
    Ag.to_csv(W("G3_rank_agreement.csv"), index=False)
    print("\nRank stability across patient-level bootstrap resamples of the training set:")
    print(S.to_string(index=False))
    print("\n" + Ag.to_string(index=False))

    # agreement between models (median ranks)
    med = S[S["Level"] == "single feature"].pivot(index="Feature_or_group", columns="Model",
                                                  values="Median_rank")
    print("\nSpearman correlation between models' median single-feature ranks:\n"
          + med.corr(method="spearman").round(2).to_string())


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="symile_mimic_data.csv")
    ap.add_argument("--diagnoses_icd", default="diagnoses_icd.csv")
    ap.add_argument("--v4", default="symile_mimic_pipeline_v4.py")
    ap.add_argument("--outdir", default="outputs_v7")
    ap.add_argument("--n_boot", type=int, default=50)
    ap.add_argument("--n_perm", type=int, default=20)
    ap.add_argument("--n_explain", type=int, default=1000,
                    help="admissions explained in the rank-stability resamples")
    ap.add_argument("--stab_models",
                    default="Gradient Boosting,XGBoost,Logistic Regression,Random Forest")
    ap.add_argument("--no_svm", action="store_true")
    ap.add_argument("--only", default="G0,G1,G3")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--no_zip", action="store_true")
    args, _ = ap.parse_known_args()
    if args.fast:
        args.n_boot, args.n_perm, args.n_explain = 5, 3, 300
    todo = set(args.only.split(","))
    stab_models = [m.strip() for m in args.stab_models.split(",") if m.strip()]

    os.makedirs(args.outdir, exist_ok=True)
    v4 = load_v4(args.v4)
    sys.stdout = v4.Tee(os.path.join(args.outdir, "run_log_v7.txt"))
    import shap, sklearn, xgboost
    print(f"Pipeline v7 add-on | python {sys.version.split()[0]} | numpy {np.__version__} | "
          f"pandas {pd.__version__} | scikit-learn {sklearn.__version__} | shap {shap.__version__} | "
          f"xgboost {xgboost.__version__} | n_boot={args.n_boot}, n_perm={args.n_perm}, "
          f"n_explain={args.n_explain}, svm={'no' if args.no_svm else 'yes'}, fast={args.fast}")
    W = lambda name: os.path.join(args.outdir, name)  # noqa: E731

    banner("SETUP: v4 cohort, ICD composite label")
    df = v4.load_data(args.input)
    df = v4.build_anc(df, args.outdir)
    df = v4.build_modified_label(df)
    cc = df[df[v4.CORE9].notna().all(axis=1)].copy().reset_index(drop=True)
    cc = v4.fit_final_clusters(cc, StandardScaler().fit_transform(cc[v4.CORE9]))
    cc = v4.add_icd_flags(cc, args.diagnoses_icd, args.outdir)
    print(f"Complete-case n={len(cc)}; composite positives={int(cc['ICD_Any_Cytopenia'].sum())}")

    if "G0" in todo:
        banner("G0: correlation structure and feature groups")
        g0_correlation(cc, v4, W)
    if "G1" in todo:
        banner("G1/G2: grouped SHAP and grouped permutation importance (primary split)")
        g1_g2_primary(cc, v4, W, not args.no_svm, args.n_perm, None)
    if "G3" in todo:
        banner(f"G3: SHAP rank stability over {args.n_boot} patient-level bootstrap resamples")
        g3_rank_stability(cc, v4, W, stab_models, args.n_boot, args.n_explain)

    banner("DONE")
    print(f"Outputs written to {os.path.abspath(args.outdir)}")
    sys.stdout.flush()
    if v4.in_colab() and not args.no_zip:
        import shutil
        z = shutil.make_archive(os.path.abspath(args.outdir) + "_results", "zip", args.outdir)
        try:
            from google.colab import files
            files.download(z)
        except Exception:
            print(f"Zip written to {z}. In a notebook cell run:\n"
                  f"  from google.colab import files; files.download('{z}')")


if __name__ == "__main__":
    main()
