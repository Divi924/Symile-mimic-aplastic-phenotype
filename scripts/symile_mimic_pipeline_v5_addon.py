"""
Symile-MIMIC haematological phenotype pipeline - VERSION 5 ADD-ON (reviewer analyses)
=====================================================================================
Runs the additional analyses requested by the reviewers WITHOUT changing any v4
output. It imports symile_mimic_pipeline_v4.py (same folder, or --v4 <path>) and
reuses its functions, settings and seeds, so the main results are reproduced
first as a check and every new analysis starts from exactly the same cohort,
clusters, ICD flags and train/test split.

Analyses (each writes its own CSV to --outdir, default outputs_v5/):
  A. First-admission-only clustering (one admission per patient).
  B. Reduced / transformed feature sets (Hb only for red-cell mass, log WBC and
     platelets, sex-standardised Hb, and all three combined).
  C. Platelet-only comparators (logistic regression on platelet count; fixed
     rule platelets < 150) versus the six nine-index models on the v4 test split.
  D. Thresholds chosen on training data only (out-of-fold predictions; target
     sensitivity 80%) and evaluated on the held-out test set.
  E. Agreement of direct and derived ANC at the 0.5, 0.2 and 1.5 x10^9/L cut-offs.
  F. Drug/chemotherapy exclusion re-run with D70.2 added to the drug-induced list.
  G. Model selection by repeated CV on the TRAINING partition only.
  H. Patient-level bootstrap 95% CIs for test-set ROC-AUC and average precision,
     and for the differences GB - XGBoost and GB - platelet-only.

RUN
    python symile_mimic_pipeline_v5_addon.py --input symile_mimic_data.csv \
        --diagnoses_icd diagnoses_icd.csv --v4 symile_mimic_pipeline_v4.py
Runtime on a 2-core CPU: about 15-30 min (repeated CV with the SVM dominates).
"""
import argparse
import importlib.util
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (adjusted_rand_score, average_precision_score,
                             cohen_kappa_score, roc_auc_score, silhouette_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


def load_v4(path):
    spec = importlib.util.spec_from_file_location("v4", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def banner(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78, flush=True)


# ----------------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------------
def cluster_k3(df, feats, v4, X=None):
    """K = 3 K-means with v4 settings; canonical labels (0 near-normal, 2 lowest
    summed rank of Hb, WBC, PC, 1 the rest) using v4.canonical_mapping."""
    if X is None:
        X = StandardScaler().fit_transform(df[feats])
    km = KMeans(n_clusters=3, random_state=v4.RS, n_init=v4.N_INIT).fit(X)
    mp = v4.canonical_mapping(df, km.labels_)
    return pd.Series(km.labels_).map(mp).values, X


def silhouettes(X, rs, n_init, ks=(2, 3)):
    out = {}
    for k in ks:
        lab = KMeans(n_clusters=k, random_state=rs, n_init=n_init).fit_predict(X)
        out[f"Silhouette_K{k}"] = round(silhouette_score(X, lab, sample_size=min(len(X), 8000),
                                                         random_state=rs), 4)
    return out


VALIDITY_TARGETS = ["Modified_SAA_Phenotype", "ICD_Aplastic_Anemia_BMF",
                    "ICD_Myelodysplastic_Syndrome", "ICD_Pancytopenia",
                    "ICD_Neutropenia_Agranulocytosis", "ICD_Thrombocytopenia",
                    "ICD_Leukopenia_Lymphocytopenia", "ICD_Thrombocytopenia_HIT",
                    "ICD_Any_Cytopenia"]


def solution_summary(name, d, lab, main_lab, v4, X, extra=None):
    """One row describing a clustering solution: sizes, ARI with the main solution,
    Cluster 2 profile and Cluster 2 validity against the rule and ICD labels."""
    d = d.copy()
    d["_c"] = lab
    d["_f2"] = (d["_c"] == 2).astype(int)
    c2 = d[d["_c"] == 2]
    row = {"Analysis": name, "N_admissions": len(d), "N_patients": d["subject_id"].nunique(),
           "Sizes_C0_C1_C2": "/".join(str(int((d["_c"] == k).sum())) for k in (0, 1, 2)),
           "Cluster2_%": round(d["_f2"].mean() * 100, 1),
           "ARI_vs_main": round(adjusted_rand_score(main_lab, lab), 4),
           "Agreement_C2_vs_main_%": round(((main_lab == 2) == (lab == 2)).mean() * 100, 1)}
    for f in ["Hemoglobin", "White Blood Cells", "Platelet Count", "MCV", "RDW"]:
        row[f"C2_mean_{v4.SHORT.get(f, f)}"] = round(c2[f].mean(), 2)
    row["C2_MCV>100_%"] = round((c2["MCV"] > 100).mean() * 100, 1)
    row.update(silhouettes(X, v4.RS, v4.N_INIT))
    for t in VALIDITY_TARGETS:
        if t not in d.columns:
            continue
        s = d[[t, "_f2"]].dropna()
        tt, ff = s[t].astype(int).values, s["_f2"].values
        tp, fn = int(((ff == 1) & (tt == 1)).sum()), int(((ff == 0) & (tt == 1)).sum())
        fp, tn = int(((ff == 1) & (tt == 0)).sum()), int(((ff == 0) & (tt == 0)).sum())
        short = t.replace("ICD_", "").replace("Modified_SAA_Phenotype", "Rule")
        row[f"{short}_TP/N"] = f"{tp}/{tp+fn}"
        row[f"{short}_Sens_%"] = round(tp / (tp + fn) * 100, 1) if tp + fn else np.nan
        row[f"{short}_Spec_%"] = round(tn / (tn + fp) * 100, 1) if tn + fp else np.nan
        row[f"{short}_Fisher_p"] = fisher_exact([[tp, fp], [fn, tn]])[1] if tp + fn and tn + fp else np.nan
    if extra:
        row.update(extra)
    return row


def scores_for(name, model, X, v4):
    return v4.scores(name, model, X) if name in v4.MODEL_ORDER else model.predict_proba(X)[:, 1]


def platelet_lr():
    return Pipeline([("scaler", StandardScaler()),
                     ("clf", LogisticRegression(class_weight="balanced", max_iter=5000))])


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="symile_mimic_data.csv")
    ap.add_argument("--diagnoses_icd", default="diagnoses_icd.csv")
    ap.add_argument("--v4", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                 "symile_mimic_pipeline_v4.py"))
    ap.add_argument("--outdir", default="outputs_v5")
    ap.add_argument("--cv_repeats", type=int, default=3)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--target_sens", type=float, default=0.80)
    args, _ = ap.parse_known_args()

    os.makedirs(args.outdir, exist_ok=True)
    v4 = load_v4(args.v4)
    v4.OUTDIR = args.outdir
    sys.stdout = v4.Tee(os.path.join(args.outdir, "run_log_v5.txt"))
    import sklearn, xgboost, shap  # noqa: E401
    print(f"Pipeline v5 add-on | python {sys.version.split()[0]} | numpy {np.__version__} | "
          f"pandas {pd.__version__} | scikit-learn {sklearn.__version__} | "
          f"xgboost {xgboost.__version__} | shap {shap.__version__}")
    RS, CORE9 = v4.RS, v4.CORE9
    W = lambda name: os.path.join(args.outdir, name)  # noqa: E731

    # ------------------------------------------------------------------ setup
    banner("SETUP: reproduce the v4 cohort, clusters, ICD flags and split")
    df = v4.load_data(args.input)
    df = v4.build_anc(df, args.outdir)
    df = v4.build_modified_label(df)
    df_cc = df[df[CORE9].notna().all(axis=1)].copy().reset_index(drop=True)
    X9 = StandardScaler().fit_transform(df_cc[CORE9])
    df_cc = v4.fit_final_clusters(df_cc, X9)
    df_cc = v4.add_icd_flags(df_cc, args.diagnoses_icd, args.outdir)
    main_lab = df_cc["Cluster"].values
    sizes = [int((main_lab == k).sum()) for k in (0, 1, 2)]
    print(f"Complete-case n={len(df_cc)}; cluster sizes (0/1/2) = {sizes}")
    if sizes != [5555, 2423, 3591]:
        print("WARNING: cluster sizes differ from the v4 manuscript run (5555/2423/3591). "
              "Library versions may differ; interpret comparisons with care.")

    y = df_cc["ICD_Any_Cytopenia"].astype(int)
    idx = np.arange(len(df_cc))
    tr, te = train_test_split(idx, test_size=0.2, random_state=RS, stratify=y)

    # ------------------------------------------------- A + B. clustering checks
    banner("A/B: first-admission-only clustering and reduced / transformed feature sets")
    rows = [solution_summary("Main (v4): 9 indices, all admissions", df_cc, main_lab,
                             main_lab, v4, X9)]

    # A. first admission per patient
    d = df_cc.copy()
    d["_t"] = pd.to_datetime(d["admittime"], errors="coerce")
    first_idx = d.sort_values(["subject_id", "_t", "hadm_id"]).groupby("subject_id").head(1).index
    dA = df_cc.loc[first_idx].copy()
    labA, XA = cluster_k3(dA, CORE9, v4)
    rows.append(solution_summary("A. First admission per patient (re-clustered)", dA, labA,
                                 main_lab[first_idx], v4, XA))

    # B. feature-set variants
    dB = df_cc.copy()
    dB["log_WBC"] = np.log1p(dB["White Blood Cells"])
    dB["log_PC"] = np.log1p(dB["Platelet Count"])
    sex = dB["gender"].astype(str).str.upper().str[0]
    dB["Hb_sex_std"] = dB.groupby(sex)["Hemoglobin"].transform(lambda v: (v - v.mean()) / v.std())
    print("Sex counts used for Hb standardisation:", sex.value_counts().to_dict())
    rest = ["MCV", "MCH", "MCHC", "RDW"]
    variants = {
        "B1. Hb only for red-cell mass (drop Hct, RBC); 7 features":
            ["Hemoglobin", "White Blood Cells", "Platelet Count"] + rest,
        "B2. 9 indices, log WBC and log platelets":
            ["Hemoglobin", "Hematocrit", "Red Blood Cells", "log_WBC", "log_PC"] + rest,
        "B3. 9 indices, sex-standardised Hb":
            ["Hb_sex_std", "Hematocrit", "Red Blood Cells", "White Blood Cells",
             "Platelet Count"] + rest,
        "B4. Combined: sex-standardised Hb only, log WBC, log platelets; 7 features":
            ["Hb_sex_std", "log_WBC", "log_PC"] + rest,
    }
    for name, feats in variants.items():
        lab, Xv = cluster_k3(dB, feats, v4)
        rows.append(solution_summary(name, dB, lab, main_lab, v4, Xv,
                                     extra={"Features": ", ".join(feats)}))
        dB[f"Cluster_{name[:2]}"] = lab
    AB = pd.DataFrame(rows)
    AB.to_csv(W("A_B_clustering_robustness.csv"), index=False)
    show = ["Analysis", "N_admissions", "Sizes_C0_C1_C2", "ARI_vs_main", "Agreement_C2_vs_main_%",
            "C2_mean_Hb", "C2_mean_WBC", "C2_mean_PC", "C2_mean_MCV", "C2_MCV>100_%",
            "Silhouette_K2", "Silhouette_K3", "Rule_TP/N", "Aplastic_Anemia_BMF_TP/N",
            "Myelodysplastic_Syndrome_Sens_%", "Pancytopenia_Sens_%", "Any_Cytopenia_Sens_%"]
    print(AB[[c for c in show if c in AB.columns]].to_string(index=False))
    # cross-tab of main vs combined variant for transparency
    pd.crosstab(pd.Series(main_lab, name="Main_cluster"),
                pd.Series(dB["Cluster_B4"].values, name="B4_cluster")).to_csv(
        W("A_B_crosstab_main_vs_B4.csv"))

    # ------------------------------------------- C + H. models vs platelet-only
    banner("C/H: six models vs platelet-only comparators on the v4 test split; "
           "patient-level bootstrap CIs")
    perf, fitted, split = v4.fit_eval_split(df_cc, "ICD_Any_Cytopenia", CORE9, tr, te, "v5_check")
    Xtr, Xte, ytr, yte = split
    gb_ap = float(perf.set_index("Model").loc["Gradient Boosting", "PR_AUC"])
    print(f"Reproduction check: Gradient Boosting test AP = {gb_ap:.3f} (v4 manuscript: 0.594)")
    plr = platelet_lr().fit(Xtr[["Platelet Count"]], ytr)
    test_scores = {n: v4.scores(n, fitted[n], Xte) for n in v4.MODEL_ORDER}
    test_scores["Platelet-only logistic regression"] = plr.predict_proba(Xte[["Platelet Count"]])[:, 1]
    test_scores["Platelet count alone (lower = higher risk)"] = -Xte["Platelet Count"].values
    yv = yte.values
    rowsC = []
    for n, s in test_scores.items():
        rowsC.append({"Model": n, "ROC_AUC": round(roc_auc_score(yv, s), 3),
                      "Average_precision": round(average_precision_score(yv, s), 3)})
    # fixed rule PC < 150
    rule = (Xte["Platelet Count"].values < 150).astype(int)
    tp, fn = int(((rule == 1) & (yv == 1)).sum()), int(((rule == 0) & (yv == 1)).sum())
    fp, tn = int(((rule == 1) & (yv == 0)).sum()), int(((rule == 0) & (yv == 0)).sum())
    rowsC.append({"Model": "Fixed rule: platelets < 150 x10^9/L", "ROC_AUC": np.nan,
                  "Average_precision": np.nan, "Sensitivity_%": round(tp / (tp + fn) * 100, 1),
                  "Specificity_%": round(tn / (tn + fp) * 100, 1),
                  "PPV_%": round(tp / (tp + fp) * 100, 1), "Flagged_%": round(rule.mean() * 100, 1)})

    # H. patient-level bootstrap on the test set
    g = df_cc["subject_id"].values[te]
    ug = np.unique(g)
    pos_by_g = {k: np.where(g == k)[0] for k in ug}
    rng = np.random.default_rng(RS)
    names = list(test_scores.keys())
    boot = {n: {"roc": [], "ap": []} for n in names}
    diffs = {"GB - XGBoost": [], "GB - Platelet-only LR": [], "GB - Platelet count alone": []}
    for _ in range(args.n_boot):
        pick = rng.choice(ug, size=len(ug), replace=True)
        ii = np.concatenate([pos_by_g[k] for k in pick])
        yy = yv[ii]
        if yy.min() == yy.max():
            continue
        aps = {}
        for n in names:
            s = test_scores[n][ii]
            boot[n]["roc"].append(roc_auc_score(yy, s))
            aps[n] = average_precision_score(yy, s)
            boot[n]["ap"].append(aps[n])
        diffs["GB - XGBoost"].append(aps["Gradient Boosting"] - aps["XGBoost"])
        diffs["GB - Platelet-only LR"].append(aps["Gradient Boosting"] -
                                              aps["Platelet-only logistic regression"])
        diffs["GB - Platelet count alone"].append(aps["Gradient Boosting"] -
                                                  aps["Platelet count alone (lower = higher risk)"])
    for r in rowsC:
        n = r["Model"]
        if n in boot and boot[n]["ap"]:
            lo, hi = np.percentile(boot[n]["roc"], [2.5, 97.5])
            r["ROC_AUC_95CI"] = f"{lo:.3f}-{hi:.3f}"
            lo, hi = np.percentile(boot[n]["ap"], [2.5, 97.5])
            r["AP_95CI"] = f"{lo:.3f}-{hi:.3f}"
    C = pd.DataFrame(rowsC)
    C.to_csv(W("C_platelet_only_vs_models_test_split.csv"), index=False)
    print(C.to_string(index=False))
    H = pd.DataFrame([{"Difference_in_AP": k, "Point_estimate": round(float(
        {"GB - XGBoost": average_precision_score(yv, test_scores["Gradient Boosting"]) -
                         average_precision_score(yv, test_scores["XGBoost"]),
         "GB - Platelet-only LR": average_precision_score(yv, test_scores["Gradient Boosting"]) -
                                  average_precision_score(yv, test_scores["Platelet-only logistic regression"]),
         "GB - Platelet count alone": average_precision_score(yv, test_scores["Gradient Boosting"]) -
                                      average_precision_score(yv, test_scores["Platelet count alone (lower = higher risk)"])}[k]), 3),
        "Bootstrap_95CI": "{:.3f} to {:.3f}".format(*np.percentile(v, [2.5, 97.5])),
        "N_bootstrap": len(v)} for k, v in diffs.items()])
    H.to_csv(W("H_bootstrap_AP_differences.csv"), index=False)
    print(H.to_string(index=False))

    # ------------------------------------------- D. training-chosen thresholds
    banner(f"D: thresholds chosen on training data (out-of-fold), target sensitivity "
           f"{args.target_sens:.0%}, evaluated on the test set")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
    rowsD = []
    all_names = list(v4.MODEL_ORDER) + ["Platelet-only logistic regression"]
    for n in all_names:
        oof = np.zeros(len(Xtr))
        for a, b in skf.split(Xtr, ytr):
            if n in v4.MODEL_ORDER:
                m = v4.make_models(ytr.iloc[a])[n].fit(Xtr.iloc[a], ytr.iloc[a])
                oof[b] = v4.scores(n, m, Xtr.iloc[b])
            else:
                m = platelet_lr().fit(Xtr[["Platelet Count"]].iloc[a], ytr.iloc[a])
                oof[b] = m.predict_proba(Xtr[["Platelet Count"]].iloc[b])[:, 1]
        pos = np.sort(oof[ytr.values == 1])
        thr = pos[int(np.floor((1 - args.target_sens) * len(pos)))]  # >= thr gives >= target sens
        s = test_scores[n]
        f = (s >= thr).astype(int)
        tp, fn = int(((f == 1) & (yv == 1)).sum()), int(((f == 0) & (yv == 1)).sum())
        fp, tn = int(((f == 1) & (yv == 0)).sum()), int(((f == 0) & (yv == 0)).sum())
        rowsD.append({"Model": n, "Threshold_from_training": round(float(thr), 4),
                      "Test_sensitivity_%": round(tp / (tp + fn) * 100, 1),
                      "Test_specificity_%": round(tn / (tn + fp) * 100, 1),
                      "Test_PPV_%": round(tp / (tp + fp) * 100, 1) if tp + fp else np.nan,
                      "Test_NPV_%": round(tn / (tn + fn) * 100, 1) if tn + fn else np.nan,
                      "Flagged_%": round(f.mean() * 100, 1), "TP": tp, "FN": fn, "FP": fp, "TN": tn})
        print(f"  {n}: done", flush=True)
    D = pd.DataFrame(rowsD).sort_values("Test_specificity_%", ascending=False)
    D.to_csv(W("D_training_chosen_thresholds.csv"), index=False)
    print(D.to_string(index=False))

    # ------------------------------------------------------ E. ANC agreement
    banner("E: direct vs derived ANC agreement near clinical cut-offs (full cohort)")
    both = df[["ANC_direct", "ANC_derived", "Platelet Count"]].dropna(subset=["ANC_direct", "ANC_derived"])
    diff = both["ANC_derived"] - both["ANC_direct"]
    rowsE = []
    for cut in (0.5, 0.2, 1.5):
        a, b = (both["ANC_direct"] < cut).astype(int), (both["ANC_derived"] < cut).astype(int)
        rowsE.append({"Cutoff_x10^9/L": cut, "N_both": len(both),
                      "Direct<cut": int(a.sum()), "Derived<cut": int(b.sum()),
                      "Both<cut": int((a & b).sum()), "Direct_only<cut": int((a & (1 - b)).sum()),
                      "Derived_only<cut": int(((1 - a) & b).sum()),
                      "Percent_agreement": round((a == b).mean() * 100, 2),
                      "Cohen_kappa": round(cohen_kappa_score(a, b), 3)})
    low = both["ANC_direct"] < 1.5
    E = pd.DataFrame(rowsE)
    E["Bland_Altman_bias_all"] = round(diff.mean(), 3)
    E["BA_limits_all"] = f"{diff.mean() - 1.96 * diff.std():.3f} to {diff.mean() + 1.96 * diff.std():.3f}"
    E["MAE_when_direct<1.5"] = round(diff[low].abs().mean(), 3) if low.any() else np.nan
    E["N_direct<1.5"] = int(low.sum())
    E.to_csv(W("E_ANC_agreement_at_cutoffs.csv"), index=False)
    print(E.to_string(index=False))

    # ---------------------------------------------- F. D70.2 drug exclusion
    banner("F: drug/chemotherapy exclusion with D70.2 added")
    diag = v4.normalize_diagnoses(pd.read_csv(args.diagnoses_icd))
    dc = diag[diag["hadm_id"].isin(set(df_cc["_hadm"]))]
    drug = set(v4.DRUG_INDUCED_CODES) | {("D702", 10)}
    key = list(zip(dc["icd_code"], dc["icd_version"].fillna(0).astype(int)))
    ids = set(dc.loc[[k in drug for k in key], "hadm_id"])
    df_cc["ICD_Drug_Induced_v5"] = df_cc["_hadm"].isin(ids).astype(int)
    print(f"Drug/chemo-induced admissions: v4 list = {int(df_cc['ICD_Drug_Induced_Cytopenia'].sum())}; "
          f"with D70.2 = {int(df_cc['ICD_Drug_Induced_v5'].sum())}")
    sub = df_cc[df_cc["ICD_Drug_Induced_v5"] == 0]
    labels = [f"ICD_{c}" for c in v4.ICD_CATEGORY_ORDER] + ["ICD_Any_Cytopenia", "ICD_Any_Cytopenia_excl_HIT"]
    F = v4.tidy([v4.screening_validity(sub, "Cluster2_flag", l, label=l.replace("ICD_", ""))
                 for l in labels])
    F.insert(1, "N_drug_induced_excluded", int(df_cc["ICD_Drug_Induced_v5"].sum()))
    F.to_csv(W("F_ICD_validation_excl_drug_induced_with_D702.csv"), index=False)
    print(F[["Label", "N_cases", "TP", "Sensitivity_%", "Specificity_%", "Fisher_p_2x2"]].to_string(index=False))

    # ------------------------------------- G. model selection on training only
    banner("G: repeated CV on the TRAINING partition only (model selection without test data)")
    dtr = df_cc.iloc[tr].reset_index(drop=True)
    G = v4.repeated_cv(dtr, "ICD_Any_Cytopenia", CORE9, args.cv_repeats, False, "v5_training_only")
    G.to_csv(W("G_CV_training_partition_only.csv"))
    print(f"Best model by training-only CV average precision: {G.index[0]}")

    banner("DONE")
    print(f"All v5 outputs written to {os.path.abspath(args.outdir)}")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
