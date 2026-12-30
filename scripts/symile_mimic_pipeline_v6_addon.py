"""
Symile-MIMIC pipeline, v6 add-on: second-round reviewer analyses (IBMED-D-26-00842R1)
====================================================================================
Reuses the v4 script (cohort, ANC, rule, ICD flags, clusters, models) unchanged and adds:

  A1  (Reviewer 3, point 3; Reviewer 1, minor 2)
      Frozen-centroid assignment of held-out patients compared with a K-means clustering
      fitted on the held-out patients ALONE (own scaler, own centroids), for the primary
      split (seed 42) and 50 random patient-disjoint splits (seeds 1000-1049).
  A2  (Reviewer 3, point 4)
      Cluster 2 versus platelet and ANC thresholds, computed on the SAME admissions:
      (a) the v4 admission-level test split (n = 2,314), with Cluster 2 both from the
          full-cohort clustering and from centroids fitted on the training partition only;
      (b) the full complete-case cohort; (c) the ANC-evaluable subset.
      Reference labels: the severe bicytopenia rule, MDS, pancytopenia, neutropenia and the
      ICD composite.
  A3  (Reviewer 3, point 6)
      Clusterability (Hopkins statistic against uniform and Gaussian references) and two
      alternative methods (Gaussian mixture, Ward hierarchical clustering): BIC/silhouette,
      ARI with K-means and Cluster 2 enrichment.
  A4  (Reviewer 1, major 2)
      On the v4 patient-disjoint split: six models plus platelet count alone, patient-level
      bootstrap CIs, paired AP differences, thresholds chosen on patient-grouped out-of-fold
      training predictions (target sensitivity 80%) with confusion matrices, and patient
      overlap in the admission-level split.
  A5  (Reviewer 3, point 7)
      Derived ANC and the rule positives: ANC source for each rule-positive admission, the
      direct/derived discordant admissions, the rule recomputed with a margin for derived
      ANC, bands availability, and whether having a white-cell differential is informative
      (not missing at random).

Colab:
    !python symile_mimic_pipeline_v6_addon.py --input symile_mimic_data.csv \
        --diagnoses_icd diagnoses_icd.csv --v4 symile_mimic_pipeline_v4.py --outdir outputs_v6
Add --fast for a quick functional check (5 splits, 100 bootstrap resamples, Ward subsample).
"""
import argparse
import importlib.util
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (adjusted_rand_score, average_precision_score,
                             confusion_matrix, roc_auc_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import (GroupShuffleSplit, StratifiedGroupKFold,
                                     train_test_split)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

RS = 42
K = 3
TEST_SIZE = 0.20
SPLIT_SEED_START = 1000
RULE = "Modified_SAA_Phenotype"          # v4 column name for the severe bicytopenia rule
KEY_LABELS = [RULE, "ICD_Myelodysplastic_Syndrome", "ICD_Pancytopenia",
              "ICD_Neutropenia_Agranulocytosis", "ICD_Aplastic_Anemia_BMF",
              "ICD_Any_Cytopenia"]
LABEL_NAMES = {RULE: "Severe bicytopenia rule", "ICD_Myelodysplastic_Syndrome": "MDS",
               "ICD_Pancytopenia": "Pancytopenia",
               "ICD_Neutropenia_Agranulocytosis": "Neutropenia",
               "ICD_Aplastic_Anemia_BMF": "AA/BMF", "ICD_Any_Cytopenia": "Any coded cytopenia"}


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def load_v4(path):
    spec = importlib.util.spec_from_file_location("v4", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def banner(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78, flush=True)


def wilson(k, n, z=1.959964):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def ci_txt(k, n, digits=1):
    p, lo, hi = wilson(k, n)
    return "NA" if np.isnan(p) else f"{p*100:.{digits}f} ({lo*100:.{digits}f}-{hi*100:.{digits}f})"


def two_by_two(flag, truth):
    """flag, truth: 1/0 arrays (NaN rows already removed)."""
    f, t = np.asarray(flag).astype(int), np.asarray(truth).astype(int)
    TP = int(((f == 1) & (t == 1)).sum()); FN = int(((f == 0) & (t == 1)).sum())
    FP = int(((f == 1) & (t == 0)).sum()); TN = int(((f == 0) & (t == 0)).sum())
    n = TP + FN + FP + TN
    r = {"N": n, "Flagged_%": round((TP + FP) / n * 100, 1) if n else np.nan,
         "Cases": TP + FN, "TP": TP, "FN": FN, "FP": FP, "TN": TN,
         "Sensitivity_% (95% CI)": ci_txt(TP, TP + FN),
         "Specificity_% (95% CI)": ci_txt(TN, TN + FP),
         "PPV_% (95% CI)": ci_txt(TP, TP + FP, 2),
         "NPV_% (95% CI)": ci_txt(TN, TN + FN, 2),
         "Fisher_p": fisher_exact([[TP, FP], [FN, TN]])[1] if (TP + FN) and (FP + TN) else np.nan}
    return r


def canonical(df, labels, v4):
    return pd.Series(labels).map(v4.canonical_mapping(df.reset_index(drop=True),
                                                      np.asarray(labels))).values


def kmeans_fit(df, v4, feats):
    sc = StandardScaler().fit(df[feats])
    km = KMeans(n_clusters=K, random_state=RS, n_init=v4.N_INIT).fit(sc.transform(df[feats]))
    return sc, km, v4.canonical_mapping(df.reset_index(drop=True), km.labels_)


def kmeans_assign(df, sc, km, mp, feats):
    return pd.Series(km.predict(sc.transform(df[feats]))).map(mp).values


def q(s, d=3):
    s = pd.Series(s).dropna()
    return f"{s.median():.{d}f} ({s.quantile(.025):.{d}f}-{s.quantile(.975):.{d}f})" if len(s) else "NA"


# ----------------------------------------------------------------------------
# A1: frozen-centroid assignment versus clustering of held-out patients alone
# ----------------------------------------------------------------------------
def a1_heldout_alone(cc, v4, n_splits, W):
    feats = v4.CORE9
    rows = []
    seeds = [RS] + [SPLIT_SEED_START + i for i in range(n_splits)]
    for seed in seeds:
        gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=seed)
        di, hi = next(gss.split(cc, groups=cc["subject_id"]))
        disc, held = cc.iloc[di].reset_index(drop=True), cc.iloc[hi].reset_index(drop=True)
        assert not set(disc["subject_id"]) & set(held["subject_id"])
        sc, km, mp = kmeans_fit(disc, v4, feats)
        frozen = kmeans_assign(held, sc, km, mp, feats)
        sc_h, km_h, mp_h = kmeans_fit(held, v4, feats)          # held-out patients alone
        alone = pd.Series(km_h.labels_).map(mp_h).values
        full = held["Cluster"].values                          # full-cohort reference
        r = {"Split_seed": seed, "Primary_split": seed == RS,
             "Heldout_admissions": len(held), "Heldout_patients": held["subject_id"].nunique(),
             "ARI_frozen_vs_heldout_alone": adjusted_rand_score(alone, frozen),
             "ARI_heldout_alone_vs_full_cohort": adjusted_rand_score(alone, full),
             "ARI_frozen_vs_full_cohort": adjusted_rand_score(frozen, full),
             "C2_agreement_frozen_vs_alone_%": ((alone == 2) == (frozen == 2)).mean() * 100,
             "C2_share_frozen_%": (frozen == 2).mean() * 100,
             "C2_share_alone_%": (alone == 2).mean() * 100}
        # centroid distance (standardised units of the discovery scaler)
        c_disc = sc.inverse_transform(km.cluster_centers_)
        c_held = sc_h.inverse_transform(km_h.cluster_centers_)
        inv_d = {v: k for k, v in mp.items()}; inv_h = {v: k for k, v in mp_h.items()}
        for k in range(K):
            diff = (c_disc[inv_d[k]] - c_held[inv_h[k]]) / sc.scale_
            r[f"Centroid{k}_distance_SD"] = float(np.sqrt((diff ** 2).sum()))
        for lab in KEY_LABELS[:4]:
            sub = held[[lab]].assign(f=(alone == 2).astype(int)).dropna()
            t = sub[lab].astype(int)
            r[f"{LABEL_NAMES[lab]}|alone_TP/N"] = f"{int(((sub['f']==1)&(t==1)).sum())}/{int(t.sum())}"
        rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(W("A1_heldout_alone_by_split.csv"), index=False)
    prim = R[R["Primary_split"]].iloc[0]
    rep = R[~R["Primary_split"]]
    summ = pd.DataFrame([
        {"Measure": m, "Primary_split_seed42": round(prim[m], 3),
         f"Median_(P2.5-P97.5)_over_{len(rep)}_splits": q(rep[m])}
        for m in ["ARI_frozen_vs_heldout_alone", "ARI_heldout_alone_vs_full_cohort",
                  "ARI_frozen_vs_full_cohort", "C2_agreement_frozen_vs_alone_%",
                  "C2_share_frozen_%", "C2_share_alone_%", "Centroid0_distance_SD",
                  "Centroid1_distance_SD", "Centroid2_distance_SD"]])
    summ.to_csv(W("A1_heldout_alone_summary.csv"), index=False)
    print(summ.to_string(index=False))
    print("\nPrimary split, Cluster 2 of the held-out-alone clustering: " + "; ".join(
        f"{k.split('|')[0]} {prim[k]}" for k in R.columns if k.endswith("alone_TP/N")))


# ----------------------------------------------------------------------------
# A2: Cluster 2 versus platelet / ANC thresholds on the same admissions
# ----------------------------------------------------------------------------
def comparators(d):
    pc, anc = d["Platelet Count"], d["ANC_final"]
    out = {"Cluster 2 (full-cohort clustering)": d["Cluster2_flag"]}
    if "C2_train_centroids" in d:
        out["Cluster 2 (centroids fitted on training partition)"] = d["C2_train_centroids"]
    for t in (150, 100, 50):
        out[f"PC < {t}"] = (pc < t).astype(int)
    for t in (1.5, 1.0, 0.5):        # missing ANC counted as not flagged (see Population)
        out[f"ANC < {t}"] = ((anc < t) & anc.notna()).astype(int)
    out["PC < 150 or ANC < 1.5"] = ((pc < 150) | ((anc < 1.5) & anc.notna())).astype(int)
    out["PC < 100 and ANC < 1.5"] = ((pc < 100) & (anc < 1.5) & anc.notna()).astype(int)
    return out


def a2_thresholds(cc, v4, W):
    feats = v4.CORE9
    y = cc["ICD_Any_Cytopenia"].astype(int)
    tr, te = train_test_split(np.arange(len(cc)), test_size=0.2, random_state=RS, stratify=y)
    sc, km, mp = kmeans_fit(cc.iloc[tr].reset_index(drop=True), v4, feats)
    cc = cc.copy()
    cc["C2_train_centroids"] = (kmeans_assign(cc, sc, km, mp, feats) == 2).astype(int)
    pops = {"Test split (n=%d)" % len(te): cc.iloc[te],
            "Complete-case cohort": cc,
            "ANC-evaluable subset": cc[cc["ANC_final"].notna()]}
    rows = []
    for pname, d in pops.items():
        comps = comparators(d)
        for lab in KEY_LABELS:
            for cname, flag in comps.items():
                sub = pd.DataFrame({"f": flag, "t": d[lab]}).dropna()
                if sub["t"].sum() == 0:
                    continue
                rows.append({"Population": pname, "Reference": LABEL_NAMES[lab],
                             "Comparator": cname, **two_by_two(sub["f"], sub["t"])})
    T = pd.DataFrame(rows)
    T.to_csv(W("A2_cluster2_vs_thresholds.csv"), index=False)
    show = ["Comparator", "N", "Flagged_%", "TP", "Cases", "Sensitivity_% (95% CI)",
            "Specificity_% (95% CI)", "PPV_% (95% CI)"]
    for pname in pops:
        for lab in KEY_LABELS:
            s = T[(T["Population"] == pname) & (T["Reference"] == LABEL_NAMES[lab])]
            if len(s):
                print(f"\n[{pname}] reference: {LABEL_NAMES[lab]}")
                print(s[show].to_string(index=False))
    print("\nNote: the rule is itself PC < 20 and ANC < 0.5, so any PC or ANC threshold at or "
          "above those values flags every rule-positive admission by construction. In the test "
          "split and full cohort, admissions without ANC are counted as not flagged by ANC "
          "thresholds; the ANC-evaluable rows avoid that.")


# ----------------------------------------------------------------------------
# A3: clusterability and alternative clustering methods
# ----------------------------------------------------------------------------
def hopkins(X, rng, m=500, reference="uniform"):
    n, p = X.shape
    nn = NearestNeighbors(n_neighbors=2).fit(X)
    idx = rng.choice(n, m, replace=False)
    w = nn.kneighbors(X[idx], n_neighbors=2)[0][:, 1]      # data point -> nearest other point
    if reference == "uniform":
        U = rng.uniform(X.min(0), X.max(0), size=(m, p))
    else:                                                   # Gaussian with the data's covariance
        U = rng.multivariate_normal(X.mean(0), np.cov(X, rowvar=False), size=m)
    u = nn.kneighbors(U, n_neighbors=1)[0][:, 0]
    return (u ** p).sum() / ((u ** p).sum() + (w ** p).sum())


def enrichment_row(d, flag, method):
    r = {"Method": method, "C2_size": int(flag.sum()), "C2_share_%": round(flag.mean() * 100, 1)}
    for lab in KEY_LABELS:
        sub = pd.DataFrame({"f": flag, "t": d[lab].values}).dropna()
        tt = two_by_two(sub["f"], sub["t"])
        r[f"{LABEL_NAMES[lab]} TP/N"] = f"{tt['TP']}/{tt['Cases']}"
        r[f"{LABEL_NAMES[lab]} Fisher p"] = tt["Fisher_p"]
    return r


def a3_clusterability(cc, v4, W, ward_n, n_hopkins):
    feats = v4.CORE9
    X = StandardScaler().fit_transform(cc[feats])
    rng = np.random.default_rng(RS)

    # Hopkins: data versus uniform box (classic), and data versus a Gaussian with the
    # same covariance; Gaussian-sample reference values show what a single unclustered
    # but non-uniform population gives.
    G = rng.multivariate_normal(X.mean(0), np.cov(X, rowvar=False), size=len(X))
    G = StandardScaler().fit_transform(G)
    h = {"Data, uniform reference": [hopkins(X, rng) for _ in range(n_hopkins)],
         "Data, Gaussian reference": [hopkins(X, rng, reference="gauss") for _ in range(n_hopkins)],
         "Simulated Gaussian sample, uniform reference": [hopkins(G, rng) for _ in range(n_hopkins)],
         "Simulated Gaussian sample, Gaussian reference":
             [hopkins(G, rng, reference="gauss") for _ in range(n_hopkins)]}
    H = pd.DataFrame([{"Comparison": k, "Hopkins_median": round(np.median(v), 3),
                       "P2.5-P97.5": f"{np.quantile(v,.025):.3f}-{np.quantile(v,.975):.3f}",
                       "Repeats": len(v)} for k, v in h.items()])
    H.to_csv(W("A3_hopkins.csv"), index=False)
    print("Hopkins statistic (0.5 = no clustering tendency relative to the reference; "
          "values near 1 = clustered):\n" + H.to_string(index=False))

    # Gaussian mixture, K = 1-6
    gm_rows, gm3 = [], None
    for k in range(1, 7):
        gm = GaussianMixture(n_components=k, covariance_type="full", n_init=5,
                             random_state=RS).fit(X)
        lab = gm.predict(X)
        gm_rows.append({"K": k, "BIC": round(gm.bic(X), 1), "AIC": round(gm.aic(X), 1),
                        "Silhouette": round(silhouette_score(X, lab, sample_size=5000,
                                                             random_state=RS), 3) if k > 1 else np.nan})
        if k == 3:
            gm3 = lab
    GM = pd.DataFrame(gm_rows)
    GM.to_csv(W("A3_gmm_bic.csv"), index=False)
    print("\nGaussian mixture (full covariance):\n" + GM.to_string(index=False))

    # K-means silhouette K = 2-6 for the same comparison (sampled as above)
    km_sil = []
    for k in range(2, 7):
        lab = KMeans(n_clusters=k, random_state=RS, n_init=v4.N_INIT).fit_predict(X)
        km_sil.append({"K": k, "KMeans_silhouette_sample5000":
                       round(silhouette_score(X, lab, sample_size=5000, random_state=RS), 3)})
    print("\nK-means silhouette (5,000-admission sample):\n" + pd.DataFrame(km_sil).to_string(index=False))

    # Ward hierarchical, K = 2-6 (on a random subsample if ward_n < n; remaining
    # admissions assigned to the nearest Ward cluster mean)
    n = len(X)
    sub = np.arange(n) if ward_n >= n else rng.choice(n, ward_n, replace=False)
    t0 = time.time()
    ward_rows, ward3 = [], None
    for k in range(2, 7):
        lab_s = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X[sub])
        means = np.vstack([X[sub][lab_s == j].mean(0) for j in range(k)])
        lab = NearestNeighbors(n_neighbors=1).fit(means).kneighbors(X)[1][:, 0]
        lab[sub] = lab_s
        ward_rows.append({"K": k, "Silhouette_sample5000":
                          round(silhouette_score(X, lab, sample_size=5000, random_state=RS), 3),
                          "Smallest_cluster": int(np.bincount(lab).min())})
        if k == 3:
            ward3 = lab
    WD = pd.DataFrame(ward_rows)
    WD.to_csv(W("A3_ward_silhouette.csv"), index=False)
    print(f"\nWard hierarchical clustering on {len(sub)} admissions "
          f"({time.time()-t0:.0f} s):\n" + WD.to_string(index=False))

    # K = 3 agreement and Cluster 2 enrichment for each method
    gm3c = canonical(cc, gm3, v4)
    ward3c = canonical(cc, ward3, v4)
    km3 = cc["Cluster"].values
    agree = pd.DataFrame([
        {"Comparison": "GMM K=3 vs K-means K=3", "ARI": round(adjusted_rand_score(gm3c, km3), 3),
         "C2_agreement_%": round(((gm3c == 2) == (km3 == 2)).mean() * 100, 1)},
        {"Comparison": "Ward K=3 vs K-means K=3", "ARI": round(adjusted_rand_score(ward3c, km3), 3),
         "C2_agreement_%": round(((ward3c == 2) == (km3 == 2)).mean() * 100, 1)},
        {"Comparison": "GMM K=3 vs Ward K=3", "ARI": round(adjusted_rand_score(gm3c, ward3c), 3),
         "C2_agreement_%": round(((gm3c == 2) == (ward3c == 2)).mean() * 100, 1)}])
    agree.to_csv(W("A3_method_agreement.csv"), index=False)
    print("\n" + agree.to_string(index=False))
    prof = []
    for nm, lab in [("K-means", km3), ("GMM", gm3c), ("Ward", ward3c)]:
        for k in range(K):
            s = cc[lab == k]
            prof.append({"Method": nm, "Cluster": k, "N": len(s),
                         **{v4.SHORT[f]: round(s[f].mean(), 2) for f in feats},
                         "MCV>100_%": round((s["MCV"] > 100).mean() * 100, 1)})
    pd.DataFrame(prof).to_csv(W("A3_method_profiles.csv"), index=False)
    print("\n" + pd.DataFrame(prof).to_string(index=False))
    E = pd.DataFrame([enrichment_row(cc, (km3 == 2).astype(int), "K-means"),
                      enrichment_row(cc, (gm3c == 2).astype(int), "GMM"),
                      enrichment_row(cc, (ward3c == 2).astype(int), "Ward")])
    E.to_csv(W("A3_method_cluster2_enrichment.csv"), index=False)
    print("\n" + E.to_string(index=False))
    print("\nCluster numbering for GMM and Ward uses the v4 labelling rule "
          "(0 = highest Hb; 2 = lowest summed rank of Hb, WBC, PC).")


# ----------------------------------------------------------------------------
# A4: models versus platelet count on the patient-disjoint split
# ----------------------------------------------------------------------------
def score_of(v4, name, m, X):
    return v4.scores(name, m, X)


def oof_threshold(v4, name, Xtr, ytr, gtr, target_sens=0.80):
    """Out-of-fold scores from patient-grouped 5-fold CV on the training partition;
    threshold = highest score that still gives >= target sensitivity."""
    oof = np.zeros(len(ytr))
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RS)
    for a, b in sgkf.split(Xtr, ytr, gtr):
        m = v4.make_models(ytr.iloc[a])[name] if name != "Platelet-only logistic regression" else \
            LogisticRegression(max_iter=5000)
        Xa = Xtr.iloc[a] if name != "Platelet-only logistic regression" else Xtr.iloc[a][["Platelet Count"]]
        Xb = Xtr.iloc[b] if name != "Platelet-only logistic regression" else Xtr.iloc[b][["Platelet Count"]]
        m.fit(Xa, ytr.iloc[a])
        oof[b] = v4.scores(name, m, Xb) if name in v4.MODEL_ORDER else m.predict_proba(Xb)[:, 1]
    pos = np.sort(oof[ytr.values == 1])[::-1]
    return pos[int(np.ceil(target_sens * len(pos))) - 1]


def a4_patient_disjoint(cc, v4, W, n_boot):
    feats = v4.CORE9
    y = cc["ICD_Any_Cytopenia"].astype(int)
    g = cc["subject_id"]

    # patient overlap in the v4 admission-level split
    tr_a, te_a = train_test_split(np.arange(len(cc)), test_size=0.2, random_state=RS, stratify=y)
    s_tr = set(g.iloc[tr_a])
    te_shared = g.iloc[te_a].isin(s_tr)
    ov = {"Test_admissions": len(te_a), "Test_patients": g.iloc[te_a].nunique(),
          "Test_admissions_whose_patient_is_in_training": int(te_shared.sum()),
          "Percent_of_test_admissions": round(te_shared.mean() * 100, 1),
          "Test_patients_also_in_training": int(g.iloc[te_a][te_shared].nunique()),
          "Test_positives_whose_patient_is_in_training":
              int((te_shared & (y.iloc[te_a] == 1)).sum())}
    pd.DataFrame([ov]).to_csv(W("A4_admission_split_patient_overlap.csv"), index=False)
    print("Patient overlap, v4 admission-level split: " + "; ".join(f"{k}={v}" for k, v in ov.items()))

    # v4 patient-disjoint split (identical call to v4 STEP 10c)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RS)
    tr, te = next(sgkf.split(cc[feats], y, g))
    assert not set(g.iloc[tr]) & set(g.iloc[te])
    Xtr, Xte, ytr, yte = cc[feats].iloc[tr], cc[feats].iloc[te], y.iloc[tr], y.iloc[te]
    print(f"Patient-disjoint split: train {len(tr)} admissions ({g.iloc[tr].nunique()} patients); "
          f"test {len(te)} admissions ({g.iloc[te].nunique()} patients), {int(yte.sum())} positive")
    if (len(tr), len(te), int(yte.sum())) != (9301, 2268, 364):
        print("WARNING: this is not the manuscript's patient-disjoint split (9,301 / 2,268 / 364 "
              "positive). StratifiedGroupKFold's shuffling differs between scikit-learn versions; "
              "run with scikit-learn 1.6.1 (the version of the v4/v5 runs) to reproduce it.")

    models = v4.make_models(ytr)
    S = {}
    for name in v4.MODEL_ORDER:
        S[name] = v4.scores(name, models[name].fit(Xtr, ytr), Xte)
        print(f"  fitted {name}", flush=True)
    plr = LogisticRegression(max_iter=5000).fit(Xtr[["Platelet Count"]], ytr)
    S["Platelet-only logistic regression"] = plr.predict_proba(Xte[["Platelet Count"]])[:, 1]
    S["Platelet count alone (lower = higher score)"] = -Xte["Platelet Count"].values

    # patient-level bootstrap
    rng = np.random.default_rng(RS)
    te_groups = g.iloc[te].values
    pats = np.unique(te_groups)
    rows_by_pat = {p: np.where(te_groups == p)[0] for p in pats}
    yv = yte.values
    boot = {k: [] for k in S}
    diffs = {"Gradient Boosting - platelet count alone": [], "XGBoost - platelet count alone": [],
             "Gradient Boosting - XGBoost": []}
    for _ in range(n_boot):
        ix = np.concatenate([rows_by_pat[p] for p in rng.choice(pats, len(pats), replace=True)])
        if yv[ix].sum() == 0:
            continue
        ap = {k: average_precision_score(yv[ix], s[ix]) for k, s in S.items()}
        for k in S:
            boot[k].append(ap[k])
        diffs["Gradient Boosting - platelet count alone"].append(
            ap["Gradient Boosting"] - ap["Platelet count alone (lower = higher score)"])
        diffs["XGBoost - platelet count alone"].append(
            ap["XGBoost"] - ap["Platelet count alone (lower = higher score)"])
        diffs["Gradient Boosting - XGBoost"].append(ap["Gradient Boosting"] - ap["XGBoost"])
    perf = pd.DataFrame([{"Model": k, "ROC_AUC": round(roc_auc_score(yv, s), 3),
                          "AP": round(average_precision_score(yv, s), 3),
                          "AP_95CI": f"{np.quantile(boot[k], .025):.3f} to {np.quantile(boot[k], .975):.3f}"}
                         for k, s in S.items()]).sort_values("AP", ascending=False)
    perf.to_csv(W("A4_patient_disjoint_AP_with_platelet.csv"), index=False)
    print(perf.to_string(index=False))
    pt = {"Gradient Boosting - platelet count alone": "Gradient Boosting",
          "XGBoost - platelet count alone": "XGBoost"}
    D = []
    for k, v in diffs.items():
        a, b = (pt[k], "Platelet count alone (lower = higher score)") if k in pt else \
            ("Gradient Boosting", "XGBoost")
        point = average_precision_score(yv, S[a]) - average_precision_score(yv, S[b])
        D.append({"Difference_in_AP": k, "Point_estimate": round(point, 3),
                  "Patient_bootstrap_95CI": f"{np.quantile(v,.025):.3f} to {np.quantile(v,.975):.3f}",
                  "N_bootstrap": len(v)})
    D = pd.DataFrame(D)
    D.to_csv(W("A4_patient_disjoint_paired_AP_differences.csv"), index=False)
    print("\n" + D.to_string(index=False))

    # thresholds from patient-grouped out-of-fold training predictions
    rows = []
    for name in v4.MODEL_ORDER + ["Platelet-only logistic regression"]:
        thr = oof_threshold(v4, name, Xtr, ytr, g.iloc[tr])
        s = S[name]
        pred = (s >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(yv, pred, labels=[0, 1]).ravel()
        rows.append({"Model": name, "Threshold_from_grouped_OOF": round(float(thr), 4),
                     "Sensitivity_%": round(tp / (tp + fn) * 100, 1),
                     "Specificity_%": round(tn / (tn + fp) * 100, 1),
                     "PPV_%": round(tp / (tp + fp) * 100, 1), "NPV_%": round(tn / (tn + fn) * 100, 1),
                     "Flagged_%": round((tp + fp) / len(yv) * 100, 1),
                     "TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn)})
        print(f"  threshold done: {name}", flush=True)
    T = pd.DataFrame(rows).sort_values("Specificity_%", ascending=False)
    T.to_csv(W("A4_patient_disjoint_grouped_thresholds.csv"), index=False)
    print("\nPatient-disjoint test set, thresholds from patient-grouped out-of-fold training "
          "predictions (target sensitivity 80%):\n" + T.to_string(index=False))


# ----------------------------------------------------------------------------
# A5: derived ANC, rule positives, bands, informative differential testing
# ----------------------------------------------------------------------------
def a5_anc(df_full, cc, v4, W):
    d = cc.copy()
    d["ANC_source"] = np.where(d["ANC_direct"].notna(), "direct",
                               np.where(d["ANC_derived"].notna(), "derived", "none"))
    pos = d[d[RULE] == 1]
    cols = ["ANC_source", "ANC_direct", "ANC_derived", "ANC_final", "Platelet Count",
            "White Blood Cells", "Neutrophils", "Cluster", "ICD_Pancytopenia",
            "ICD_Any_Cytopenia", "ICD_Drug_Induced_Cytopenia"]
    P = pos[cols].round(3).reset_index(drop=True)
    P.index = [f"Rule-positive {i+1}" for i in range(len(P))]
    P.to_csv(W("A5_rule_positive_ANC_sources_AGGREGATE_ONLY_do_not_publish_rows.csv"))
    print(f"Rule-positive admissions: {len(pos)}; ANC source: "
          f"{pos['ANC_source'].value_counts().to_dict()}")
    print("Derived-ANC rule positives: derived ANC values = "
          f"{sorted(pos.loc[pos['ANC_source']=='derived','ANC_derived'].round(3).tolist())}")

    # admissions with both values where only derived ANC < 0.5
    both = d[d["ANC_direct"].notna() & d["ANC_derived"].notna()]
    disc = both[(both["ANC_derived"] < 0.5) & (both["ANC_direct"] >= 0.5)]
    print(f"\nAdmissions with both ANC values in the complete-case cohort: {len(both)}; "
          f"derived < 0.5 but direct >= 0.5: {len(disc)}")
    if len(disc):
        print(disc[["ANC_direct", "ANC_derived", "Platelet Count", "Cluster", RULE]]
              .round(3).to_string(index=False))
    print("These admissions use the direct value (ANC_final prefers direct ANC), so they are "
          "rule-negative and cannot be among the rule positives.")

    # how wrong derived ANC is near 0.5 when it is low
    low = both[both["ANC_derived"] < 1.0]
    err = (low["ANC_direct"] - low["ANC_derived"])
    print(f"\nWhere derived ANC < 1.0 (n={len(low)}): direct minus derived median "
          f"{err.median():.3f}, P2.5-P97.5 {err.quantile(.025):.3f} to {err.quantile(.975):.3f}, "
          f"max |difference| {err.abs().max():.3f}")
    # Rule variants: the cut-off applied to DERIVED ANC is moved, direct ANC keeps < 0.5.
    # 0.4 and 0.3 demand a margin of 0.1 and 0.2 below 0.5 (the manuscript's mean absolute
    # difference when direct ANC < 1.5 was 0.09); 0.7 lets derived values up to 0.2 above the
    # cut-off count, to see how many admissions the rule could miss if derived ANC over-reads.
    rows = []
    for nm, thr in [("Primary: ANC_final < 0.5", None),
                    ("Derived ANC must be < 0.4 (margin 0.1)", 0.4),
                    ("Derived ANC must be < 0.3 (margin 0.2)", 0.3),
                    ("Derived ANC < 0.7 also counted (possible misses)", 0.7),
                    ("Direct ANC only", "direct")]:
        if thr == "direct":
            flag = (d["ANC_direct"] < 0.5) & (d["Platelet Count"] < 20)
            ev = d["ANC_direct"].notna()
        elif thr is None:
            flag = d[RULE] == 1
            ev = d[RULE].notna()
        else:
            anc_ok = np.where(d["ANC_source"] == "derived", d["ANC_derived"] < thr,
                              d["ANC_direct"] < 0.5)
            flag = pd.Series(anc_ok, index=d.index) & (d["Platelet Count"] < 20)
            ev = d[RULE].notna()
        f = flag[ev].astype(int)
        c2 = d.loc[ev, "Cluster2_flag"]
        rows.append({"Rule_variant": nm, "Evaluable": int(ev.sum()), "Rule_positive": int(f.sum()),
                     "In_Cluster2": int(((f == 1) & (c2 == 1)).sum()),
                     "Sensitivity_% (95% CI)": ci_txt(int(((f == 1) & (c2 == 1)).sum()), int(f.sum())),
                     "Fisher_p": fisher_exact(pd.crosstab(c2, f).reindex(index=[1, 0], columns=[1, 0],
                                                                       fill_value=0).values)[1]
                     if f.sum() else np.nan})
    R = pd.DataFrame(rows)
    R.to_csv(W("A5_rule_variants_derived_ANC.csv"), index=False)
    print("\n" + R.to_string(index=False))

    # bands
    band_cols = [c for c in df_full.columns if str(c) in ("51144", "Bands")]
    print(f"\nBands (MIMIC-IV itemid 51144) in the Symile-MIMIC file: "
          f"{'present: ' + str(band_cols) if band_cols else 'not present; bands cannot be assessed'}")

    # informative differential testing
    d["Has_differential"] = d["Neutrophils"].notna() | d["ANC_direct"].notna()
    d["Has_direct_ANC"] = d["ANC_direct"].notna()
    rows = []
    for grp_col in ["Has_differential", "Has_direct_ANC"]:
        a, b = d[d[grp_col]], d[~d[grp_col]]
        r = {"Grouping": grp_col, "N_with": len(a), "N_without": len(b)}
        for f in ["White Blood Cells", "Platelet Count", "Hemoglobin", "MCV"]:
            r[f"{v4.SHORT[f]}_median_with"] = round(a[f].median(), 2)
            r[f"{v4.SHORT[f]}_median_without"] = round(b[f].median(), 2)
            r[f"{v4.SHORT[f]}_MWU_p"] = mannwhitneyu(a[f], b[f]).pvalue
        for f, nm in [("Cluster2_flag", "Cluster2"), ("ICD_Any_Cytopenia", "AnyCytopeniaCode"),
                      ("ICD_Pancytopenia", "PancytopeniaCode"),
                      ("ICD_Neutropenia_Agranulocytosis", "NeutropeniaCode")]:
            r[f"{nm}_%_with"] = round(a[f].mean() * 100, 1)
            r[f"{nm}_%_without"] = round(b[f].mean() * 100, 1)
            ct = [[int(a[f].sum()), len(a) - int(a[f].sum())],
                  [int(b[f].sum()), len(b) - int(b[f].sum())]]
            r[f"{nm}_Fisher_p"] = fisher_exact(ct)[1]
        if "age" in d:
            r["Age_median_with"], r["Age_median_without"] = a["age"].median(), b["age"].median()
        if "admission_type" in d:
            em = d["admission_type"].astype(str).str.contains("EMER", case=False)
            r["Emergency_%_with"] = round(em[d[grp_col]].mean() * 100, 1)
            r["Emergency_%_without"] = round(em[~d[grp_col]].mean() * 100, 1)
        rows.append(r)
    M = pd.DataFrame(rows)
    M.to_csv(W("A5_differential_missingness_comparison.csv"), index=False)
    print("\n" + M.T.to_string())

    # does the CBC predict whether a differential was done?
    X = StandardScaler().fit_transform(d[v4.CORE9])
    yy = d["Has_differential"].astype(int)
    lr = LogisticRegression(max_iter=5000).fit(X, yy)
    auc = roc_auc_score(yy, lr.predict_proba(X)[:, 1])
    coef = pd.Series(lr.coef_[0], index=[v4.SHORT[f] for f in v4.CORE9]).round(3)
    pd.DataFrame({"Coefficient_per_SD": coef}).to_csv(W("A5_differential_availability_logit.csv"))
    print(f"\nLogistic model, differential available ~ nine CBC indices (standardised): "
          f"apparent ROC-AUC {auc:.3f}; coefficients per SD:\n{coef.to_string()}")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="symile_mimic_data.csv")
    ap.add_argument("--diagnoses_icd", default="diagnoses_icd.csv")
    ap.add_argument("--v4", default="symile_mimic_pipeline_v4.py")
    ap.add_argument("--outdir", default="outputs_v6")
    ap.add_argument("--n_splits", type=int, default=50)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--ward_n", type=int, default=100000,
                    help="Ward on all admissions if >= cohort size; lower it if memory is short")
    ap.add_argument("--n_hopkins", type=int, default=50)
    ap.add_argument("--only", default="A1,A2,A3,A4,A5")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--no_zip", action="store_true")
    args, _ = ap.parse_known_args()
    if args.fast:
        args.n_splits, args.n_boot, args.ward_n, args.n_hopkins = 5, 100, 3000, 5
    todo = set(args.only.split(","))

    os.makedirs(args.outdir, exist_ok=True)
    v4 = load_v4(args.v4)
    sys.stdout = v4.Tee(os.path.join(args.outdir, "run_log_v6.txt"))
    import sklearn
    print(f"Pipeline v6 add-on | python {sys.version.split()[0]} | numpy {np.__version__} | "
          f"pandas {pd.__version__} | scikit-learn {sklearn.__version__} | "
          f"settings: splits={args.n_splits}, bootstrap={args.n_boot}, ward_n={args.ward_n}, "
          f"hopkins repeats={args.n_hopkins}, fast={args.fast}")
    W = lambda name: os.path.join(args.outdir, name)  # noqa: E731

    banner("SETUP: v4 cohort, ANC, rule, clusters and ICD flags")
    df = v4.load_data(args.input)
    df = v4.build_anc(df, args.outdir)
    df = v4.build_modified_label(df)
    cc = df[df[v4.CORE9].notna().all(axis=1)].copy().reset_index(drop=True)
    X = StandardScaler().fit_transform(cc[v4.CORE9])
    cc = v4.fit_final_clusters(cc, X)
    cc = v4.add_icd_flags(cc, args.diagnoses_icd, args.outdir)
    sizes = [int((cc["Cluster"] == k).sum()) for k in range(K)]
    print(f"Complete-case n={len(cc)}; cluster sizes (0/1/2) = {sizes} "
          f"[manuscript: 5555/2423/3591]; rule positives = {int(cc[RULE].sum())}")

    if "A1" in todo:
        banner(f"A1: frozen centroids vs clustering of held-out patients alone "
               f"(seed 42 + {args.n_splits} splits)")
        a1_heldout_alone(cc, v4, args.n_splits, W)
    if "A2" in todo:
        banner("A2: Cluster 2 vs platelet and ANC thresholds on the same admissions")
        a2_thresholds(cc, v4, W)
    if "A3" in todo:
        banner("A3: clusterability (Hopkins), Gaussian mixture and Ward clustering")
        a3_clusterability(cc, v4, W, args.ward_n, args.n_hopkins)
    if "A4" in todo:
        banner("A4: patient-disjoint split, models vs platelet count, grouped thresholds")
        a4_patient_disjoint(cc, v4, W, args.n_boot)
    if "A5" in todo:
        banner("A5: derived ANC and the rule, bands, informative differential testing")
        a5_anc(df, cc, v4, W)

    banner("DONE")
    print(f"Outputs written to {os.path.abspath(args.outdir)}")
    sys.stdout.flush()
    if v4.in_colab() and not args.no_zip:
        import shutil
        z = shutil.make_archive(os.path.abspath(args.outdir) + "_results", "zip", args.outdir)
        from google.colab import files
        files.download(z)


if __name__ == "__main__":
    main()
