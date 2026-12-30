"""
Symile-MIMIC haematological phenotype pipeline — VERSION 4 (manuscript-aligned)
===============================================================================
One linear, reproducible script that generates EVERY number, table and figure
reported in the manuscript (clustering, rule-based and ICD validation, six-model
supervised comparison, repeated cross-validation, patient-disjoint split, SHAP
for all six models, and the multi-lineage / platelet-ablation sensitivity runs).

CHANGES FROM v3 (symile_mimic_pipeline_corrected_1__final.py)
-------------------------------------------------------------------------------
 1. Six classifiers (RF, Extra Trees, Gradient Boosting, XGBoost, Logistic
    Regression, RBF-SVM) are now trained HERE, with the matching SHAP explainer
    (TreeExplainer / XGBoost native TreeSHAP / LinearExplainer / KernelExplainer).
    v3 trained only a Random Forest.
 2. Repeated stratified 5-fold CV (x3) is run both admission-level and
    patient-grouped (StratifiedGroupKFold on subject_id), plus a single
    patient-disjoint 80/20 split. The SAME hyper-parameters are used for the
    main split, CV and the patient-disjoint split.
 3. The "best" model for the sensitivity analyses is PRE-SPECIFIED as the model
    with the highest mean repeated-CV PR-AUC (not the single-split winner).
 4. ICD code list corrected: removed 287.2 / D69.2 (NON-thrombocytopenic
    purpura); added common leukopenia codes (288.59, D72.818, D72.819) and the
    missing MDS subtypes (D46.0, D46.1, D46.20-22, D46.4). A drug/chemotherapy-
    induced cytopenia flag is reported, and the ICD validation is repeated with
    those admissions excluded.
 5. Rule-based and ICD validation: Wilson 95% CIs for sensitivity, specificity,
    PPV and NPV; Fisher's exact test on the 2x2 (Cluster 2 vs rest) table as the
    primary test (chi-square approximation is invalid with expected counts <5);
    phi (= Cramer's V for 2x2) reported; the 3-cluster chi-square is kept only
    as a secondary statistic with its minimum expected count printed.
 6. Clusters are relabelled canonically so numbering is stable across library
    versions: 0 = near-normal (highest Hb), 2 = cytopenic pattern (lowest summed
    rank of Hb, WBC, platelets), 1 = the remaining anaemic cluster.
 7. Modified phenotype counts are reported for the full cohort AND the
    complete-case cohort, and for direct-ANC-only vs direct+derived ANC
    (the direct-only count can never exceed the combined count).
 8. K selection: ONE table over K = 2..10 with WCSS, silhouette, gap statistic
    (+ s_k) and bootstrap ARI (same number of resamples for every K). The
    K = 2 vs K = 3 cross-tabulation and validity comparison are produced to
    support the clinical justification for K = 3.
 9. Table 2 is written with mean, median [IQR]; a per-cluster table of actual
    cytopenia rates (anaemia, leukopenia, thrombocytopenia, neutropenia,
    >=2 lineages) is added; PCA loadings are saved.
10. Dunn's test: raw p-values with BOTH within-feature (x3) and study-wide
    (x27) Bonferroni adjustment.
11. Figure 4 rebuilt as a forest plot (sensitivity and specificity with 95% CI,
    labels = TP / coded cases, dashed line = Cluster 2 base rate). The v3 filter
    bug that left "Any_Cytopenia_excl_HIT" in the plot is fixed.
12. RDW-SD exclusion threshold set to 25% to match the Methods text.
13. Everything printed is also written to outputs/run_log.txt.

RUN (Colab: paste into one cell, or upload and `!python symile_mimic_pipeline_v4.py`)
    python symile_mimic_pipeline_v4.py --input symile_mimic_data.csv \
        --diagnoses_icd diagnoses_icd.csv --d_icd_diagnoses d_icd_diagnoses.csv

Expected runtime on a Colab CPU: ~20-40 min (bootstrap/gap over K=2..10 and
the repeated CV with the SVM dominate). Use --fast for a quick functional check
(fewer bootstrap/gap/CV repeats) — do NOT report numbers from a --fast run.
"""

import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")


# ----------------------------------------------------------------------------
# Dependencies
# ----------------------------------------------------------------------------
def _ensure(pkg, pip_name=None):
    try:
        __import__(pkg)
    except ImportError:
        print(f"Installing {pip_name or pkg} ...")
        os.system(f"{sys.executable} -m pip install -q {pip_name or pkg}")


for _p, _pip in [("shap", "shap"), ("xgboost", "xgboost"),
                 ("scikit_posthocs", "scikit-posthocs"), ("seaborn", "seaborn")]:
    _ensure(_p, _pip)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import xgboost as xgb
import scikit_posthocs as sp
from scipy.stats import chi2_contingency, fisher_exact, kruskal
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (adjusted_rand_score, average_precision_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, silhouette_score)
from sklearn.model_selection import (StratifiedGroupKFold, StratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
RS = 42
N_INIT = 20
FIG_DPI = 300
CHOSEN_K = 3
MISSINGNESS_THRESHOLD = 0.25          # features missing in >25% are excluded

ITEMID_MAP = {
    "51221": "Hematocrit", "51265": "Platelet Count", "50912": "Creatinine",
    "50971": "Potassium", "51222": "Hemoglobin", "51301": "White Blood Cells",
    "51249": "MCHC", "51279": "Red Blood Cells", "51250": "MCV", "51248": "MCH",
    "51277": "RDW", "51006": "Urea Nitrogen", "50983": "Sodium", "50902": "Chloride",
    "50882": "Bicarbonate", "50868": "Anion Gap", "50931": "Glucose",
    "50960": "Magnesium", "50893": "Calcium, Total", "50970": "Phosphate",
    "51237": "INR(PT)", "51274": "PT", "51275": "PTT", "51146": "Basophils",
    "51256": "Neutrophils", "51254": "Monocytes", "51200": "Eosinophils",
    "51244": "Lymphocytes", "52172": "RDW-SD",
    "50861": "Alanine Aminotransferase", "50878": "Asparate Aminotransferase (AST)",
    "50813": "Lactate", "50863": "Alkaline Phosphatase", "50885": "Bilirubin, Total",
    "50820": "pH", "50862": "Albumin", "50802": "Base Excess", "50821": "pO2",
    "50804": "Calculated Total CO2", "50818": "pCO2",
    "52075": "Absolute Neutrophil Count", "52073": "Absolute Eosinophil Count",
    "52074": "Absolute Monocyte Count", "52069": "Absolute Basophil Count",
    "51133": "Absolute Lymphocyte Count", "50910": "Creatine Kinase",
    "52135": "Immature Granulocytes",
}

CORE9 = ["Hemoglobin", "Hematocrit", "Red Blood Cells", "White Blood Cells",
         "Platelet Count", "MCV", "MCH", "MCHC", "RDW"]
SHORT = {"Hemoglobin": "Hb", "Hematocrit": "Hct", "Red Blood Cells": "RBC",
         "White Blood Cells": "WBC", "Platelet Count": "PC", "MCV": "MCV",
         "MCH": "MCH", "MCHC": "MCHC", "RDW": "RDW"}
CLUSTER_NAMES = {0: "Near-normal", 1: "Anaemic (microcytic, high-RDW)",
                 2: "Cytopenic pattern (macrocytic)"}

# ----------------------------------------------------------------------------
# ICD-9 / ICD-10 cytopenia reference (CORRECTED in v4 — see module docstring)
# ----------------------------------------------------------------------------
CYTOPENIA_ICD_CODES = {
    # ---- Aplastic anaemia / other bone marrow failure ----
    "28409": (9, "Aplastic_Anemia_BMF"), "28489": (9, "Aplastic_Anemia_BMF"),
    "2849": (9, "Aplastic_Anemia_BMF"),
    "D610": (10, "Aplastic_Anemia_BMF"), "D6109": (10, "Aplastic_Anemia_BMF"),
    "D611": (10, "Aplastic_Anemia_BMF"), "D612": (10, "Aplastic_Anemia_BMF"),
    "D613": (10, "Aplastic_Anemia_BMF"), "D618": (10, "Aplastic_Anemia_BMF"),
    "D6189": (10, "Aplastic_Anemia_BMF"), "D619": (10, "Aplastic_Anemia_BMF"),
    # ---- Pancytopenia ----
    "2841": (9, "Pancytopenia"), "28411": (9, "Pancytopenia"),
    "28412": (9, "Pancytopenia"), "28419": (9, "Pancytopenia"),
    "D6181": (10, "Pancytopenia"), "D61810": (10, "Pancytopenia"),
    "D61811": (10, "Pancytopenia"), "D61818": (10, "Pancytopenia"),
    # ---- Neutropenia / agranulocytosis ----
    "28800": (9, "Neutropenia_Agranulocytosis"), "28801": (9, "Neutropenia_Agranulocytosis"),
    "28802": (9, "Neutropenia_Agranulocytosis"), "28803": (9, "Neutropenia_Agranulocytosis"),
    "28804": (9, "Neutropenia_Agranulocytosis"), "28809": (9, "Neutropenia_Agranulocytosis"),
    "7767": (9, "Neutropenia_Agranulocytosis"),
    "D700": (10, "Neutropenia_Agranulocytosis"), "D701": (10, "Neutropenia_Agranulocytosis"),
    "D702": (10, "Neutropenia_Agranulocytosis"), "D703": (10, "Neutropenia_Agranulocytosis"),
    "D704": (10, "Neutropenia_Agranulocytosis"), "D708": (10, "Neutropenia_Agranulocytosis"),
    "D709": (10, "Neutropenia_Agranulocytosis"), "P615": (10, "Neutropenia_Agranulocytosis"),
    # ---- Thrombocytopenia (287.2 and D69.2 REMOVED: non-thrombocytopenic purpura) ----
    "28730": (9, "Thrombocytopenia"), "28731": (9, "Thrombocytopenia"),
    "28733": (9, "Thrombocytopenia"), "28739": (9, "Thrombocytopenia"),
    "2874": (9, "Thrombocytopenia"), "28749": (9, "Thrombocytopenia"),
    "2875": (9, "Thrombocytopenia"), "7761": (9, "Thrombocytopenia"),
    "D693": (10, "Thrombocytopenia"), "D694": (10, "Thrombocytopenia"),
    "D6942": (10, "Thrombocytopenia"), "D6949": (10, "Thrombocytopenia"),
    "D695": (10, "Thrombocytopenia"), "D6959": (10, "Thrombocytopenia"),
    "D696": (10, "Thrombocytopenia"), "P610": (10, "Thrombocytopenia"),
    # ---- Heparin-induced thrombocytopenia (mechanistically distinct comparator) ----
    "28984": (9, "Thrombocytopenia_HIT"),
    "D7582": (10, "Thrombocytopenia_HIT"), "D75821": (10, "Thrombocytopenia_HIT"),
    "D75822": (10, "Thrombocytopenia_HIT"), "D75828": (10, "Thrombocytopenia_HIT"),
    "D75829": (10, "Thrombocytopenia_HIT"),
    # ---- Leukopenia / lymphocytopenia (288.59, D72.818, D72.819 ADDED) ----
    "28850": (9, "Leukopenia_Lymphocytopenia"), "28851": (9, "Leukopenia_Lymphocytopenia"),
    "28859": (9, "Leukopenia_Lymphocytopenia"),
    "D72810": (10, "Leukopenia_Lymphocytopenia"), "D72818": (10, "Leukopenia_Lymphocytopenia"),
    "D72819": (10, "Leukopenia_Lymphocytopenia"),
    # ---- Myelodysplastic syndromes (D46.0, D46.1, D46.20-22, D46.4 ADDED) ----
    "23872": (9, "Myelodysplastic_Syndrome"), "23873": (9, "Myelodysplastic_Syndrome"),
    "23874": (9, "Myelodysplastic_Syndrome"), "23875": (9, "Myelodysplastic_Syndrome"),
    "C946": (10, "Myelodysplastic_Syndrome"),
    "D460": (10, "Myelodysplastic_Syndrome"), "D461": (10, "Myelodysplastic_Syndrome"),
    "D4620": (10, "Myelodysplastic_Syndrome"), "D4621": (10, "Myelodysplastic_Syndrome"),
    "D4622": (10, "Myelodysplastic_Syndrome"), "D464": (10, "Myelodysplastic_Syndrome"),
    "D469": (10, "Myelodysplastic_Syndrome"), "D46A": (10, "Myelodysplastic_Syndrome"),
    "D46B": (10, "Myelodysplastic_Syndrome"), "D46C": (10, "Myelodysplastic_Syndrome"),
    "D46Z": (10, "Myelodysplastic_Syndrome"),
}

# Drug / chemotherapy-induced cytopenia codes (used for an exclusion sensitivity
# analysis; these codes ALSO remain in their primary categories above).
DRUG_INDUCED_CODES = {
    ("28411", 9), ("28412", 9), ("28803", 9),
    ("D61810", 10), ("D61811", 10), ("D701", 10), ("D611", 10),
}

ICD_CATEGORY_ORDER = ["Aplastic_Anemia_BMF", "Myelodysplastic_Syndrome", "Pancytopenia",
                      "Neutropenia_Agranulocytosis", "Thrombocytopenia",
                      "Leukopenia_Lymphocytopenia", "Thrombocytopenia_HIT"]


# ----------------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------------
class Tee:
    def __init__(self, path):
        self.f = open(path, "w")
        self.out = sys.__stdout__

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


def banner(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def wilson(k, n, z=1.959964):
    """Point estimate and Wilson score 95% CI for k/n."""
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def fmt_ci(p, lo, hi, digits=1, pct=True):
    m = 100 if pct else 1
    if np.isnan(p):
        return "NA"
    return f"{p*m:.{digits}f} ({lo*m:.{digits}f}-{hi*m:.{digits}f})"


def save_fig(path):
    plt.tight_layout()
    plt.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close("all")


def in_colab():
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def colab_upload_if_missing(path, label):
    if path and os.path.exists(path):
        return path
    if not in_colab():
        return path
    from google.colab import files
    print(f"\n>>> Please upload {label} <<<")
    up = files.upload()
    return list(up.keys())[0] if up else None


# ----------------------------------------------------------------------------
# STEP 1-3: load, unit of analysis, missingness, ANC, modified phenotype
# ----------------------------------------------------------------------------
def load_data(path):
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns=ITEMID_MAP)
    missing = [c for c in CORE9 + ["hadm_id", "subject_id"] if c not in df.columns]
    if missing:
        raise KeyError(f"Input file is missing required columns: {missing}")
    print(f"Loaded {len(df)} rows; unique subjects={df['subject_id'].nunique()}, "
          f"unique admissions={df['hadm_id'].nunique()}")
    return df


def ensure_one_row_per_admission(df, outdir):
    n_rows, n_hadm = len(df), df["hadm_id"].nunique()
    lines = [f"Rows: {n_rows}", f"Unique hadm_id: {n_hadm}"]
    if n_rows == n_hadm:
        lines.append("VERIFIED: one row per admission.")
    else:
        lines.append("WARNING: multiple rows per admission -> aggregated by per-admission "
                     "MEDIAN of numeric features. Report this in Methods.")
        num = df.select_dtypes(include=[np.number]).columns.drop(["hadm_id"], errors="ignore")
        first = df.groupby("hadm_id").first().reset_index()
        med = df.groupby("hadm_id")[list(num)].median().reset_index()
        other = [c for c in first.columns if c not in med.columns]
        df = med.merge(first[["hadm_id"] + other], on="hadm_id", how="left")
    print("\n".join(lines))
    with open(os.path.join(outdir, "unit_of_analysis_check.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return df


def missingness_report(df, outdir):
    cols = CORE9 + ["RDW-SD", "Absolute Neutrophil Count", "Neutrophils",
                    "Absolute Lymphocyte Count", "Lymphocytes", "Absolute Monocyte Count",
                    "Monocytes", "Absolute Eosinophil Count", "Eosinophils",
                    "Absolute Basophil Count", "Basophils", "Immature Granulocytes"]
    rows = []
    for c in cols:
        if c not in df.columns:
            rows.append({"Feature": c, "Percent_Missing": 100.0, "N_Present": 0,
                         "Excluded_From_Clustering": True, "Note": "column absent"})
            continue
        miss = df[c].isna().mean()
        rows.append({"Feature": c, "Percent_Missing": round(miss * 100, 2),
                     "N_Present": int(df[c].notna().sum()),
                     "Excluded_From_Clustering": (c not in CORE9) or miss > MISSINGNESS_THRESHOLD,
                     "Note": ""})
    rep = pd.DataFrame(rows)
    rep.to_csv(os.path.join(outdir, "missingness_report.csv"), index=False)
    print(rep.to_string(index=False))
    over = rep[(rep["Feature"].isin(CORE9)) & (rep["Percent_Missing"] > MISSINGNESS_THRESHOLD * 100)]
    if len(over):
        print(f"WARNING: core features above {MISSINGNESS_THRESHOLD*100:.0f}% missing: "
              f"{over['Feature'].tolist()}")
    return rep


def build_anc(df, outdir):
    direct = df["Absolute Neutrophil Count"] if "Absolute Neutrophil Count" in df else np.nan
    neut = df["Neutrophils"] if "Neutrophils" in df else np.nan
    df["ANC_direct"] = direct
    df["ANC_derived"] = df["White Blood Cells"] * (neut / 100.0)
    both = df[["ANC_direct", "ANC_derived"]].dropna()
    r = both["ANC_direct"].corr(both["ANC_derived"]) if len(both) > 2 else np.nan
    mae = (both["ANC_direct"] - both["ANC_derived"]).abs().mean() if len(both) else np.nan
    df["ANC_final"] = df["ANC_direct"].fillna(df["ANC_derived"])
    rep = (f"ANC agreement (n={len(both)} admissions with both direct and derived ANC)\n"
           f"  Pearson r = {r:.3f}; MAE = {mae:.3f} x10^9/L\n"
           f"  Coverage: direct = {df['ANC_direct'].notna().mean()*100:.1f}%; "
           f"direct+derived = {df['ANC_final'].notna().mean()*100:.1f}%\n")
    print(rep)
    with open(os.path.join(outdir, "anc_agreement_report.txt"), "w") as f:
        f.write(rep)
    return df


def build_modified_label(df):
    """Modified (peripheral-blood-only, 2-of-2) phenotype: ANC<0.5 AND PLT<20."""
    has = df["ANC_final"].notna() & df["Platelet Count"].notna()
    df["Modified_SAA_Phenotype"] = np.where(
        has, ((df["ANC_final"] < 0.5) & (df["Platelet Count"] < 20)).astype(float), np.nan)
    df["Modified_vSAA_Phenotype"] = np.where(
        has, ((df["ANC_final"] < 0.2) & (df["Platelet Count"] < 20)).astype(float), np.nan)
    hasd = df["ANC_direct"].notna() & df["Platelet Count"].notna()
    df["Modified_SAA_directANC_only"] = np.where(
        hasd, ((df["ANC_direct"] < 0.5) & (df["Platelet Count"] < 20)).astype(float), np.nan)
    return df


def modified_label_counts(df_full, df_cc, outdir):
    rows = []
    for cohort, d in [("Full cohort", df_full), ("Complete-case cohort", df_cc)]:
        for col, desc in [("Modified_SAA_Phenotype", "ANC(direct+derived)<0.5 & PLT<20"),
                          ("Modified_vSAA_Phenotype", "ANC(direct+derived)<0.2 & PLT<20"),
                          ("Modified_SAA_directANC_only", "ANC(direct only)<0.5 & PLT<20")]:
            ev = d[col].notna().sum()
            pos = int(np.nansum(d[col]))
            rows.append({"Cohort": cohort, "Label": col, "Definition": desc,
                         "N_cohort": len(d), "N_evaluable": int(ev), "N_positive": pos,
                         "Percent_of_evaluable": round(pos / ev * 100, 3) if ev else np.nan})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(outdir, "modified_phenotype_counts.csv"), index=False)
    print(out.to_string(index=False))
    return out


# ----------------------------------------------------------------------------
# STEP 4: K selection and clustering
# ----------------------------------------------------------------------------
def _gap(X, k, n_ref):
    rng = np.random.default_rng(RS)
    mins, maxs = X.min(axis=0), X.max(axis=0)
    w = KMeans(n_clusters=k, random_state=RS, n_init=N_INIT).fit(X).inertia_
    ref = [KMeans(n_clusters=k, random_state=b, n_init=N_INIT)
           .fit(rng.uniform(mins, maxs, size=X.shape)).inertia_ for b in range(n_ref)]
    ref = np.log(np.array(ref))
    return ref.mean() - np.log(w), ref.std() * np.sqrt(1 + 1 / n_ref)


def _boot_ari(X, k, n_boot, full_labels):
    rng = np.random.default_rng(RS)
    n = len(X)
    aris = []
    for b in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        bl = KMeans(n_clusters=k, random_state=b, n_init=N_INIT).fit_predict(X[idx])
        aris.append(adjusted_rand_score(full_labels[idx], bl))
    return np.array(aris)


def k_selection(X, ks, n_boot, n_ref, outdir, figdir):
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=RS, n_init=N_INIT).fit(X)
        sil = silhouette_score(X, km.labels_)
        gap, sk = _gap(X, k, n_ref)
        aris = _boot_ari(X, k, n_boot, km.labels_)
        sizes = pd.Series(km.labels_).value_counts().sort_values(ascending=False).tolist()
        rows.append({"K": k, "WCSS": round(km.inertia_, 1), "Silhouette": round(sil, 4),
                     "Gap": round(gap, 4), "Gap_s_k": round(sk, 4),
                     "Bootstrap_ARI_mean": round(aris.mean(), 3),
                     "Bootstrap_ARI_sd": round(aris.std(), 3),
                     "Bootstrap_ARI_2.5pct": round(np.percentile(aris, 2.5), 3),
                     "Bootstrap_ARI_97.5pct": round(np.percentile(aris, 97.5), 3),
                     "Smallest_cluster_n": min(sizes), "Cluster_sizes_desc": str(sizes)})
        print(f"K={k:2d}  WCSS={km.inertia_:10.1f}  Sil={sil:.4f}  Gap={gap:.4f}(s={sk:.4f})  "
              f"ARI={aris.mean():.3f}+/-{aris.std():.3f}  sizes={sizes}")
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(outdir, "TableS1_K_selection.csv"), index=False)

    best_sil = int(t.loc[t["Silhouette"].idxmax(), "K"])
    best_ari = int(t.loc[t["Bootstrap_ARI_mean"].idxmax(), "K"])
    gap_k = None
    for i in range(len(t) - 1):
        if t.loc[i, "Gap"] >= t.loc[i + 1, "Gap"] - t.loc[i + 1, "Gap_s_k"]:
            gap_k = int(t.loc[i, "K"])
            break
    r2 = t.set_index("K")
    gap_txt = (f"selects K={gap_k}" if gap_k is not None else
               f"is not satisfied within K=2..{int(t['K'].max())} (gap keeps increasing; "
               f"maximum gap at K={int(t.loc[t['Gap'].idxmax(), 'K'])})")
    note = [f"Silhouette maximised at K={best_sil}; gap-statistic (Tibshirani 1-SE rule) "
            f"{gap_txt}; bootstrap ARI maximised at K={best_ari}."]
    if 2 in r2.index and CHOSEN_K in r2.index:
        note.append(
            f"K=2 vs K={CHOSEN_K}: silhouette {r2.loc[2,'Silhouette']:.3f} vs "
            f"{r2.loc[CHOSEN_K,'Silhouette']:.3f}; bootstrap ARI {r2.loc[2,'Bootstrap_ARI_mean']:.3f} "
            f"vs {r2.loc[CHOSEN_K,'Bootstrap_ARI_mean']:.3f}; gap {r2.loc[2,'Gap']:.3f} vs "
            f"{r2.loc[CHOSEN_K,'Gap']:.3f} (s_k {r2.loc[CHOSEN_K,'Gap_s_k']:.3f}).")
        diff = r2.loc[2, "Gap"] - r2.loc[CHOSEN_K, "Gap"]
        s3 = r2.loc[CHOSEN_K, "Gap_s_k"]
        if abs(diff) <= s3:
            verdict = "within one s_k -> K=2 and K=3 are statistically comparable on the gap statistic."
        elif diff > 0:
            verdict = "K=2 exceeds K=3 by more than one s_k -> the gap statistic prefers K=2; disclose this."
        else:
            verdict = f"K={CHOSEN_K} exceeds K=2 by more than one s_k -> the gap statistic favours K={CHOSEN_K} over K=2."
        note.append(f"Gap(K=2) - Gap(K={CHOSEN_K}) = {diff:.3f}; {verdict}")
    for k in (4, 5):
        if k in r2.index:
            note.append(f"K={k}: bootstrap ARI {r2.loc[k,'Bootstrap_ARI_mean']:.3f}, "
                        f"smallest cluster n={r2.loc[k,'Smallest_cluster_n']}.")
    note.append(f"K={CHOSEN_K} is chosen on combined statistical and clinical grounds "
                f"(see K2_vs_K3 outputs); it is NOT the unique optimum of any single criterion "
                f"unless stated above.")
    txt = "\n".join(note)
    print("\n" + txt)
    with open(os.path.join(outdir, "K_selection_justification.txt"), "w") as f:
        f.write(txt + "\n")

    # Figure 3 (main): elbow + silhouette
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(t["K"], t["WCSS"], "o-", color="#2c6e91")
    ax[1].plot(t["K"], t["Silhouette"], "o-", color="#8a4f9e")
    for a, yl, ti in [(ax[0], "WCSS", "(a) Elbow method"), (ax[1], "Silhouette coefficient",
                                                             "(b) Silhouette analysis")]:
        a.axvline(CHOSEN_K, color="red", ls="--", alpha=.6, label=f"K={CHOSEN_K} (chosen)")
        a.set_xlabel("K"); a.set_ylabel(yl); a.set_title(ti); a.legend()
    save_fig(os.path.join(figdir, "Fig3_elbow_silhouette.png"))

    # Supplementary: gap + bootstrap ARI
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].errorbar(t["K"], t["Gap"], yerr=t["Gap_s_k"], fmt="o-", color="#2c6e91", capsize=3)
    ax[1].errorbar(t["K"], t["Bootstrap_ARI_mean"], yerr=t["Bootstrap_ARI_sd"], fmt="o-",
                   color="#8a4f9e", capsize=3)
    for a, yl, ti in [(ax[0], "Gap statistic (+/- s_k)", "(a) Gap statistic"),
                      (ax[1], "Bootstrap ARI (mean +/- SD)", "(b) Bootstrap stability")]:
        a.axvline(CHOSEN_K, color="red", ls="--", alpha=.6, label=f"K={CHOSEN_K} (chosen)")
        a.set_xlabel("K"); a.set_ylabel(yl); a.set_title(ti); a.legend()
    save_fig(os.path.join(figdir, "FigS1_gap_bootstrap.png"))
    return t


def canonical_mapping(df, raw):
    prof = df.assign(_l=raw).groupby("_l")[["Hemoglobin", "White Blood Cells",
                                            "Platelet Count"]].mean()
    normal = prof["Hemoglobin"].idxmax()
    rest = prof.drop(index=normal)
    cyto = rest.rank().sum(axis=1).idxmin()
    anaemic = [c for c in rest.index if c != cyto][0]
    return {normal: 0, anaemic: 1, cyto: 2}


def fit_final_clusters(df_cc, X):
    km = KMeans(n_clusters=CHOSEN_K, random_state=RS, n_init=N_INIT).fit(X)
    mp = canonical_mapping(df_cc, km.labels_)
    df_cc["Cluster"] = pd.Series(km.labels_).map(mp).values
    df_cc["Cluster_name"] = df_cc["Cluster"].map(CLUSTER_NAMES)
    df_cc["Cluster2_flag"] = (df_cc["Cluster"] == 2).astype(int)
    m = df_cc.groupby("Cluster")["MCV"].mean()
    if m.loc[1] > m.loc[2]:
        print("NOTE: Cluster 1 has a HIGHER mean MCV than Cluster 2 in this run — "
              "revise the 'microcytic'/'macrocytic' names in CLUSTER_NAMES before reporting.")
    # K = 2 solution for comparison
    km2 = KMeans(n_clusters=2, random_state=RS, n_init=N_INIT).fit(X)
    hb2 = df_cc.assign(_l=km2.labels_).groupby("_l")["Hemoglobin"].mean()
    df_cc["Cluster_K2"] = np.where(km2.labels_ == hb2.idxmin(), "K2_abnormal", "K2_normal")
    df_cc["K2_abnormal_flag"] = (df_cc["Cluster_K2"] == "K2_abnormal").astype(int)
    return df_cc


def cluster_tables(df_cc, outdir):
    n = len(df_cc)
    rows = []
    for c in sorted(df_cc["Cluster"].unique()):
        g = df_cc[df_cc["Cluster"] == c]
        r = {"Cluster": c, "Name": CLUSTER_NAMES[c], "N": len(g),
             "Percent": round(len(g) / n * 100, 1)}
        for f in CORE9:
            q1, med, q3 = g[f].quantile([.25, .5, .75])
            r[SHORT[f]] = f"{g[f].mean():.2f} ({med:.2f} [{q1:.2f}-{q3:.2f}])"
        rows.append(r)
    t2 = pd.DataFrame(rows)
    t2.to_csv(os.path.join(outdir, "Table2_cluster_profiles_mean_median_IQR.csv"), index=False)
    print(t2[["Cluster", "Name", "N", "Percent"]].to_string(index=False))
    df_cc.groupby("Cluster")[CORE9].mean().round(2).assign(
        N=df_cc["Cluster"].value_counts().sort_index()).to_csv(
        os.path.join(outdir, "cluster_profile_means.csv"))

    # actual cytopenia rates per cluster
    sex_col = next((c for c in ["gender", "sex", "anchor_gender"] if c in df_cc.columns), None)
    if sex_col:
        male = df_cc[sex_col].astype(str).str.upper().str.startswith("M")
        anaemia = np.where(male, df_cc["Hemoglobin"] < 13, df_cc["Hemoglobin"] < 12)
        a_lab = "Anaemia (Hb<13 M / <12 F)"
    else:
        anaemia = df_cc["Hemoglobin"] < 12
        a_lab = "Anaemia (Hb<12; sex not available)"
    cut = pd.DataFrame({
        a_lab: anaemia.astype(float),
        "Leukopenia (WBC<4)": (df_cc["White Blood Cells"] < 4).astype(float),
        "Thrombocytopenia (PLT<150)": (df_cc["Platelet Count"] < 150).astype(float),
        "Severe thrombocytopenia (PLT<50)": (df_cc["Platelet Count"] < 50).astype(float),
        "Neutropenia (ANC<1.5; ANC available)":
            (df_cc["ANC_final"] < 1.5).astype(float).where(df_cc["ANC_final"].notna()),
    }, index=df_cc.index)
    cut[">=2 of anaemia/leukopenia/thrombocytopenia"] = (cut.iloc[:, :3].sum(axis=1) >= 2).astype(float)
    cut["All 3 (pancytopenia, CBC-defined)"] = (cut.iloc[:, :3].sum(axis=1) == 3).astype(float)
    rates = (cut.groupby(df_cc["Cluster"]).mean() * 100).round(1)
    rates.loc["Overall"] = (cut.mean() * 100).round(1)
    rates.to_csv(os.path.join(outdir, "cytopenia_rates_by_cluster.csv"))
    print("\nPercentage of admissions meeting each cytopenia cut-off, by cluster:")
    print(rates.T.to_string())
    return t2, rates


def correlation_and_pca(df_cc, X, outdir, figdir):
    corr = df_cc[CORE9].rename(columns=SHORT).corr(method="spearman")
    corr.to_csv(os.path.join(outdir, "Spearman_correlation_matrix.csv"))
    rm = corr.loc[["Hb", "Hct", "RBC"], ["Hb", "Hct", "RBC"]].values[np.triu_indices(3, 1)]
    print(f"Spearman rho among Hb/Hct/RBC: {rm.min():.3f}-{rm.max():.3f}; "
          f"MCV-MCH: {corr.loc['MCV','MCH']:.3f}")
    plt.figure(figsize=(7, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1,
                square=True)
    plt.title("Spearman correlation (nine CBC indices)")
    save_fig(os.path.join(figdir, "Fig2_spearman_heatmap.png"))

    pca = PCA().fit(X)
    pcs = pca.transform(X)
    ev = pd.DataFrame({"PC": [f"PC{i+1}" for i in range(len(CORE9))],
                       "Explained_variance_ratio": pca.explained_variance_ratio_.round(4),
                       "Cumulative": np.cumsum(pca.explained_variance_ratio_).round(4)})
    ev.to_csv(os.path.join(outdir, "PCA_explained_variance.csv"), index=False)
    load = pd.DataFrame(pca.components_[:3].T, index=[SHORT[f] for f in CORE9],
                        columns=["PC1", "PC2", "PC3"]).round(3)
    load.to_csv(os.path.join(outdir, "PCA_loadings.csv"))
    print(ev.head(3).to_string(index=False))
    print("PCA loadings (PC1-PC3):\n" + load.to_string())
    colors = {0: "#4C72B0", 1: "#DD8452", 2: "#C44E52"}
    plt.figure(figsize=(6.5, 5.5))
    for c in sorted(df_cc["Cluster"].unique()):
        m = (df_cc["Cluster"] == c).values
        plt.scatter(pcs[m, 0], pcs[m, 1], s=6, alpha=.4, color=colors[c],
                    label=f"Cluster {c}: {CLUSTER_NAMES[c]}")
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    plt.title(f"K-means clusters in PCA space (K={CHOSEN_K})")
    plt.legend(markerscale=3, fontsize=7)
    save_fig(os.path.join(figdir, "FigS2_pca_clusters.png"))


def kruskal_dunn(df_cc, outdir):
    kw = []
    for f in CORE9:
        groups = [df_cc.loc[df_cc["Cluster"] == k, f] for k in sorted(df_cc["Cluster"].unique())]
        H, p = kruskal(*groups)
        kw.append({"Feature": f, "H": round(H, 2), "p_value": p})
    kw = pd.DataFrame(kw)
    kw.to_csv(os.path.join(outdir, "Kruskal_Wallis.csv"), index=False)
    print(kw.to_string(index=False))
    k = df_cc["Cluster"].nunique()
    n_pairs = k * (k - 1) // 2
    n_total = n_pairs * len(CORE9)
    rows = []
    for f in CORE9:
        d = sp.posthoc_dunn(df_cc, val_col=f, group_col="Cluster", p_adjust=None)
        for i in d.index:
            for j in d.columns:
                if i < j:
                    p = d.loc[i, j]
                    rows.append({"Feature": f, "Cluster_A": i, "Cluster_B": j, "p_raw": p,
                                 f"p_bonf_within_feature(x{n_pairs})": min(1, p * n_pairs),
                                 f"p_bonf_all(x{n_total})": min(1, p * n_total)})
    dd = pd.DataFrame(rows)
    dd.to_csv(os.path.join(outdir, "Dunn_posthoc.csv"), index=False)
    s_w = (dd.iloc[:, 4] < .05).sum()
    s_a = (dd.iloc[:, 5] < .05).sum()
    print(f"Dunn: {s_w}/{len(dd)} significant (Bonferroni within feature); "
          f"{s_a}/{len(dd)} significant (Bonferroni across all {n_total}).")
    ns = dd[dd.iloc[:, 5] >= .05]
    if len(ns):
        print("Non-significant (study-wide):\n" + ns[["Feature", "Cluster_A", "Cluster_B",
                                                       "p_raw"]].to_string(index=False))
    return kw, dd


def missing_data_sensitivity(df, df_cc, outdir):
    d = df.copy()
    imputed = {}
    for c in CORE9:
        nmiss = int(d[c].isna().sum())
        if nmiss:
            imputed[c] = nmiss
        d[c] = d[c].fillna(d[c].median())
    lab = KMeans(n_clusters=CHOSEN_K, random_state=RS, n_init=N_INIT).fit_predict(
        StandardScaler().fit_transform(d[CORE9]))
    d["Cluster_imputed"] = lab
    m = df_cc[["hadm_id", "Cluster"]].merge(d[["hadm_id", "Cluster_imputed"]], on="hadm_id")
    ari = adjusted_rand_score(m["Cluster"], m["Cluster_imputed"])
    out = pd.DataFrame([{"N_complete_case": len(df_cc), "N_imputed_full": len(d),
                         "Imputed_counts": str(imputed), "N_overlap": len(m),
                         "ARI": round(ari, 4)}])
    out.to_csv(os.path.join(outdir, "missing_data_sensitivity_ARI.csv"), index=False)
    print(f"Complete-case vs median-imputed full cohort: ARI = {ari:.4f} on {len(m)} admissions")
    return ari


# ----------------------------------------------------------------------------
# Screening validity (rule-based and ICD)
# ----------------------------------------------------------------------------
def screening_validity(df, flag_col, truth_col, cluster_col="Cluster", label=None):
    sub = df[[flag_col, truth_col, cluster_col]].dropna()
    f = sub[flag_col].astype(int).values
    t = sub[truth_col].astype(int).values
    TP = int(((f == 1) & (t == 1)).sum()); FN = int(((f == 0) & (t == 1)).sum())
    TN = int(((f == 0) & (t == 0)).sum()); FP = int(((f == 1) & (t == 0)).sum())
    n = len(sub)
    se, se_l, se_h = wilson(TP, TP + FN)
    spc, sp_l, sp_h = wilson(TN, TN + FP)
    ppv, pp_l, pp_h = wilson(TP, TP + FP)
    npv, np_l, np_h = wilson(TN, TN + FN)
    res = {"Label": label or truth_col, "Flag": flag_col, "N_evaluable": n,
           "N_cases": TP + FN, "Prevalence_%": round((TP + FN) / n * 100, 3) if n else np.nan,
           "Flag_positive_%": round(f.mean() * 100, 2) if n else np.nan,
           "TP": TP, "FN": FN, "TN": TN, "FP": FP,
           "Sensitivity_%": round(se * 100, 1) if TP + FN else np.nan,
           "Sens_CI": fmt_ci(se, se_l, se_h, 1),
           "Specificity_%": round(spc * 100, 1), "Spec_CI": fmt_ci(spc, sp_l, sp_h, 1),
           "PPV_%": round(ppv * 100, 2) if TP + FP else np.nan,
           "PPV_CI": fmt_ci(ppv, pp_l, pp_h, 2),
           "NPV_%": round(npv * 100, 2) if TN + FN else np.nan,
           "NPV_CI": fmt_ci(npv, np_l, np_h, 2)}
    for k, v in [("se", (se, se_l, se_h)), ("sp", (spc, sp_l, sp_h))]:
        res[f"_{k}"], res[f"_{k}_lo"], res[f"_{k}_hi"] = v
    if TP + FN > 0 and TN + FP > 0:
        table = np.array([[TP, FP], [FN, TN]])
        res["Fisher_p_2x2"] = fisher_exact(table)[1]
        chi2u = chi2_contingency(table, correction=False)[0]
        res["Phi_CramersV_2x2"] = round(np.sqrt(chi2u / n), 3)
        ct = pd.crosstab(sub[cluster_col], t)
        if ct.shape[1] == 2:
            c3, p3, dof3, exp3 = chi2_contingency(ct)
            res["Chi2_allclusters"] = round(c3, 2)
            res["Chi2_allclusters_dof"] = dof3
            res["Chi2_allclusters_p"] = p3
            res["Chi2_min_expected"] = round(exp3.min(), 2)
            res["CramersV_allclusters"] = round(np.sqrt(c3 / (n * (min(ct.shape) - 1))), 3)
    return res


VALIDITY_COLS = ["Label", "N_evaluable", "N_cases", "Prevalence_%", "TP", "FN", "FP", "TN",
                 "Sensitivity_%", "Sens_CI", "Specificity_%", "Spec_CI", "PPV_%", "PPV_CI",
                 "NPV_%", "NPV_CI", "Fisher_p_2x2", "Phi_CramersV_2x2", "Chi2_allclusters",
                 "Chi2_allclusters_dof", "Chi2_allclusters_p", "Chi2_min_expected",
                 "CramersV_allclusters"]


def tidy(rows):
    d = pd.DataFrame(rows)
    return d[[c for c in VALIDITY_COLS if c in d.columns]]


# ----------------------------------------------------------------------------
# ICD
# ----------------------------------------------------------------------------
def icd_reference():
    r = pd.DataFrame([{"icd_code": c, "icd_version": v, "category": cat}
                      for c, (v, cat) in CYTOPENIA_ICD_CODES.items()])
    r["icd_version"] = r["icd_version"].astype("Int64")
    return r


def normalize_diagnoses(diag):
    diag = diag.copy()
    diag.columns = [c.strip().lower() for c in diag.columns]
    diag = diag.rename(columns={"icd9_code": "icd_code", "icd10_code": "icd_code"})
    need = [c for c in ["subject_id", "hadm_id", "icd_code"] if c not in diag.columns]
    if need:
        raise KeyError(f"diagnoses_icd is missing {need}; columns found: {list(diag.columns)}. "
                       f"(A 'long_title' column means you passed d_icd_diagnoses.csv instead.)")
    if "icd_version" not in diag.columns:
        print("WARNING: no icd_version column; assuming ICD-9 for all rows.")
        diag["icd_version"] = 9
    diag["hadm_id"] = pd.to_numeric(diag["hadm_id"], errors="coerce")
    diag["icd_version"] = pd.to_numeric(diag["icd_version"], errors="coerce").astype("Int64")
    diag["icd_code"] = diag["icd_code"].astype(str).str.strip().str.upper().str.replace(".", "", regex=False)
    return diag


def check_icd_reference(path, outdir):
    if not path or not os.path.exists(path):
        return
    d = pd.read_csv(path)
    d.columns = [c.strip().lower() for c in d.columns]
    if "icd_code" not in d.columns or "icd_version" not in d.columns:
        print("d_icd_diagnoses: unexpected columns; traceability check skipped.")
        return
    d["icd_code"] = d["icd_code"].astype(str).str.strip().str.upper()
    d["icd_version"] = pd.to_numeric(d["icd_version"], errors="coerce").astype("Int64")
    m = icd_reference().merge(d, on=["icd_code", "icd_version"], how="left", indicator=True)
    m.to_csv(os.path.join(outdir, "icd_reference_check.csv"), index=False)
    miss = m[m["_merge"] == "left_only"]
    print(f"ICD list: {len(m)} codes in {m['category'].nunique()} categories; "
          f"{len(miss)} not found in d_icd_diagnoses (non-billable parent codes are expected here): "
          f"{miss['icd_code'].tolist()}")


def add_icd_flags(df_cc, diag_path, outdir):
    diag = normalize_diagnoses(pd.read_csv(diag_path))
    df_cc["_hadm"] = pd.to_numeric(df_cc["hadm_id"], errors="coerce")
    dc = diag[diag["hadm_id"].isin(set(df_cc["_hadm"]))]
    ref = icd_reference()
    merged = dc.merge(ref, on=["icd_code", "icd_version"], how="inner")
    merged.to_csv(os.path.join(outdir, "cytopenia_diagnoses_matched.csv"), index=False)
    for cat in ICD_CATEGORY_ORDER:
        ids = set(merged.loc[merged["category"] == cat, "hadm_id"])
        df_cc[f"ICD_{cat}"] = df_cc["_hadm"].isin(ids).astype(int)
    df_cc["ICD_Any_Cytopenia"] = df_cc["_hadm"].isin(set(merged["hadm_id"])).astype(int)
    core = set(merged.loc[merged["category"] != "Thrombocytopenia_HIT", "hadm_id"])
    df_cc["ICD_Any_Cytopenia_excl_HIT"] = df_cc["_hadm"].isin(core).astype(int)
    drug_keys = pd.MultiIndex.from_tuples(list(DRUG_INDUCED_CODES))
    dk = pd.MultiIndex.from_arrays([dc["icd_code"], dc["icd_version"].fillna(0).astype(int)])
    drug_ids = set(dc.loc[dk.isin(drug_keys), "hadm_id"])
    df_cc["ICD_Drug_Induced_Cytopenia"] = df_cc["_hadm"].isin(drug_ids).astype(int)

    counts = pd.DataFrame({
        "Category": [c.replace("ICD_", "") for c in
                     [f"ICD_{x}" for x in ICD_CATEGORY_ORDER] +
                     ["ICD_Any_Cytopenia", "ICD_Any_Cytopenia_excl_HIT", "ICD_Drug_Induced_Cytopenia"]],
        "N_admissions": [int(df_cc[c].sum()) for c in
                         [f"ICD_{x}" for x in ICD_CATEGORY_ORDER] +
                         ["ICD_Any_Cytopenia", "ICD_Any_Cytopenia_excl_HIT",
                          "ICD_Drug_Induced_Cytopenia"]]})
    counts.to_csv(os.path.join(outdir, "icd_category_counts.csv"), index=False)
    print(counts.to_string(index=False))
    pos = df_cc["ICD_Any_Cytopenia"] == 1
    n_thr = int((df_cc.loc[pos, "ICD_Thrombocytopenia"] == 1).sum())
    print(f"Composite-positive admissions carrying a thrombocytopenia code: "
          f"{n_thr}/{int(pos.sum())} ({n_thr/max(1,pos.sum())*100:.1f}%)")
    return df_cc


def icd_validation(df_cc, outdir, figdir):
    labels = [f"ICD_{c}" for c in ICD_CATEGORY_ORDER] + ["ICD_Any_Cytopenia",
                                                       "ICD_Any_Cytopenia_excl_HIT"]
    rows = [screening_validity(df_cc, "Cluster2_flag", l, label=l.replace("ICD_", ""))
            for l in labels]
    tab = tidy(rows)
    tab.to_csv(os.path.join(outdir, "TableX_ICD_validation_cluster2.csv"), index=False)
    print(tab[["Label", "N_cases", "TP", "Sensitivity_%", "Sens_CI", "Specificity_%",
               "PPV_%", "NPV_%", "Fisher_p_2x2"]].to_string(index=False))

    # Sensitivity: exclude drug/chemotherapy-induced admissions
    sub = df_cc[df_cc["ICD_Drug_Induced_Cytopenia"] == 0]
    rows2 = [screening_validity(sub, "Cluster2_flag", l, label=l.replace("ICD_", ""))
             for l in labels]
    t2 = tidy(rows2)
    t2.to_csv(os.path.join(outdir, "TableSX_ICD_validation_excl_drug_induced.csv"), index=False)
    print(f"\nExcluding {int(df_cc['ICD_Drug_Induced_Cytopenia'].sum())} admissions with a "
          f"drug/chemotherapy-induced cytopenia code:")
    print(t2[["Label", "N_cases", "TP", "Sensitivity_%", "Specificity_%",
              "Fisher_p_2x2"]].to_string(index=False))

    # Figure 4: forest plot (sensitivity + specificity with Wilson 95% CI)
    rr = pd.DataFrame(rows)
    rr = rr[rr["N_cases"] > 0].iloc[::-1].reset_index(drop=True)
    base = df_cc["Cluster2_flag"].mean() * 100
    pretty = {"Aplastic_Anemia_BMF": "Aplastic anaemia / BMF", "Myelodysplastic_Syndrome": "MDS",
              "Pancytopenia": "Pancytopenia", "Neutropenia_Agranulocytosis": "Neutropenia / agranulocytosis",
              "Thrombocytopenia": "Thrombocytopenia", "Leukopenia_Lymphocytopenia":
              "Leukopenia / lymphocytopenia", "Thrombocytopenia_HIT": "Heparin-induced thrombocytopenia",
              "Any_Cytopenia": "Any cytopenia", "Any_Cytopenia_excl_HIT": "Any cytopenia (excl. HIT)"}
    y = np.arange(len(rr))
    col = ["#C44E52" if p < .05 else "#8c8c8c" for p in rr["Fisher_p_2x2"]]
    fig, ax = plt.subplots(1, 2, figsize=(12, 0.55 * len(rr) + 1.8), sharey=True)
    for a, key, title in [(ax[0], "se", "Sensitivity (%)"), (ax[1], "sp", "Specificity (%)")]:
        pts = rr[f"_{key}"] * 100
        lo = pts - rr[f"_{key}_lo"] * 100
        hi = rr[f"_{key}_hi"] * 100 - pts
        for i in y:
            a.errorbar(pts[i], i, xerr=[[lo[i]], [hi[i]]], fmt="o", color=col[i], capsize=3)
        a.set_xlim(0, 100); a.set_xlabel(title); a.grid(axis="x", alpha=.3)
    ax[0].axvline(base, ls="--", color="k", alpha=.5, label=f"Cluster 2 share ({base:.1f}%)")
    ax[1].axvline(100 - base, ls="--", color="k", alpha=.5)
    for i in y:
        ax[0].text(101, i, f"{rr.loc[i,'TP']}/{rr.loc[i,'N_cases']}", va="center", fontsize=8)
    ax[0].set_yticks(y)
    ax[0].set_yticklabels([pretty.get(l, l) for l in rr["Label"]])
    ax[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Cluster 2 concordance with ICD-coded cytopenia categories "
                 "(red: Fisher p<0.05; grey: not significant)", fontsize=10)
    save_fig(os.path.join(figdir, "Fig4_ICD_concordance_forest.png"))
    return tab


def k2_vs_k3(df_cc, outdir):
    ct = pd.crosstab(df_cc["Cluster_K2"], df_cc["Cluster_name"])
    ct.to_csv(os.path.join(outdir, "K2_vs_K3_crosstab.csv"))
    print(ct.to_string())
    labels = ["Modified_SAA_Phenotype"] + [c for c in
              [f"ICD_{x}" for x in ICD_CATEGORY_ORDER] + ["ICD_Any_Cytopenia"] if c in df_cc]
    rows = []
    for l in labels:
        for flag, nm in [("K2_abnormal_flag", "K=2 abnormal cluster"),
                         ("Cluster2_flag", f"K={CHOSEN_K} Cluster 2")]:
            r = screening_validity(df_cc, flag, l, label=l.replace("ICD_", ""))
            r["Definition"] = nm
            rows.append(r)
    out = pd.DataFrame(rows)[["Label", "Definition", "N_cases", "TP", "Sensitivity_%",
                              "Specificity_%", "PPV_%", "Flag_positive_%", "Fisher_p_2x2"]]
    out.to_csv(os.path.join(outdir, "K2_vs_K3_validity_comparison.csv"), index=False)
    print(out.to_string(index=False))
    return out


# ----------------------------------------------------------------------------
# Supervised models + SHAP
# ----------------------------------------------------------------------------
MODEL_ORDER = ["Random Forest", "Extra Trees", "Gradient Boosting", "XGBoost",
               "Logistic Regression", "SVM (RBF)"]
SHAP_SCALE = {"Random Forest": "probability", "Extra Trees": "probability",
              "Gradient Boosting": "log-odds", "XGBoost": "log-odds",
              "Logistic Regression": "log-odds", "SVM (RBF)": "SVM decision margin"}


def make_models(y_train):
    pos = int(y_train.sum()); neg = len(y_train) - pos
    return {
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8,
                                                class_weight="balanced", random_state=RS, n_jobs=-1),
        "Extra Trees": ExtraTreesClassifier(n_estimators=200, max_depth=8,
                                            class_weight="balanced", random_state=RS, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RS),
        "XGBoost": xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                     subsample=0.8, colsample_bytree=0.8,
                                     scale_pos_weight=neg / max(pos, 1), eval_metric="logloss",
                                     random_state=RS, n_jobs=-1),
        "Logistic Regression": Pipeline([("scaler", StandardScaler()),
                                         ("clf", LogisticRegression(class_weight="balanced",
                                                                    max_iter=5000))]),
        "SVM (RBF)": Pipeline([("scaler", StandardScaler()),
                               ("clf", SVC(kernel="rbf", C=1.0, gamma="scale",
                                           class_weight="balanced", random_state=RS))]),
    }


def scores(name, model, X):
    if name == "SVM (RBF)":
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def evaluate(name, model, X, y):
    s = scores(name, model, X)
    p = model.predict(X)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {"ROC_AUC": roc_auc_score(y, s), "PR_AUC": average_precision_score(y, s),
            "Precision": precision_score(y, p, zero_division=0),
            "Recall": recall_score(y, p, zero_division=0), "F1": f1_score(y, p, zero_division=0),
            "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
            "N_test": len(y), "N_pos_test": int(y.sum())}


def fit_eval_split(df, target, feats, tr_idx, te_idx, tag):
    X, y = df[feats], df[target].astype(int)
    Xtr, Xte, ytr, yte = X.iloc[tr_idx], X.iloc[te_idx], y.iloc[tr_idx], y.iloc[te_idx]
    models = make_models(ytr)
    rows, fitted = [], {}
    for name in MODEL_ORDER:
        m = models[name].fit(Xtr, ytr)
        r = {"Run": tag, "Target": target, "N_features": len(feats), "Model": name}
        r.update(evaluate(name, m, Xte, yte))
        rows.append(r)
        fitted[name] = m
    perf = pd.DataFrame(rows).sort_values("PR_AUC", ascending=False)
    return perf, fitted, (Xtr, Xte, ytr, yte)


def repeated_cv(df, target, feats, n_repeats, grouped, tag):
    X, y, g = df[feats], df[target].astype(int), df["subject_id"]
    rows = []
    for r in range(n_repeats):
        if grouped:
            spl = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RS + r).split(X, y, g)
        else:
            spl = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS + r).split(X, y)
        for f, (tr, te) in enumerate(spl):
            models = make_models(y.iloc[tr])
            for name in MODEL_ORDER:
                m = models[name].fit(X.iloc[tr], y.iloc[tr])
                s = scores(name, m, X.iloc[te])
                rows.append({"Repeat": r, "Fold": f, "Model": name,
                             "ROC_AUC": roc_auc_score(y.iloc[te], s),
                             "PR_AUC": average_precision_score(y.iloc[te], s)})
        print(f"  [{tag}] repeat {r+1}/{n_repeats} done")
    raw = pd.DataFrame(rows)
    raw.to_csv(os.path.join(OUTDIR, f"CV_folds_{tag}.csv"), index=False)
    summ = raw.groupby("Model").agg(
        PR_AUC_mean=("PR_AUC", "mean"), PR_AUC_sd=("PR_AUC", "std"),
        PR_AUC_p2_5=("PR_AUC", lambda v: np.percentile(v, 2.5)),
        PR_AUC_p97_5=("PR_AUC", lambda v: np.percentile(v, 97.5)),
        ROC_AUC_mean=("ROC_AUC", "mean"), ROC_AUC_sd=("ROC_AUC", "std"),
        ROC_AUC_p2_5=("ROC_AUC", lambda v: np.percentile(v, 2.5)),
        ROC_AUC_p97_5=("ROC_AUC", lambda v: np.percentile(v, 97.5)),
        N_folds=("PR_AUC", "size")).round(3).sort_values("PR_AUC_mean", ascending=False)
    summ.to_csv(os.path.join(OUTDIR, f"CV_summary_{tag}.csv"))
    print(summ.to_string())
    return summ


def _pos_class(sv):
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return sv


def compute_shap(name, model, Xtr, Xte, feats):
    if name == "SVM (RBF)":
        Xs = Xte.sample(n=min(100, len(Xte)), random_state=RS)
        bg = Xtr.sample(n=min(50, len(Xtr)), random_state=RS)
        f = lambda a: model.decision_function(pd.DataFrame(a, columns=feats))
        ex = shap.KernelExplainer(f, bg.values)
        sv = np.asarray(ex.shap_values(Xs.values, nsamples=500, silent=True))
        return sv, Xs
    Xs = Xte.sample(n=min(1000, len(Xte)), random_state=RS)
    if name in ("Random Forest", "Extra Trees", "Gradient Boosting"):
        sv = _pos_class(shap.TreeExplainer(model).shap_values(Xs))
    elif name == "XGBoost":
        contrib = model.get_booster().predict(xgb.DMatrix(Xs), pred_contribs=True)
        sv = contrib[:, :-1]
    elif name == "Logistic Regression":
        sc, clf = model.named_steps["scaler"], model.named_steps["clf"]
        ex = shap.LinearExplainer(clf, sc.transform(Xtr))
        sv = _pos_class(ex.shap_values(sc.transform(Xs)))
    return sv, Xs


def shap_for_models(fitted, split, feats, names, tag, figdir, outdir, dependence_for=None):
    Xtr, Xte, _, _ = split
    imp_rows, summary = [], []
    for name in names:
        sv, Xs = compute_shap(name, fitted[name], Xtr, Xte, feats)
        mabs = np.abs(sv).mean(axis=0)
        order = np.argsort(-mabs)
        for rank, i in enumerate(order, 1):
            imp_rows.append({"Run": tag, "Model": name, "Rank": rank, "Feature": feats[i],
                             "Mean_abs_SHAP": round(float(mabs[i]), 4),
                             "SHAP_scale": SHAP_SCALE[name], "N_explained": len(Xs)})
        summary.append({"Run": tag, "Model": name, "SHAP_scale": SHAP_SCALE[name],
                        "Top1": f"{feats[order[0]]} ({mabs[order[0]]:.3f})",
                        "Top2": f"{feats[order[1]]} ({mabs[order[1]]:.3f})",
                        "Top3": f"{feats[order[2]]} ({mabs[order[2]]:.3f})",
                        "Top1_over_Top2": round(float(mabs[order[0]] / mabs[order[1]]), 2)})
        slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        plt.figure()
        shap.summary_plot(sv, Xs, show=False)
        plt.title(f"{name} — {tag}", fontsize=10)
        save_fig(os.path.join(figdir, f"SHAP_beeswarm_{tag}_{slug}.png"))
        plt.figure()
        shap.summary_plot(sv, Xs, plot_type="bar", show=False)
        plt.title(f"{name} — mean |SHAP| ({SHAP_SCALE[name]})", fontsize=10)
        save_fig(os.path.join(figdir, f"SHAP_bar_{tag}_{slug}.png"))
        if dependence_for and name == dependence_for:
            shap.dependence_plot(feats[order[0]], sv, Xs, show=False)
            plt.title(f"{name}: SHAP dependence of {feats[order[0]]}", fontsize=10)
            save_fig(os.path.join(figdir, f"SHAP_dependence_{tag}_{slug}.png"))
        print(f"  SHAP {name}: {summary[-1]['Top1']} > {summary[-1]['Top2']} > "
              f"{summary[-1]['Top3']}  (ratio {summary[-1]['Top1_over_Top2']})")
    imp = pd.DataFrame(imp_rows)
    imp.to_csv(os.path.join(outdir, f"SHAP_importance_{tag}.csv"), index=False)
    summ = pd.DataFrame(summary)
    summ.to_csv(os.path.join(outdir, f"Table4_SHAP_top_features_{tag}.csv"), index=False)
    return imp, summ


def model_comparison_figure(perf, figdir):
    p = perf.set_index("Model").loc[[m for m in perf["Model"]]]
    x = np.arange(len(p)); w = .38
    fig, ax = plt.subplots(figsize=(10, 5.5))
    b1 = ax.bar(x - w/2, p["ROC_AUC"], w, label="ROC-AUC", color="#4C72B0")
    b2 = ax.bar(x + w/2, p["PR_AUC"], w, label="PR-AUC (average precision)", color="#DD8452")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + .01, f"{b.get_height():.3f}",
                    ha="center", fontsize=8)
    ax.axhline(perf["N_pos_test"].iloc[0] / perf["N_test"].iloc[0], ls="--", color="gray",
               label="PR-AUC baseline (prevalence)")
    ax.set_xticks(x); ax.set_xticklabels(p.index, rotation=20)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score"); ax.legend()
    ax.set_title("Held-out test set (stratified admission-level 80/20 split): ICD_Any_Cytopenia")
    save_fig(os.path.join(figdir, "Fig5_model_comparison.png"))


def supervised_block(df_cc, outdir, figdir, cv_repeats):
    feats9 = CORE9
    y = df_cc["ICD_Any_Cytopenia"].astype(int)
    idx = np.arange(len(df_cc))

    banner("STEP 10a: Six classifiers — stratified admission-level 80/20 split (Table 3)")
    tr, te = train_test_split(idx, test_size=0.2, random_state=RS, stratify=y)
    perf, fitted, split = fit_eval_split(df_cc, "ICD_Any_Cytopenia", feats9, tr, te,
                                         "primary_admission_split")
    perf.round(3).to_csv(os.path.join(outdir, "Table3_test_split_performance.csv"), index=False)
    print(f"N={len(df_cc)}; positives={int(y.sum())} ({y.mean()*100:.2f}%); "
          f"test n={len(te)} with {int(y.iloc[te].sum())} positives")
    print(perf.round(3).to_string(index=False))
    model_comparison_figure(perf, figdir)

    banner("STEP 10b: Repeated stratified 5-fold CV (admission-level and patient-grouped)")
    cv_adm = repeated_cv(df_cc, "ICD_Any_Cytopenia", feats9, cv_repeats, False, "admission_level")
    cv_grp = repeated_cv(df_cc, "ICD_Any_Cytopenia", feats9, cv_repeats, True, "patient_grouped")
    best = cv_adm.index[0]
    print(f"\nPre-specified best model (highest mean repeated-CV PR-AUC, admission-level): {best}")
    with open(os.path.join(outdir, "best_model.txt"), "w") as f:
        f.write(f"{best}\n")

    banner("STEP 10c: Patient-disjoint 80/20 split (StratifiedGroupKFold on subject_id)")
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RS)
    trg, teg = next(sgkf.split(df_cc[feats9], y, df_cc["subject_id"]))
    assert not set(df_cc["subject_id"].iloc[trg]) & set(df_cc["subject_id"].iloc[teg])
    perf_g, _, _ = fit_eval_split(df_cc, "ICD_Any_Cytopenia", feats9, trg, teg, "patient_disjoint")
    perf_g.round(3).to_csv(os.path.join(outdir, "patient_disjoint_split_performance.csv"), index=False)
    print(f"Train admissions={len(trg)} ({df_cc['subject_id'].iloc[trg].nunique()} patients); "
          f"test admissions={len(teg)} ({df_cc['subject_id'].iloc[teg].nunique()} patients, "
          f"{int(y.iloc[teg].sum())} positive)")
    print(perf_g.round(3).to_string(index=False))

    def _rank(models):
        return pd.Series(range(1, len(models) + 1), index=list(models))
    rank = pd.DataFrame({"Test_split_rank": _rank(perf["Model"]),
                         "CV_admission_rank": _rank(cv_adm.index),
                         "CV_patient_grouped_rank": _rank(cv_grp.index),
                         "Patient_disjoint_rank": _rank(perf_g["Model"])}).loc[MODEL_ORDER]
    rank.to_csv(os.path.join(outdir, "model_rank_consistency.csv"))
    print("\nPR-AUC rank of each model across evaluation designs:\n" + rank.to_string())

    banner("STEP 11: SHAP for all six models (primary target)")
    shap_for_models(fitted, split, feats9, MODEL_ORDER, "primary", figdir, outdir,
                    dependence_for=best)

    banner(f"STEP 12: Sensitivity analyses with the pre-specified best model ({best})")
    # (a) multi-lineage target
    yp = df_cc["ICD_Pancytopenia"].astype(int)
    trp, tep = train_test_split(idx, test_size=0.2, random_state=RS, stratify=yp)
    perf_p, fit_p, split_p = fit_eval_split(df_cc, "ICD_Pancytopenia", feats9, trp, tep,
                                            "sensitivity_pancytopenia")
    perf_p.round(3).to_csv(os.path.join(outdir, "sensitivity_pancytopenia_performance.csv"),
                           index=False)
    print(f"Pancytopenia: {int(yp.sum())}/{len(yp)} ({yp.mean()*100:.2f}%); "
          f"test positives={int(yp.iloc[tep].sum())}")
    print(perf_p.round(3).to_string(index=False))
    _, sum_p = shap_for_models(fit_p, split_p, feats9, [best], "pancytopenia", figdir, outdir,
                               dependence_for=best)
    # (b) platelet ablation (same split as primary)
    feats8 = [f for f in CORE9 if f != "Platelet Count"]
    perf_a, fit_a, split_a = fit_eval_split(df_cc, "ICD_Any_Cytopenia", feats8, tr, te,
                                            "sensitivity_platelet_excluded")
    perf_a.round(3).to_csv(os.path.join(outdir, "sensitivity_platelet_excluded_performance.csv"),
                           index=False)
    print(perf_a.round(3).to_string(index=False))
    _, sum_a = shap_for_models(fit_a, split_a, feats8, [best], "platelet_excluded", figdir,
                               outdir)

    cols = ["ROC_AUC", "PR_AUC", "Precision", "Recall", "F1"]
    r9 = perf.set_index("Model").loc[best, cols]
    r8 = perf_a.set_index("Model").loc[best, cols]
    t5 = pd.DataFrame([r9, r8, r8 - r9],
                      index=[f"{best}: 9 CBC features", f"{best}: 8 features (platelet excluded)",
                             "Absolute change (8 - 9)"]).round(3)
    rp = perf_p.set_index("Model").loc[best]
    t5.loc[f"{best}: pancytopenia target (9 features)"] = rp[cols].round(3)
    t5.to_csv(os.path.join(outdir, "Table5_sensitivity_best_model.csv"))
    print("\nTable 5:\n" + t5.to_string())
    print(f"Pancytopenia recall at default threshold: {rp['TP']}/{rp['TP']+rp['FN']}")
    return best


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
OUTDIR = "outputs"


def main():
    global OUTDIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="symile_mimic_data.csv")
    ap.add_argument("--diagnoses_icd", default="diagnoses_icd.csv")
    ap.add_argument("--d_icd_diagnoses", default="d_icd_diagnoses.csv")
    ap.add_argument("--outdir", default="outputs")
    ap.add_argument("--n_bootstrap", type=int, default=50)
    ap.add_argument("--n_gap_ref", type=int, default=10)
    ap.add_argument("--kmax", type=int, default=10)
    ap.add_argument("--cv_repeats", type=int, default=3)
    ap.add_argument("--fast", action="store_true",
                    help="quick functional check only (5 bootstraps, 3 gap refs, K<=5, 1 CV repeat)")
    ap.add_argument("--no_zip", action="store_true")
    args, _ = ap.parse_known_args()
    if args.fast:
        args.n_bootstrap, args.n_gap_ref, args.kmax, args.cv_repeats = 5, 3, 5, 1

    OUTDIR = args.outdir
    figdir = os.path.join(OUTDIR, "figures")
    os.makedirs(figdir, exist_ok=True)
    sys.stdout = Tee(os.path.join(OUTDIR, "run_log.txt"))
    print(f"Pipeline v4 | numpy {np.__version__} | pandas {pd.__version__} | "
          f"shap {shap.__version__} | xgboost {xgb.__version__}")
    print(f"Settings: bootstrap={args.n_bootstrap}, gap_ref={args.n_gap_ref}, "
          f"K=2..{args.kmax}, CV repeats={args.cv_repeats}, fast={args.fast}")

    args.input = colab_upload_if_missing(args.input, "symile_mimic_data.csv (REQUIRED)")
    if not args.input or not os.path.exists(args.input):
        sys.exit(f"Input file not found: {args.input}")
    if in_colab() and not os.path.exists(args.diagnoses_icd):
        if input("Upload diagnoses_icd.csv (+ d_icd_diagnoses.csv) for ICD validation, "
                 "classifiers and SHAP? [y/N]: ").strip().lower() == "y":
            args.diagnoses_icd = colab_upload_if_missing(args.diagnoses_icd, "diagnoses_icd.csv")
            args.d_icd_diagnoses = colab_upload_if_missing(args.d_icd_diagnoses,
                                                           "d_icd_diagnoses.csv")
    # auto-fix swapped ICD files
    def cols(p):
        try:
            return set(c.strip().lower() for c in pd.read_csv(p, nrows=0).columns)
        except Exception:
            return set()
    if args.diagnoses_icd and "long_title" in cols(args.diagnoses_icd) and \
            "hadm_id" in cols(args.d_icd_diagnoses):
        print("NOTE: ICD files appear swapped — correcting.")
        args.diagnoses_icd, args.d_icd_diagnoses = args.d_icd_diagnoses, args.diagnoses_icd

    banner("STEP 1: Load data and verify one row per admission")
    df = load_data(args.input)
    df = ensure_one_row_per_admission(df, OUTDIR)

    banner("STEP 2: Missingness audit")
    missingness_report(df, OUTDIR)

    banner("STEP 3: ANC derivation and modified phenotype")
    df = build_anc(df, OUTDIR)
    df = build_modified_label(df)

    banner("STEP 4: Complete-case cohort, K selection (K=2..%d)" % args.kmax)
    cc = df[CORE9].notna().all(axis=1)
    df_cc = df[cc].copy().reset_index(drop=True)
    print(f"Complete cases: {cc.sum()}/{len(df)} ({cc.mean()*100:.2f}%); "
          f"patients={df_cc['subject_id'].nunique()}")
    X = StandardScaler().fit_transform(df_cc[CORE9])
    k_selection(X, list(range(2, args.kmax + 1)), args.n_bootstrap, args.n_gap_ref,
                OUTDIR, figdir)

    banner(f"STEP 5: Final K={CHOSEN_K} clustering, profiles (Table 2), cytopenia rates")
    df_cc = fit_final_clusters(df_cc, X)
    cluster_tables(df_cc, OUTDIR)
    modified_label_counts(df, df_cc, OUTDIR)

    banner("STEP 6: Correlation, PCA, Kruskal-Wallis, Dunn")
    correlation_and_pca(df_cc, X, OUTDIR, figdir)
    kruskal_dunn(df_cc, OUTDIR)

    banner("STEP 7: Missing-data sensitivity (median imputation)")
    missing_data_sensitivity(df, df_cc, OUTDIR)

    banner("STEP 8: Rule-based validation — Cluster 2 vs modified phenotype")
    rv = tidy([screening_validity(df_cc, "Cluster2_flag", "Modified_SAA_Phenotype"),
               screening_validity(df_cc, "Cluster2_flag", "Modified_vSAA_Phenotype")])
    rv.to_csv(os.path.join(OUTDIR, "rule_based_validation_cluster2.csv"), index=False)
    print(rv.T.to_string())

    if args.diagnoses_icd and os.path.exists(args.diagnoses_icd):
        banner("STEP 9: ICD-coded validation (complete-case cohort)")
        check_icd_reference(args.d_icd_diagnoses, OUTDIR)
        df_cc = add_icd_flags(df_cc, args.diagnoses_icd, OUTDIR)
        icd_validation(df_cc, OUTDIR, figdir)
        banner("STEP 9b: K=2 vs K=3 comparison")
        k2_vs_k3(df_cc, OUTDIR)
        supervised_block(df_cc, OUTDIR, figdir, args.cv_repeats)
    else:
        print("\n[SKIPPED] diagnoses_icd.csv not provided: ICD validation, classifiers and SHAP "
              "were not run.")
        banner("STEP 9b: K=2 vs K=3 comparison (modified phenotype only)")
        k2_vs_k3(df_cc, OUTDIR)

    df_cc.drop(columns=["_hadm"], errors="ignore").to_csv(
        os.path.join(OUTDIR, "Clustered_data_with_labels.csv"), index=False)
    print(f"\nDone. All outputs in {os.path.abspath(OUTDIR)}")
    sys.stdout.flush()

    if in_colab() and not args.no_zip:
        import shutil
        z = shutil.make_archive(os.path.abspath(OUTDIR) + "_results", "zip", OUTDIR)
        from google.colab import files
        files.download(z)


if __name__ == "__main__":
    main()
