# Symile-MIMIC aplastic-like phenotype clustering pipeline

Python code for clustering hospital admissions by nine complete blood count (CBC) indices in the Symile-MIMIC cohort, checking the clusters against a blood-count rule and ICD-coded cytopenias, and comparing six classifiers with SHAP explanations.

> Research use only. The blood-count rule in this code (ANC < 0.5 and platelets < 20 x10^9/L) is not a diagnosis of aplastic anaemia and is not the complete Camitta definition, because the dataset has no reticulocyte counts or marrow cellularity.

## Repository contents

```text
├── README.md
├── CHANGELOG.md
├── CITATION.cff
├── LICENSE
├── requirements.txt
├── .gitignore
└── scripts/
    ├── symile_mimic_pipeline_v4.py
    ├── symile_mimic_pipeline_v5_addon.py
    ├── symile_mimic_pipeline_v6_addon.py
    ├── symile_mimic_pipeline_v7_shap_addon.py
    └── archive/
        └── symile_mimic_pipeline_v3.py
```

| Script | Stage | Analyses |
|---|---|---|
| `symile_mimic_pipeline_v4.py` | Initial submission | Missingness, ANC derivation, choice of K, K-means (K=3), rule-based and ICD validation, six classifiers, repeated cross-validation, patient-disjoint split, SHAP, sensitivity analyses |
| `symile_mimic_pipeline_v5_addon.py` | Revision | First-admission-only clustering, reduced and transformed feature sets, platelet-only comparators, training-chosen thresholds, direct versus derived ANC at cut-offs, drug-induced exclusion with D70.2, model selection on training data only, patient-level bootstrap intervals |
| `symile_mimic_pipeline_v6_addon.py` | Revision | Clustering of held-out patients alone versus frozen centroids, Cluster 2 versus platelet and ANC thresholds, Hopkins statistic, Gaussian mixture and Ward clustering, models versus platelet count on the patient-disjoint split, derived-ANC and missing-differential checks |
| `symile_mimic_pipeline_v7_shap_addon.py` | Revision | Grouped SHAP, grouped permutation importance, stability of SHAP ranks across patient-level bootstrap resamples |

The v5, v6 and v7 scripts import v4 for the cohort, clusters, ICD flags and models, so they need the v4 file. They do not depend on one another. The v3 script is the one published in release 2.2 and is kept for reference only.

## Installation

Use Python 3.10 to 3.13.

```bash
git clone https://github.com/Divi924/Symile-mimic-aplastic-phenotype.git
cd Symile-mimic-aplastic-phenotype
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`scikit-learn` is pinned to 1.6.1 because the shuffling in `StratifiedGroupKFold` differs between versions, which changes the patient-disjoint split.

## Input files

No clinical data are included. Obtain the data under the applicable PhysioNet data use agreement and place these files in the project root:

- `symile_mimic_data.csv`: one row per admission, with `subject_id`, `hadm_id` and the laboratory columns named by MIMIC-IV item ID (see `ITEMID_MAP` in v4). The v5 script also needs `admittime` and `gender`. The v6 script uses `age` and `admission_type` when present.
- `diagnoses_icd.csv`: the MIMIC-IV diagnosis table (`subject_id`, `hadm_id`, `icd_code`, `icd_version`). It is optional for v4, which otherwise skips ICD validation, the classifiers and SHAP. It is required for v5, v6 and v7.
- `d_icd_diagnoses.csv`: the ICD code dictionary. Optional, used by v4 to check the code list.

## Running the scripts

Run these from the project root.

```bash
python scripts/symile_mimic_pipeline_v4.py --input symile_mimic_data.csv \
    --diagnoses_icd diagnoses_icd.csv --d_icd_diagnoses d_icd_diagnoses.csv --outdir outputs

python scripts/symile_mimic_pipeline_v5_addon.py --input symile_mimic_data.csv \
    --diagnoses_icd diagnoses_icd.csv --v4 scripts/symile_mimic_pipeline_v4.py --outdir outputs_v5

python scripts/symile_mimic_pipeline_v6_addon.py --input symile_mimic_data.csv \
    --diagnoses_icd diagnoses_icd.csv --v4 scripts/symile_mimic_pipeline_v4.py --outdir outputs_v6

python scripts/symile_mimic_pipeline_v7_shap_addon.py --input symile_mimic_data.csv \
    --diagnoses_icd diagnoses_icd.csv --v4 scripts/symile_mimic_pipeline_v4.py --outdir outputs_v7
```

On Windows PowerShell, put each command on one line without the backslashes. In v4, v6 and v7, `--fast` runs a quick functional check with fewer repeats; do not report numbers from a `--fast` run.

As a check that the cohort and clusters match the manuscript, v5 and v6 print the cluster sizes, which should be 5555, 2423 and 3591.

## Outputs

Each script writes CSV tables and a run log to its `--outdir`. The v4 script also writes figures to `outputs/figures/`.

Some outputs hold admission-level rows and must not be shared or committed: `Clustered_data_with_labels.csv` and `cytopenia_diagnoses_matched.csv`, and the v6 file whose name starts with `A5_rule_positive_ANC_sources`. The v6 run log also prints individual ANC values. The `.gitignore` excludes CSV files, output folders and run logs.

## Limitations

- The rule uses peripheral blood counts only.
- ICD codes depend on coding practice and on the code list in `CYTOPENIA_ICD_CODES`.
- All data come from one source cohort; there is no external validation.
- Known issue in v4: the Figure 4 step can stop with `'xerr' must not contain negative values` when an ICD category has 100% sensitivity or specificity. This is a rounding error in the plotted interval and does not affect the tables.

## Citation

Cite the Zenodo record of the release you used. Release 2.2 (v3 script only) is https://doi.org/10.5281/zenodo.23312615. Author details are in `CITATION.cff`.

## License

MIT. See `LICENSE`.
