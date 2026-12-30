# Changelog

## 3.0

- Added `scripts/symile_mimic_pipeline_v4.py`, the pipeline used for the initial manuscript submission. It trains six classifiers, runs repeated and patient-grouped cross-validation, corrects the ICD code list and reports Wilson confidence intervals and Fisher's exact tests. The full list of changes from v3 is in the script's header.
- Added three scripts with analyses made during peer review: `symile_mimic_pipeline_v5_addon.py`, `symile_mimic_pipeline_v6_addon.py` and `symile_mimic_pipeline_v7_shap_addon.py`. They import v4 and do not change its results.
- Moved the script published in release 2.2 to `scripts/archive/symile_mimic_pipeline_v3.py`. Its content is unchanged.
- Added `xgboost` to `requirements.txt` and pinned `scikit-learn` to 1.6.1.
- Completed the author, licence and repository details, and rewrote the README for the four scripts.
- Extended `.gitignore` to cover the output folders and run logs of all four scripts.
- Removed `PRE_PUBLICATION_CHECKLIST.txt`.

## 2.2

- First public release, containing `scripts/symile_mimic_pipeline.py` (v3). Archived at https://doi.org/10.5281/zenodo.23312615.
