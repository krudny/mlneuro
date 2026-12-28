# Project status and hand-over

Where the project stands after Part 1 (data and preprocessing, branch `feat/data`) and what is left
for the next stages. Read this first, then `README.md` (contracts, run order) and `docs/data_notes.md`
(findings about the real files and the decisions taken).

## Part 1: done (A, data and preprocessing)

Nothing in this part trains a model.

| Area | State | Where |
|---|---|---|
| Config | frozen dataclasses loaded from YAML, one seed (42) | `config.py`, `configs/default.yaml` |
| Labels | `labels.csv`: 62 subjects (31 neurotypical, 31 spina bifida) with age, SRR quality, reconstruction method, surgery status, QC flags | `data/labels.py`, `data/metadata.py` |
| Overrides | answers to open data questions go into a CSV, not into code | `configs/metadata_overrides.csv` |
| Preprocessing | RAS, brain bbox crop, resample, centre crop/pad, percentile clip, z-score inside the mask; cached as float16 `.npy` plus a uint8 mask; the cache is fingerprinted, so a changed configuration is never reused silently | `data/preprocessing.py`, `data/cache.py` |
| Folds | 5 folds x 3 repeats, grouped by subject, stratified by label x reconstruction method | `data/splits.py`, `folds.csv` |
| Dataset | `FetalMRIDataset` (needs `preprocessing=`), MONAI train and eval transforms, deterministic per-item augmentation | `data/dataset.py`, `data/transforms.py` |
| Segmentation features | tissue volumes, fractions, ventricle/cerebellum ratio | `data/features.py`, `features.csv` |
| Baselines | `cv_auc` scores any logistic model under the shared folds (does not import torch) | `evaluation/baselines.py` |
| CLI | `uv run fmri all` (about 46 s on the real archive), or one step at a time | `cli.py` |
| EDA | class balance, confounders, baselines | `notebooks/01_eda.ipynb` |
| Quality | 261 tests, 100 % branch coverage, pre-commit, ruff, pyright | `tests/` |

Quick start for a teammate: `uv sync`, `uv run pre-commit install`, place the archive in
`data/raw/feta_2.4/` and `data/participants.tsv`, then `uv run fmri all`.

### Numbers to remember

* ROC-AUC of confounders alone, under the shared folds: gestational age 0.727, SRR quality 0.826,
  reconstruction method 0.662, the three together 0.857. The reference segmentation feature,
  log(ventricle/cerebellum), reaches 0.889. A CNN has to beat these clearly before its result is
  called anatomical.
* Neurotypical subjects are older (28.8 vs 26.0 weeks); 25 of 31 spina bifida reconstructions are
  `mial`; all 40 `mial` volumes have tilted voxel grids (up to 32 degrees).

### Decisions and open questions that matter downstream

* **Cohort**: 62 subjects, not the 34 / 36 of the project text: sub-081..090 are in the table but not in
  the archive; 18 other pathologies are excluded.
* **Surgery status** is known for 5 spina bifida subjects only (`postop` 4, `preop` 1); the rest is
  `unknown`. A pre/post analysis is not possible without more information from the team lead.
* **Scanner site** is not available (all GE), so it is not analysed.
* **Preprocessing grid** (1.0 mm, 128^3) is provisional; changing it changes the fingerprint and needs
  `uv run fmri preprocess`.
* **The cache is masked by the ground-truth segmentation**, so a new scan without a manual
  segmentation cannot be processed, and the mask silhouette could be a shortcut. See "Known
  limitations" in `README.md`.
* **Segmentation maps are not a model input by default** (they encode the diagnosis); using them is a
  labelled experiment.
* **torch is capped to `>=2.15.0,<2.16`**: MONAI 1.6.2 does not import on torch 2.16.

## Part 2: to do (B, baselines and evaluation)

Build on the data contracts in `README.md`; do not change them without telling the team.

1. **Feature baselines** under the shared folds with `evaluation.baselines.cv_auc`: segmentation
   volumes (`features.csv`), then radiomics if time allows. Report mean +- std over the 15 folds.
2. **Confounder-only baselines** as the floor to beat: age, SRR quality, reconstruction method (numbers
   above are the starting point).
3. **3D CNN**: a small CNN from scratch and a pretrained 3D ResNet10 (MedicalNet weights, MONAI
   `resnet10`). The item shape is the configured `target_shape`, one channel, so both fit.
   Use `FetalMRIDataset` with `train_transforms`, `eval_transforms` and `get_fold`; the models go
   in `src/fetal_mri_spina_bifida_xai/models/` (scope `models`).
4. **Evaluation**: ROC-AUC, balanced accuracy, sensitivity and specificity per fold, aggregated over
   repeats; confidence intervals by subject, never by volume.
5. **Confounder checks on the CNN**: AUC inside strata (`mial` vs `irtk`, young vs old), AUC when the
   age or SRR quality is regressed out, and the mask ablation (dilated or box mask instead of the
   exact segmentation) described in `README.md`.
6. Sensitivity runs with and without the most tilted volumes (`qc_flag=oblique_affine`) and with the
   `ga_conflict` subject (sub-006) removed.
7. Tests: a smoke test pushing one batch through each model, and an "overfit eight samples" test
   (`@pytest.mark.slow`, on CPU), as required in `CLAUDE.md`.

## Part 3: to do (C, explainability and discussion)

1. **3D Grad-CAM** (and attention maps if the model has them) for the Part 2 models, in
   `src/fetal_mri_spina_bifida_xai/xai/`. Maps must be computed on held-out folds only.
2. **Overlay with the segmentation**: how much of the attribution falls on ventricles, cerebellum and
   brainstem (the Chiari II signature) versus the brain edge. The tissue labels (`dseg`) come from the raw
   archive and are for this analysis only, never a model input; the cached mask is just the brain.
3. **Confounder analysis of the explanations**: attribution on the mask boundary, dependence on
   gestational age and reconstruction method, comparison between correctly and wrongly classified
   subjects, and with the dilated mask from the ablation.
4. Visual figures through `viz.py` (slice montages), saved to `reports/` (git-ignored: they show MRI).
5. **Discussion for the report**: tiny cohort, 62 subjects, exploratory not clinical, unknown surgery
   status, no site information, labels from the participants table, the masked-cache limitation.

## Working rules (summary)

Details are in `CLAUDE.md`. Short version: branch `feat/<area>`, never commit to `master`, one commit
per concern with its tests, `uv run pre-commit run --all-files` and `uv run pytest --cov` before
every commit, no data or MRI-derived files in git, no `--no-verify`, no co-author trailers.
