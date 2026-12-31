# fetal-mri-spina-bifida-xai

Explainable 3D deep learning for classifying neurotypical vs spina bifida fetal brain MRI (FeTA
dataset), with Grad-CAM/attention maps and confounder analysis. University project; results are
exploratory, not clinical.

This README covers the data pipeline, the models and their evaluation, and the explanations. Rules for contributors: [`CLAUDE.md`](CLAUDE.md). The run order is in
"Running the pipeline" and the file formats in "Data contracts" below. What the real files look like
and which decisions were taken: [`docs/data_notes.md`](docs/data_notes.md).

## Setup

```bash
uv sync                        # .venv from uv.lock (Python 3.12)
uv run pre-commit install      # once per clone
uv run pytest                  # the whole suite, no data needed
```

If `uv sync` fails with a TLS `UnknownIssuer` error (a proxy with its own certificate), run
`uv sync --system-certs`. Always prefix Python commands with `uv run`. `torch` is capped below 2.16 in `pyproject.toml`
because MONAI 1.6.2 does not import on torch 2.16 (lift the cap together with a newer MONAI).

## Quick start

From a fresh clone to the results. You need [uv](https://docs.astral.sh/uv/) and the FeTA 2.4
archive; all commands run from the repository root.

1. Install the environment (add `--system-certs` if it fails with a TLS `UnknownIssuer` error):

   ```bash
   uv sync
   ```

2. Put the extracted archive in `data/raw/feta_2.4/` and the extended participants table (the one
   with the `Spina Bifida` diagnosis, for example `participants-detailed.tsv`) at
   `data/participants.tsv`:

   ```bash
   cp data/raw/feta_2.4/participants-detailed.tsv data/participants.tsv
   ```

3. Prepare the data and look at `reports/qc/*.png`:

   ```bash
   uv run fmri all
   ```

4. Train the four models. This takes hours, and `resnet18` is by far the slowest. For a quick
   result train one model only (`uv run fmri train --model resnet18_ft`):

   ```bash
   uv run fmri train
   ```

5. Run the mask ablation, compare everything and explain the predictions:

   ```bash
   uv run fmri ablate
   ```

   ```bash
   uv run fmri evaluate
   ```

   ```bash
   uv run fmri explain
   ```

6. Render the results notebook and open `reports/02_results_and_discussion.html`:

   ```bash
   uv run jupyter nbconvert --to html --execute notebooks/02_results_and_discussion.ipynb --output-dir reports
   ```

On macOS, prefix a long command with `caffeinate -i` so that the machine does not sleep. A run that
is interrupted has to be restarted for that model: finished folds are not skipped.

## Data placement

Data is git-ignored; nothing derived from the scans is ever committed.

```
data/raw/feta_2.4/            the extracted FeTA 2.4 archive (BIDS: sub-001 .. sub-080)
data/participants.tsv         the extended participants table (spina bifida diagnosis)
```

All paths come from [`configs/default.yaml`](configs/default.yaml).

## Running the pipeline

Everything is one command, `fmri` (or `python -m fetal_mri_spina_bifida_xai`), with a subcommand per step.
Each step reads the output of the previous one; `--config` selects another YAML file.

```bash
uv run fmri prepare-labels   # -> data/labels.csv
uv run fmri preprocess       # -> data/processed/*.npy   (idempotent, ~10 s)
uv run fmri qc               # -> reports/qc/*.png       (look at them!)
uv run fmri folds            # -> data/folds.csv
uv run fmri features         # -> data/features.csv, reports/seg_features_by_class.png
uv run fmri all              # the five steps above, in this order; stops at the first failure
```

The exit code is 0 on success and 1 if an input is missing or invalid (the reason is printed to
stderr, for example the name of a missing image).

The EDA is [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) (committed without outputs; open it in
Jupyter or run `uv run jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --output-dir reports`).

## Models and evaluation

```bash
uv run fmri train       # all four models, repeat 0 -> reports/models/
uv run fmri evaluate    # models and baselines -> reports/evaluation/
```

| Model (`--model`) | What is trained |
|---|---|
| `small_cnn` | three convolution blocks, from scratch |
| `resnet18` | the whole 3D ResNet-18, starting from MedicalNet weights |
| `resnet18_ft` | `layer4` and the head; earlier layers frozen |
| `attention_resnet18` | `layer4`, spatial attention and the head |

`train` options: `--model`, `--repeat N` or `--all-repeats`, `--epochs` (30), `--batch-size` (4),
`--device` (`auto`, `cpu`, `mps`, `cuda`), `--no-pretrained`. The MedicalNet weights are downloaded
from Hugging Face on first use. Each fold holds out 20 % of its training part for early stopping
(patience 7); the test fold is never used to choose anything. Predictions are in
`reports/models/predictions_<run>.csv`, weights next to them (about 130 MB per ResNet fold).

`evaluate` adds the confounder baselines (age, SRR quality, reconstruction method, all three) and a
logistic regression on tissue volumes and fractions, on the same repeats as the models.

## Explainability

```bash
uv run fmri ablate      # resnet18_ft again, images cut with the bounding box (--mask dilated)
uv run fmri evaluate    # again, to include the ablation run
uv run fmri explain     # heatmaps, attribution, confounder tables -> reports/xai/
```

`explain` uses repeat 0 and explains every subject with the model that did not train on it: 3D
Grad-CAM for all models, the attention map for `attention_resnet18`. It writes `tissue_shares.csv`
and `.png`, overlays of the most confident correct and incorrect cases, `confounders.csv` (AUC by
reconstruction method, age half, surgery status) and `sensitivity.csv`. The tissue labels are used
only here, never as a model input. [`notebooks/02_results_and_discussion.ipynb`](notebooks/02_results_and_discussion.ipynb)
shows all of it.

## Data contracts

### `data/labels.csv`: one row per subject (62 rows)

| Column | Meaning |
|---|---|
| `subject_id` | `sub-001` ... (one volume per subject in FeTA 2.4) |
| `label`, `label_name` | 0 `neurotypical`, 1 `spina_bifida` |
| `gestational_age_weeks` | from `data/participants.tsv` |
| `ga_conflict` | True if the archive's own table gives another age (only sub-006) |
| `srr_quality` | super-resolution reconstruction quality rating, about 1 to 3 |
| `recon_method` | `mial` (sub-001..040) or `irtk` (sub-041..080), from the file name |
| `manufacturer` | from the sidecar JSON (GE for everyone, so uninformative) |
| `pathology_detail` | raw free text from the participants table, empty if none |
| `surgery_status` | `none` (neurotypical), `pre`, `post` or `unknown`; see the open questions |
| `image_path`, `seg_path` | POSIX paths **relative to `paths.raw_dir`**; `data.labels.resolve_path(raw_dir, p)` resolves them |
| `qc_flag` | `oblique_affine` if the voxel grid is tilted more than 1 degree, else empty. It describes the **scanner geometry** (the affine), not the pose of the head in the image |

Read it with `data.labels.read_labels(path)`: empty text cells stay `""` (never NaN) and `label`,
`gestational_age_weeks`, `srr_quality` and `ga_conflict` get their numeric and boolean types.

### `data/folds.csv`: `subject_id, repeat, fold`

5 folds x 3 repeats, seed 42 (+ repeat). Grouped by subject and stratified by the **combination of
`label` and `recon_method`** (four strata: only 6 spina bifida subjects are irtk), so every fold sees
all four. `data.splits.get_fold(labels, folds, fold, repeat)` returns `(train_df, val_df)`.

### `data/processed/`

`<image file name without .nii.gz>_image.npy` (float16, `[128, 128, 128]`, RAS, 1 mm, brain-masked,
z-scored inside the brain, background 0) and `_mask.npy` (uint8). The segmentation is used only to
find the brain; its tissue labels never reach the image.

### `FetalMRIDataset(labels_df, processed_dir, transform=None, *, preprocessing)`

Item: `{"image": FloatTensor[1, 128, 128, 128], "label": LongTensor (scalar), "subject_id": str,
"ga": float}`. `data.transforms.train_transforms(seed)` (small affine, left-right flip, noise, intensity
jitter) and `data.transforms.eval_transforms()` are MONAI dictionary transforms on the `image` key. Rotations go
up to 30 degrees because head pose is not aligned in the cache (principal axes of the brain masks are tilted
17 degrees on average, up to 43, measured on the 62 masks); no alignment step is applied. `preprocessing=config.preprocessing` is required: the dataset checks that the cache was built with
those settings (a stale cache raises instead of reaching the model). Shuffle
the training loader: the table is sorted by subject, which means by class and method in blocks.

### `data/features.csv`

Per subject: `vol_mm3_<t>` and `frac_<t>` for the seven tissues (`csf gm wm lv cbm sgm bs`, values 1..7
of `dseg.tsv`), `total_mm3` (all labelled voxels, extra-axial CSF included) and `ratio_lv_cbm`.

## Metadata overrides

[`configs/metadata_overrides.csv`](configs/metadata_overrides.csv) (columns `subject_id,field,value,source`)
is how an answer to an open question is applied without touching code: add a line, rerun
`fmri prepare-labels`. Allowed fields: `gestational_age_weeks`, `surgery_status` (`none|pre|post|unknown`),
`manufacturer`. An unknown field, subject or invalid value is an error. Example for sub-006:

```
sub-006,gestational_age_weeks,24.9,confirmed by the clinic
```

## Open questions and what is assumed meanwhile

| Question | Assumed until answered |
|---|---|
| Images of sub-081..090 (3 neurotypical, 7 spina bifida) exist in the participants table but not in the archive. | We work with the **62** subjects (31 + 31) that have images; the PDF's 34 / 36 refers to the larger release. |
| Spina bifida 38 in the extended table vs 36 in the project text. | Not used; the table is the source. |
| Surgery status of 26 spina bifida subjects (the table says `postop` for 4, `preop` for 1). | `unknown`; nothing is inferred beyond the table's own remarks. |
| Scanner site. | Not available; `manufacturer` is GE for all, so site is not analysed. |
| Gestational age of sub-006 (24.9 archive, 26.9 extended table). | The extended table (26.9), `ga_conflict=True`. |
| Tilted voxel grids: all 40 `rec-mial` volumes (up to 32 degrees), no `rec-irtk` one. | Kept as they are (not deobliqued), flagged in `qc_flag`; analyses should be run with and without the most tilted. |
| Purpose of two pasted `itk` scripts (morphological contour interpolation of label maps). | Not used, `itk` not added. Label maps are only ever resampled with nearest neighbour. |
| Preprocessing grid. | 1.0 mm, 128^3 (the largest brain is 120 mm). Provisional. |

## Confounders to keep in mind

Neurotypical subjects are older (mean 28.8 vs 26.0 weeks), spina bifida reconstructions are rated
worse (SRR 1.9 vs 2.7) and 25 of 31 are `mial`. Alone, in the folds above, gestational age reaches an
ROC-AUC of about 0.73, SRR quality 0.83 and reconstruction method 0.66; the ventricle/cerebellum ratio
reaches 0.89 (`notebooks/01_eda.ipynb`, computed with `evaluation.baselines.cv_auc`, which is also the
function to score any other small model under the same folds). A CNN has to beat these baselines clearly before its result
is called anatomical.

## Known limitations

* **The cache still shows the shape of the manual segmentation.** Images are multiplied by the
  ground-truth brain mask, so the silhouette of that mask (its outline and the sharp edge to a zero
  background) is visible to a CNN and could be used as a shortcut, for example if the outline differs
  between classes or reconstruction methods. The same dependence means a new scan **without** a manual
  segmentation cannot be processed by this pipeline. The pipeline was deliberately not changed here.
  `fmri ablate` repeats the fine-tuned ResNet with a bounding box (or a dilated mask) instead. It
  needs the raw images, because the cached background is already zero.
* Head pose is not aligned (see the dataset section), and `qc_flag` only describes the scanner geometry.
* 62 subjects, three strong confounders (see above): treat every number as exploratory.

## Repository layout

```
src/fetal_mri_spina_bifida_xai/
  config.py cli.py viz.py     configuration, the `fmri` command, figures
  data/                       Part 1
    metadata.py               participants table, sidecars, overrides, surgery status, reconstruction method
    labels.py                 build_labels / read_labels (labels.csv)
    preprocessing.py          array operations and preprocess_volume
    cache.py                  cache file names, fingerprint, batch preprocessing
    splits.py features.py     folds (make_folds, get_fold) and tissue volumes
    dataset.py transforms.py  FetalMRIDataset, MONAI transforms
  models/                     nets.py (four classifiers), trainer.py (cross-validation)
  evaluation/                 baselines.py, metrics.py, confounders.py (strata, mask ablation)
  xai/                        gradcam.py, attribution.py, explain.py, commands.py
tests/                        mirrors src/; synthetic data only
configs/ docs/ notebooks/     config and overrides, data notes, EDA notebook
```

## Quality gates

```bash
uv run pre-commit run --all-files   # ruff, pyright, hygiene hooks
uv run pytest --cov                 # branch coverage of src/
```
