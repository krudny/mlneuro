# Data notes (Phase 0)

Findings about the real files, read on 2026-12-28 from `data/raw/feta_2.4/` and `data/participants.tsv`
(nothing under `data/` was modified). Every number below was computed from those files, not copied
from the project PDF. Code must be written against this document, not against assumptions.

## 0. Key findings (read this first)

1. **Only 62 subjects can be used, not 70-72.** Images exist for `sub-001..sub-080` only: 31 spina
   bifida + 31 neurotypical (+ 18 other pathologies, excluded). `data/participants.tsv` also lists
   `sub-081..sub-090` (7 spina bifida, 3 neurotypical) **without any image or segmentation**. These 10
   must not enter `labels.csv`. The project PDF's 34 / 36 refers to the larger refined release; we hold
   images for 31 / 31 of them. Open question for the user and the teacher.
2. **Diagnosis source** is `data/participants.tsv` (Pathology `Spina Bifida` / `Neurotypical` /
   `Pathological`). It agrees with the archive's own `participants.tsv` on all 80 shared subjects: the
   31 archive `Neurotypical` are `Neurotypical`; the 49 archive `Pathological` are 31 `Spina Bifida` + 18
   `Pathological`.
3. **Discrepancy: gestational age of sub-006** is 24.9 in the archive file and 26.9 in
   `data/participants.tsv`. All other 79 agree. Default: use `data/participants.tsv`, keep the conflict
   on record here (nothing is silently chosen).
4. **Surgery status is partly available**, contrary to the first assumption: the unnamed fifth column of
   `data/participants.tsv` has `SB postop` / `SB preop` remarks for 5 of the 31 spina bifida subjects
   (section 6). For the other 26 it is genuinely unknown. Site is not available anywhere.
5. **Strong confounders:** gestational age, reconstruction method (25 of 31 spina bifida are `mial`),
   and reconstruction quality rating (section 4).

## 1. What is on disk

```
data/
  feta_2.4-<timestamp>-1-001.zip   the downloaded archive (not used)
  participants.tsv                 90 rows, the extended table (see section 3)
  raw/feta_2.4/                    FeTA 2.4, BIDS layout
    participants.tsv               80 rows: participant_id, Pathology, Gestational age
    participants.json              column legend
    dseg.tsv                       label index -> name (section 5)
    rec-mial_T2w.json, rec-irtk_T2w.json   reconstruction descriptions
    sub-001 .. sub-080/anat/       4 files per subject (below)
    derivatives/biometry/biometry.tsv      70 subjects (section 7)
    code/  documentation/FetalAnnotationGuidelines.pdf  CHANGES  README  LICENSE
```

Per subject, exactly one volume, 4 files (80 of 80 subjects):

```
sub-XXX/anat/sub-XXX_rec-<mial|irtk>_T2w.nii.gz     image
sub-XXX/anat/sub-XXX_rec-<mial|irtk>_T2w.json       image sidecar
sub-XXX/anat/sub-XXX_rec-<mial|irtk>_dseg.nii.gz    segmentation
sub-XXX/anat/sub-XXX_rec-<mial|irtk>_dseg.json      segmentation sidecar
```

- sub-001..040 are `rec-mial` (MialSRTK), sub-041..080 are `rec-irtk` (reconstruction method is therefore
  a function of the subject number, and see section 4 for how it lines up with the class).
- One volume per subject: no subject has several reconstructions, so grouping by `subject_id` only
  guards against future additions.
- Subjects `sub-081 .. sub-090` appear in `data/participants.tsv` but **have no image in this archive**.

## 2. Image headers (all 80 subjects)

| Property | Finding |
|---|---|
| Array shape | 256 x 256 x 256 for every image and every segmentation |
| Image dtype | `int16` for the 40 mial, `float32` for the 40 irtk; segmentations are `float32` (integer-valued) |
| Orientation (nibabel axcodes) | `RAS` for all 40 mial, `LAS` for all 40 irtk; segmentation has the same orientation as its image |
| Voxel size, irtk | 0.5 mm isotropic for all 40 |
| Voxel size, mial | not constant: 0.4297 (1), 0.4688 (19), 0.5078 (8), 0.5273 (3), 0.5469 (5), 0.5859 (3), 0.7031 (1) mm, isotropic per subject |
| Intensity range | min 0 everywhere. Per-subject maximum ranges from 499 to 1833 (sub-001, mial: 1588; sub-060, irtk: 574) |
| Mean intensity inside the brain mask | 150-749, mean 388 across subjects; background mean about 5-30 |

Consequences:

- Orientation and voxel size differ **per subject and per reconstruction method**, so preprocessing has to
  reorient every image to one orientation and resample from its own header. Implemented that way
  (`reorient_ras`, `resample` with the zooms of each image); a synthetic test covers a RAS 2 mm scan
  against an LAS 1 mm scan of the same brain.
- Absolute intensities are not comparable across reconstructions (different scales and dtypes). The
  z-score inside the brain mask removes the scale, but any residual intensity texture that still differs
  by method is a possible shortcut for the classifier (see section 4).
- **sub-011 has an oblique affine** (rotation of roughly 30 degrees in the voxel grid; image and
  segmentation affines agree). `nibabel.as_closest_canonical` only flips and swaps axes, so this volume is
  reoriented to the nearest axis-aligned orientation but stays tilted, and its brain bounding box is
  inflated by the tilt. Whether to deoblique (resample onto an axis-aligned grid) is an open question for
  the team lead; it concerns this single subject.
- Brain bounding box (segmentation > 0, after reorientation to RAS), in mm over all 80 subjects: largest
  extent per RAS axis (x, y, z) = 96, 120, 95.5; mean 70.3, 83.5, 69.9; smallest 38.4, 48.8, 44.7. With the
  provisional target of 1 mm and 128^3 voxels the brain fits in every subject: a dry run of
  `preprocess_volume` on all 80 pairs gave no failure and shape (128, 128, 128) with mean 0 / std 1
  inside the mask.

## 3. Labels and metadata

### `data/raw/feta_2.4/participants.tsv` (80 rows, tab separated)

Columns: `participant_id`, `Pathology`, `Gestational age`. `Pathology` is `Neurotypical` (31) or
`Pathological` (49). **This file has no spina bifida diagnosis, no site, no surgery status.**

### `data/participants.tsv` (90 rows, tab separated, placed by the user)

Columns: `participant_id`, `Pathology`, `Gestational age`, `SRR quality rating`, and an **unnamed fifth
column** (pandas reads it as `Unnamed: 4`; the header line ends with a trailing tab) that holds free text.

- `Pathology`: `Spina Bifida` 38, `Neurotypical` 34, `Pathological` 18 (other pathologies).
- `participant_id` is unique, `sub-001 .. sub-090`; the 80 ids of the archive are a subset.
- `Gestational age` is in weeks, no missing values. It matches the archive file except for
  **sub-006: 24.9 in the archive, 26.9 in this file** (open question, which one is right).
- `SRR quality rating` is a number between 1.0 and 3.0 (super-resolution reconstruction quality; 7
  distinct values), no missing values. It differs by class (section 4), so it is another confounder.
- The free-text column has a value for 33 rows. It is where surgery information lives (section 6) and
  where the 10 rows `sub-081 .. sub-090` are marked `Testing data FeTA datat release 1`.

Agreement between the two files on the 80 shared subjects: all 31 archive `Neurotypical` are
`Neurotypical`; the 49 archive `Pathological` split into 31 `Spina Bifida` and 18 `Pathological`. So the
extended file only refines the label, as expected.

### Counts for the project (neurotypical vs spina bifida)

| | Neurotypical | Spina bifida | Other pathology |
|---|---|---|---|
| `data/participants.tsv`, all 90 rows | 34 | 38 | 18 |
| Present in the archive (image + segmentation exist) | **31** | **31** | 18 |
| In the 90-row file but missing from the archive (sub-081..090) | 3 (088, 089, 090) | 7 (081..087) | 0 |

The project PDF mentions 34 neurotypical / 36 spina bifida. The 34 matches the 90-row file. Spina bifida
is 38 there, not 36 (a discrepancy of 2, unexplained), and the archive we can actually train on has only
**31 + 31 = 62 usable subjects**. The 10 subjects sub-081..090 would need images that are not in this
archive.

Label note from `CHANGES`: sub-047 and sub-065 were changed from Normal to Pathological in release 2.2
(both are `Pathological` in both files). Their free-text remarks say the same.

## 4. Confounders (computed on the 62 subjects that can be used)

Gestational age (weeks), from `data/participants.tsv`, subjects present in the archive:

| Class | n | mean | std | min | max |
|---|---|---|---|---|---|
| Neurotypical | 31 | 28.82 | 3.58 | 22.7 | 34.8 |
| Spina bifida | 31 | 25.97 | 2.48 | 20.0 | 30.4 |
| Other pathology (not used) | 18 | 25.89 | 4.14 | 20.1 | 33.1 |

For comparison, over all 90 rows of the TSV (including the 10 subjects without images): neurotypical 34,
mean 28.68, range 21.2-34.8; spina bifida 38, mean 26.03, range 20.0-30.4. The 21.2 (sub-088) belongs to a
subject without an image, so it is not part of the 62.

Neurotypical subjects are about 2.9 weeks older on average and reach ages (up to 34.8) that no spina
bifida subject reaches (up to 30.4). A classifier could get a lot of its accuracy from age alone.

Reconstruction method by class (subjects in the archive):

| | rec-mial (RAS, sub-001..040) | rec-irtk (LAS, sub-041..080) |
|---|---|---|
| Neurotypical | 15 | 16 |
| Spina bifida | 25 | 6 |
| Other pathology | 0 | 18 |

So **reconstruction method is strongly associated with the label**: 25 of 31 spina bifida cases are
mial, against 15 of 31 neurotypical. Orientation, voxel size, dtype and intensity scale are all tied to
the method (section 2). Mean GA per class is similar in both methods (neurotypical 28.74 mial / 28.89
irtk; spina bifida 25.93 mial / 26.17 irtk), so method and age are separate effects.

SRR quality rating (mean, min-max): neurotypical 2.72 (1.67-3.0), spina bifida 1.92 (1.0-3.0), other
pathology 3.0 (all 3.0). Spina bifida reconstructions are rated clearly worse, which is visible in the
image and a further shortcut candidate.

Site / scanner: **not in any table**. The sidecar `sub-001_rec-mial_T2w.json` has `Manufacturer: GE`;
the other sidecars were not examined (open question, see section 8).

## 5. Segmentation labels

All 80 segmentations contain exactly the values 0-7 (no stray values), stored as float32. From
`dseg.tsv` (and the dataset README):

| Value | Name | Abbreviation |
|---|---|---|
| 0 | Background and non-brain | BG |
| 1 | Extra-axial CSF | CSF |
| 2 | Gray matter and developing cortical plate | GM |
| 3 | White matter and subplate | WM |
| 4 | Lateral ventricles | LV |
| 5 | Cerebellum | CBM |
| 6 | Thalamus and putamen (deep gray matter) | SGM |
| 7 | Brainstem | BS |

Preprocessing uses `segmentation > 0` as the brain mask. Label maps must only ever be resampled with
nearest neighbour (never linear); `resample(..., order=0)` is used for the mask.

## 6. Surgery status (pre / post)

There is no surgery column. The free-text column of `data/participants.tsv` carries it for a few spina
bifida subjects only:

| Free-text value | Subjects |
|---|---|
| `SB postop` | sub-075, sub-080 |
| `SB postop with heterotopia` | sub-064 |
| `SB postop with heterotopia (query vermis abnormality?)` | sub-077 |
| `SB preop` | sub-078 |
| `SB` (no statement) | sub-071 |
| empty | the other 25 spina bifida subjects in the archive |

So among the 31 spina bifida subjects: 4 post-operative, 1 pre-operative, 26 with no statement. Whether
an empty field means "not operated", "pre-operative" or "unknown" cannot be read from the file. The
`surgery_status` contract value for those 26 should be `unknown`; this needs confirmation from whoever
knows the cohort (the team lead). The remaining free-text values describe other pathologies
(ventriculomegaly, heterotopia, cysts, ...) or the test-data remark, and are not needed for the
two-class task.

## 7. Other material in the archive (not model inputs for now)

- `derivatives/biometry/biometry.tsv`: 70 subjects (sub-001..sub-080 subset), columns `LCC, HV, bBIP,
  sBIP, TCD, Pathology, Gestational age`. Manual biometry measurements (from the FeTA 2024 biometry task).
  Could serve as a sanity check of segmentation-derived volumes later. Not used now.
- `code/Processlabels.sh`, `code/feta00000_qc.sh`: the dataset authors' scripts.
- `documentation/FetalAnnotationGuidelines.pdf`: annotation rules for the segmentations.
- `CHANGES`: release history. 2.1 made all irtk images (041-080) 0.5 mm and removed erroneous label
  numbers; 2.4 is the current release.

## 8. Open questions

1. **Missing subjects.** sub-081..090 (3 neurotypical, 7 spina bifida) exist in `data/participants.tsv`
   but not in the archive. Is a second archive (FeTA release 1 test data) available? Without it the
   dataset is 31 + 31.
2. **38 vs 36 spina bifida** in the 90-row file versus the project PDF; 34 neurotypical agrees.
3. **GA of sub-006**: 24.9 (archive) or 26.9 (`data/participants.tsv`).
4. **Surgery status** of the 26 spina bifida subjects with an empty free-text field (section 6).
5. **Site**: no column anywhere. Is it deducible (only `Manufacturer: GE` was inspected in one sidecar)?
   Sidecar JSONs of all subjects could be read for manufacturer, field strength and resolution.
6. **Reconstruction method as confounder** (section 4): 25/31 spina bifida are mial, 16/31 neurotypical
   are irtk. Consider reporting results per method and an experiment that tests whether the model can
   separate mial from irtk.
7. **sub-011 oblique affine**: deoblique or accept (section 2).
8. **Target spacing and shape.** The provisional 1 mm / 128^3 keeps every brain whole (largest brain
   extent 120 mm along one axis). Finer spacing would not fit in 128 voxels for the largest subjects.
   Native spacing is 0.43-0.70 mm. To be confirmed by the team.
9. **itk scripts.** The user pasted two scripts (`morphologicalcontourinterpolation.py` and an axial
   variant) using `itk.MorphologicalContourInterpolator` on a label image, with no stated purpose. They
   are not in the repository and the `itk` dependency was not added. Possibly meant for interpolating
   label maps along a slice axis (the original FeTA segmentations were drawn per slice). To be clarified
   before any use; in any case a label map is never resampled linearly.
