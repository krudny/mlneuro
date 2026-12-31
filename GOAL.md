# Goal: Complete Project 1 (Part 2 + Part 3)

Read `CLAUDE.md`, `README.md`, `docs/STATUS.md`, and `docs/data_notes.md` before writing any code.
Follow every rule in `CLAUDE.md` strictly:
- Create and switch to branch `feat/models-and-xai` from the current branch.
- **Do NOT run `git commit` or `git push`.** Leave all changes in the working tree for me to review and commit myself.
- Use `uv run` for every Python command.
- Keep the code **as simple as possible**: minimal functions/classes, no over-engineering, no extra dependencies beyond `pyproject.toml`.
- Never commit or stage `data/` or `reports/`.
- Before finishing, `uv run pre-commit run --all-files` and `uv run pytest --cov` MUST pass.

---

## Part 2: Models, Training & Evaluation

### 1. Models (`src/fetal_mri_spina_bifida_xai/models/nets.py`)
- `make_resnet18_backbone(pretrained: bool = True)`: MONAI `resnet18(pretrained=pretrained, spatial_dims=3, n_input_channels=1, feed_forward=False, shortcut_type="A", bias_downsample=True)`.
- `ResNetClassifier(backbone)`: keeps `conv1, bn1, act, maxpool, layer1..layer4`, `AdaptiveAvgPool3d(1)`, `Linear(512, 1)`.
- `SpatialAttention3D(channels=512)`: `Conv3d(channels, 1, kernel_size=1)` + `Sigmoid()`, returns `(x * attn, attn)`.
- `AttentionResNet(backbone)`: `ResNetClassifier` with `SpatialAttention3D` after `layer4` and `forward_with_attention(x) -> tuple[Tensor, Tensor]`.
- `FineTunedResNet(backbone)`: freezes backbone except `layer4` and `fc`; keeps frozen BatchNorm layers in `eval()` during `train()`.
- `Small3DCNN()`: minimal 3-block 3D CNN from scratch (`Conv3d + BatchNorm3d + ReLU + MaxPool3d` x3 -> `AdaptiveAvgPool3d(1)` -> `Linear`).

### 2. Metrics & Training (`evaluation/metrics.py`, `models/trainer.py`)
- `evaluation/metrics.py`:
  - `classification_metrics(y_true, y_prob, threshold=0.5)`: returns `sensitivity`, `specificity`, `balanced_accuracy`, `f1`, `roc_auc`, and `tn, fp, fn, tp`.
  - `summarize_fold_metrics(predictions_df)`: mean and std over folds + pooled out-of-fold metrics.
  - `feature_baseline_predictions(labels_df, features_df, folds_df)`: standardised `LogisticRegression` on tissue volumes/fractions from `features.csv` evaluated on the shared folds (`get_fold`).
- `models/trainer.py`:
  - Simple `train_fold` loop using `FetalMRIDataset`, `train_transforms`, `eval_transforms`, `BCEWithLogitsLoss`, `AdamW`, and early stopping on a 20% stratified validation split carved from the training fold.
  - `run_cv_training(...)`: runs selected model(s) over `folds.csv` (default `--repeat 0` for fast runs, optional all repeats), saves best fold weights and out-of-fold predictions CSV under `reports/models/` (git-ignored).
- Add CLI subcommands in `cli.py`: `fmri train` and `fmri evaluate`.

---

## Part 3: Explainability, Confounders & Report

### 3. Explainability (`src/fetal_mri_spina_bifida_xai/xai/`)
- `xai/gradcam.py`:
  - `grad_cam(model, images, layer)`: 3D Grad-CAM of the predicted class (positive logit = spina bifida, negated logit for neurotypical), per-sample min-max normalized to `[0, 1]`.
  - `attention_map(model, images)`: extracts and normalizes `AttentionResNet` spatial attention to `[0, 1]`.
  - `upsample_heatmap(heatmap, size)`: trilinear interpolation to volume shape.
- `xai/attribution.py`:
  - `tissue_shares(heatmap, segmentation, tissue_names)`: share of heatmap mass on each tissue label (`BG, CSF, GM, WM, LV, CBM, SGM, BS`), used strictly for post-hoc evaluation on held-out folds.
  - `boundary_share(heatmap, brain_mask, width_voxels=2)`: share of heatmap mass on the brain-mask edge vs interior.
  - `summarize_attributions(shares_df)`: mean tissue/boundary shares grouped by outcome (`TP, TN, FP, FN`) and `correct` vs `incorrect`.

### 4. Confounder Checks & Mask Ablation (`evaluation/confounders.py`)
- `stratified_auc(predictions_df, column)`: ROC-AUC inside subgroups (`recon_method`: `mial` vs `irtk`, gestational age median split: young vs old, `surgery_status`).
- `sensitivity_checks(predictions_df)`: metrics with `qc_flag == "oblique_affine"` excluded and with `ga_conflict == True` (`sub-006`) excluded.
- `dilate_or_bbox_mask(mask, mode)`: simple helper (`"dilated"` or `"bbox"`) for the mask ablation recommended in `README.md`.

### 5. Visualization, CLI & Final Notebook
- Extend `viz.py` with `save_heatmap_overlays(cases, path, title)` (3 orthogonal slices through the heatmap peak) and `save_tissue_share_barplot(shares_df, path)`.
- Add CLI subcommand `fmri explain` that computes held-out Grad-CAM/attention maps and saves `reports/xai/tissue_shares.csv` and overlay PNGs (top confident correct and incorrect cases) under `reports/xai/`.
- Create `notebooks/02_results_and_discussion.ipynb` (without outputs) loading `reports/` CSVs and showing:
  - Unified benchmark table (confounder baselines, tissue-volume baseline, 3D CNNs), ROC curves, confusion matrices.
  - XAI tissue attribution summary (LV, CBM, BS vs BG and boundary) + correct vs incorrect comparison.
  - Concise discussion covering the 62-subject exploratory cohort, GA/SRR/recon_method confounders, unknown surgery status (26/31 SB), missing site info, and masked-cache limitation.

---

## Tests & Verification
- Add unit tests in `tests/models/`, `tests/evaluation/`, and `tests/xai/` using synthetic 3D data only:
  - Smoke test pushing `(2, 1, 32, 32, 32)` through every model (`pretrained=False`).
  - `@pytest.mark.slow` "overfit eight samples" test on CPU verifying loss drops.
  - Hand-calculated tests for `classification_metrics`, `summarize_fold_metrics`, `feature_baseline_predictions`, `grad_cam`, `attention_map`, `upsample_heatmap`, `tissue_shares`, `boundary_share`, `stratified_auc`, `sensitivity_checks`, and `dilate_or_bbox_mask`.
- Run `uv run pre-commit run --all-files` and `uv run pytest --cov` and fix everything until green.
- Finish with a short summary of created/modified files, test results, and the exact CLI commands to run the full pipeline on the real FeTA dataset.

### RULES

Code as simple, as straighforward as possible. Everywhere types returned, params. If not neccesary, do not comment code, should be self explanatory. 

Na koniec pracy po polsku w roocie projektu napiszesz summary.md z tym co zostało wykonane, jak to działa, dlaczego to działa, po kolei które skrypty i jak są uruchamiane, jeżeli ważne to czas uruchomienia. 

Potem ja z tego brancha bede robił dwa osobne branche models i xai. Masz napisać jakie zmiany i gdzie mają pójść. Zawsze humanizuj tekst. W przypadku problemów, zaraportuj. 

During development run only the new tests (uv run pytest tests/models/ tests/xai/); run full pre-commit and pytest --cov only once at the end. Be mindful about tokens used. 

---

## Ustalenia (2026-12-31)

Jeśli coś tu jest sprzeczne z tekstem wyżej, obowiązują ustalenia.

### Dane i uruchamianie
- W repo jest na razie tylko surowe archiwum `data/raw/feta_2.4/`. Rozszerzonego `data/participants.tsv` jeszcze nie ma.
- Cały kod i testy powstają na danych syntetycznych. Na teraz trzeba przygotować komendy i zweryfikować wszystko testami.
- Gdy pojawi się `data/participants.tsv`, puszczamy pełny pipeline dla `--repeat 0`: `fmri all`, `train`, `evaluate`, `explain`.
- W `data/raw/feta_2.4/` niczego nie wolno modyfikować. Własne podkatalogi i cache mogą powstawać w `data/processed/`, a wyniki w `reports/`.

### Modele
- Używamy wag pretrained. Wyjątek od zasady "no extra dependencies": `huggingface_hub`, dodany przez `uv add`.
- `fmri train` domyślnie trenuje wszystkie cztery modele, opcja `--model` wybiera jeden.
- `AttentionResNet` mrozi backbone tak samo jak `FineTunedResNet`: trenują się `layer4`, attention i `fc`.

### Ablacja maski
- Pełna ablacja dla `FineTunedResNet` w wariancie `bbox`: osobny cache w `data/processed/`, liczony z surowych obrazów, osobny trening i porównanie z wynikiem na dokładnej masce.
- Sam obecny cache nie wystarczy, bo tło jest w nim już wyzerowane.

### Gałęzie i git
- `feat/models-and-xai` wychodzi z `main`.
- Przy późniejszym podziale `xai` wychodzi z `models`. `confounders.py` i ablacja trafiają do Part 3 (`xai`).
- Bez `git commit` i `git push`: zmiany zostają w working tree do przeglądu.
- `GOAL.md` zostaje nieśledzony.

### Dokumentacja
- Docstringi są krótkie (wymaga ich ruff), zwykłych komentarzy prawie nie ma.
- `summary.md` po polsku, `README.md` aktualizowany po angielsku.

### Znany problem
- `uv run` nie pobiera pakietów z PyPI przez błąd certyfikatu TLS (`UnknownIssuer`). Do sprawdzenia `--system-certs`. W repo został niedokończony `.venv`.
