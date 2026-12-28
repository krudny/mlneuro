# CLAUDE.md

Guidance for Claude Code when working in this repository. Keep this file lean: the detail lives in
the linked docs, so load them only when a task needs them.

## Project overview

University project (3 people): classify fetal brain T2w MRI from the **FeTA** dataset as
**neurotypical (0) vs spina bifida (1)** (~34 vs ~36 subjects), then explain the predictions
(3D Grad-CAM / attention) and check whether the model uses anatomy or confounders (gestational age,
site, reconstruction method, pre/post surgery). Results are exploratory, not clinical.

- Task text: `Projects2026.pdf`, Project 1. Part 1 (data, preprocessing, folds, dataset interface) is
  implemented and documented in `README.md`; findings about the real files and the decisions taken:
  `docs/data_notes.md`. Part 2 (baselines, evaluation) and Part 3 (explainability) are for teammates.
- Team split: A = data and preprocessing, B = baselines and evaluation, C = explainability.

## Commands

Prefix every Python command with `uv run`. A bare `python` or `pytest` picks the wrong interpreter.

```bash
uv sync                                   # .venv from uv.lock (Python 3.12, pinned in .python-version)
uv run pre-commit install                 # once per clone: the commit hooks and the pre-push pytest
uv run pytest                             # whole suite
uv run pytest -m "not slow and not real_data"        # what the pre-push hook runs
uv run pytest tests/data/test_splits.py::TestMakeFolds -v # one class
uv run pytest --cov                       # branch coverage of src/
uv run ruff check src tests
uv run ruff format src tests
uv run pyright                            # include: src, tests
uv run pre-commit run --all-files         # every hook, as on commit
uv run fmri all                           # the whole pipeline; one step: `uv run fmri --help` (README.md, "Running the pipeline")
```

`pre-commit` has `fail_fast: true`: the first failing hook stops the run. Adding a dependency:
`uv add <pkg>` (or `uv add --dev <pkg>`), commit `pyproject.toml` and `uv.lock` together.

## Data and privacy rules

- `data/` (raw archive, processed volumes, labels) and generated reports with MRI slices are
  **git-ignored. Nothing derived from the scans enters git**; the `no-patient-data` hook and
  `check-added-large-files` back this up, so never bypass them with `--no-verify`.
- Do not download datasets or call external services. The user places the archive in `data/raw/`.
  If something is missing, stop and report instead of inventing data.
- Never guess the dataset schema (column names, label codes, folder layout): read the real files and
  record what you found in `docs/data_notes.md`.
- Subject-level everything: one subject never appears in train and test. Segmentation maps are
  **not** a default model input (they encode the diagnosis); using them is a labelled experiment.
- Notebooks are committed without outputs (`nbstripout` hook).
- Paths come from `configs/default.yaml`, never hard-coded absolute paths. One global seed (42).

## Architecture

```
src/fetal_mri_spina_bifida_xai/
  config.py         load configs/default.yaml into a frozen dataclass
  cli.py            the `fmri` command: one subcommand per pipeline step (`python -m` works too)
  viz.py            slice montages and plots (shared with the explainability work)
  data/
    metadata.py     participants table, sidecars, overrides, closed value sets, surgery_status
    labels.py       labels table from the raw archive; read_labels, resolve_path
    preprocessing.py  pure array operations: reorient, crop, resample, normalise
    cache.py        cache paths, config fingerprint, preprocess_to_cache / preprocess_all
    splits.py       StratifiedGroupKFold by subject, fold validation, get_fold
    features.py     tissue volumes from the segmentation
    dataset.py      torch Dataset over labels.csv and the processed cache (needs the preprocessing settings)
    transforms.py   MONAI train / eval transform factories
    tables.py       require_columns
  evaluation/
    baselines.py    cv_auc: repeated-CV logistic baselines on the shared folds
notebooks/          exploration only, never the only home of logic
tests/              mirrors src/ (tests/data, tests/evaluation, test_cli.py, ...); see "Tests"
docs/               data notes
configs/ data/ reports/   inputs and generated output (data/ and reports/ are git-ignored)
```

Data contracts (`labels.csv`, `folds.csv`, `features.csv`, the `Dataset` item dict) are defined in
`README.md`, section "Data contracts"; teammates build on them, so change them only together.

## Code style

- Python 3.12 syntax: `X | None`, `StrEnum`, `Self`. Ruff, line length 100; rules `E W F I UP B SIM C4
  NPY D RUF` (Google docstrings). Per-file ignores in `pyproject.toml` each have a reason above them.
- Pyright (`standard`) over `src` and `tests`: type all new code, test helpers and fakes included.
  The gate is `uv run pyright`, not the IDE's inspections; do not add casts or `# type: ignore` to
  silence a warning that only the IDE shows because a library is untyped.
- **Docstrings: Google style on every module, class and public function**, with `Args:`, `Returns:`,
  `Raises:`. Ruff enforces it over `src`.
- Comments explain a decision the code cannot state (why this crop margin, why the mask is applied),
  not what the next line does.
- Use `numpy.random.default_rng(seed)` and `torch.Generator`; no legacy `np.random.seed`.
- Library code does not `print`; use `logging.getLogger(__name__)`. Scripts may print a final report.
- Errors: raise a specific exception with a clear message; do not catch broad `Exception`.
- Keep it small: no frameworks beyond `pyproject.toml`, no abstraction before a second user exists.

## Tests

Layout mirrors `src/`: `tests/test_<module>.py`, with a `tests/__init__.py` so that
`from .conftest import ...` works. **No test touches real patient data or the network.**

- **Classes group the tests of one unit**: `class TestMakeFolds`, `class TestNormalise`. Inside a class,
  sections are banners `# ------------------ topic ----------------`. Test names read as sentences:
  `test_a_subject_with_two_volumes_stays_in_one_fold`.
- **Helpers, fakes, factories and fixtures live in the `conftest.py` of the narrowest package that
  uses them**, even while one module is the only user; a `test_*.py` holds only tests and the constants
  nobody else needs. Search `tests/` before writing a helper. A `conftest.py` starts with its imports
  (no module docstring), groups its contents under the same banners, and keeps constants above the
  first banner with a comment saying what each value stands for. A `test_*.py` keeps a one-line module
  docstring saying what it covers. Fixtures of one package never share a name.
- **Synthetic volumes, not toy numbers**: a fixture builds a tiny NIfTI (`nibabel`) with a known
  affine, voxel size, orientation and a labelled blob, so a test can state its expectation by
  hand ("a 2 mm voxel resampled to 1 mm doubles each side"). Realistic metadata: FeTA-style ids,
  gestational ages of 21-35 weeks, the real label values of the segmentation, both classes and a
  surgery status. Toy values are for the case where being tiny or malformed is the point, and the
  test says so in a comment.
- **No mocks, spies or `monkeypatch.setattr` of this project's own code.** Pass collaborators in
  (paths, a `DataFrame`, a `Generator`, a transform) and write a small fake when needed.
  `monkeypatch.setenv`, `caplog`, `tmp_path` and patching a boundary the project does not own are fine.
- **Files go to `tmp_path`**, paths are injected; never read or write `data/` from a test. A test that
  needs the real archive carries `@pytest.mark.real_data` and skips when `data/raw` is missing.
- **Determinism is tested, not hoped for**: the same seed gives the same folds, the same augmentation
  with a fixed `Generator` gives the same tensor. Randomness is injected (`rng`, `seed`), never global.
- **Test behaviour through the public API only.** A private branch that cannot be reached that way is
  dead code: report it instead of testing around the API.
- **A test has no logic of its own**: no `if`, no loop that chooses what to assert. Cases that differ
  only in their inputs are one `pytest.mark.parametrize` with an `id=` per case.
- **Assertions are exact.** Compare the whole value (`==` on a list, dict, tuple, set, a DataFrame via
  `pandas.testing.assert_frame_equal`) rather than a piece of it; `len(x) == n` only when the count
  is the behaviour. Errors are checked by type **and** message:
  `pytest.raises(ValueError, match=re.escape("..."))`. Floats and arrays use `pytest.approx` or
  `numpy.testing.assert_allclose` with a tolerance that fits the arithmetic; shapes and dtypes are
  asserted explicitly (`image.shape == (1, 32, 32, 32)`, `image.dtype == torch.float32`).
- **Expected values do not come from the code under test.** Work a volume, a ratio or a fold size out
  by hand and say where it comes from when that is not obvious. A number copied from the program's
  output is not an expectation.
- **Data-pipeline invariants get their own tests**: no subject in two folds, class ratio per fold within
  one subject, normalisation inside the mask gives mean 0 and std 1, background stays 0, the output
  shape is the configured one, preprocessing twice is a no-op (idempotent), a missing image file is
  reported by name.
- **Models** (later parts): a smoke test pushes one batch through and checks output shape; an
  "overfit eight samples" test checks that the loss drops. Both are `@pytest.mark.slow` when they
  take more than a couple of seconds, and run on CPU.
- Markers are registered in `pyproject.toml` (`slow`, `real_data`); `--strict-markers` is on. Every
  unmarked test passes with no data, no GPU and no network.
- Branch coverage of the pipeline modules (`labels`, `preprocessing`, `splits`, `features`,
  `dataset`) is the aim; there is no global threshold, but an uncovered branch is named in the report.
- Before committing tests, read them once as a reviewer: the same logic twice, a helper that already
  exists, a comment that restates the code, an assertion that would pass if the behaviour were
  broken. Then run `uv run pre-commit run --all-files` and `uv run pytest --cov`.

## Git and workflow

- Work on a `feat/<area>` branch; the pre-commit hook `no-commit-to-branch` refuses commits to
  `main`/`master`. Never push to `main`, merge, tag or open pull requests unless asked.
- Commit messages: `type(scope): summary`, lowercase English, imperative. Types: `feat`, `fix`, `test`,
  `docs`, `build`, `chore`. Scopes: `data`, `preprocessing`, `splits`, `features`, `dataset`, `cli`,
  `evaluation`, `models`, `xai`, `docs`, `build`. Example: `feat(splits): grouped stratified folds by subject`.
- One commit per concern, with the code and its tests together.
- Commit messages and pull request descriptions carry **no** `Co-Authored-By` trailer and no "Generated with" line; the author is the user alone.
- Before a change counts as done: `uv run pre-commit run --all-files` and
  `uv run pytest --cov` pass, or the failures are named in the report.
- Do not bypass hooks (`--no-verify`) and do not loosen a rule or an assertion to get green; fix the cause.

## Language

Code, comments, docstrings, test names, commit messages, `README.md` and `docs/` are English. The
author writes in Polish: reply in the language they use.
