"""Write data/folds.csv: repeated, grouped, stratified cross-validation folds."""

import argparse
import logging
from pathlib import Path

from fetal_mri_spina_bifida_xai.config import DEFAULT_CONFIG_PATH, load_config
from fetal_mri_spina_bifida_xai.data.labels import read_labels
from fetal_mri_spina_bifida_xai.data.splits import fold_summary, make_folds


def main() -> None:
    """Make the folds from labels.csv and print the per-fold table of repetition 0."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = load_config(args.config)
    labels = read_labels(config.paths.labels_csv)
    folds = make_folds(labels, config.cv.n_folds, config.cv.n_repeats, config.seed)
    folds.to_csv(config.paths.folds_csv, index=False)

    summary = fold_summary(labels, folds, repeat=0)
    print(f"wrote {len(folds)} rows ({config.cv.n_repeats} repeats) to {config.paths.folds_csv}")
    print(summary.round(2).to_string(index=False))
    if bool(summary["ga_flag"].any()):
        flagged = sorted(int(f) for f in summary.loc[summary["ga_flag"], "fold"].unique())
        print(f"WARNING: mean gestational age of folds {flagged} is far from the overall mean")


if __name__ == "__main__":
    main()
