"""Write data/features.csv (tissue volumes from the segmentations) and two sanity plots."""

import argparse
import logging
from pathlib import Path

from fetal_mri_spina_bifida_xai.config import DEFAULT_CONFIG_PATH, load_config
from fetal_mri_spina_bifida_xai.data.features import compute_features
from fetal_mri_spina_bifida_xai.data.labels import read_labels
from fetal_mri_spina_bifida_xai.viz import save_boxplots_by_class


def main() -> None:
    """Compute the features for every subject of labels.csv and save the plots to reports/."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = load_config(args.config)
    labels = read_labels(config.paths.labels_csv)
    features = compute_features(labels, config.paths.raw_dir)
    features.to_csv(config.paths.features_csv, index=False)

    merged = features.merge(labels, on="subject_id")
    save_boxplots_by_class(
        merged,
        ["vol_mm3_lv", "vol_mm3_cbm", "ratio_lv_cbm", "frac_lv", "gestational_age_weeks"],
        "label_name",
        config.paths.reports_dir / "seg_features_by_class.png",
    )
    print(f"wrote {len(features)} rows to {config.paths.features_csv}")
    summary = merged.groupby("label_name")[
        ["vol_mm3_lv", "vol_mm3_cbm", "ratio_lv_cbm", "gestational_age_weeks"]
    ].agg(["mean", "std"])
    print(summary.round(2).to_string())


if __name__ == "__main__":
    main()
