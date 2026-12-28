"""Preprocess every volume listed in labels.csv into the cache under data/processed."""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from fetal_mri_spina_bifida_xai.config import DEFAULT_CONFIG_PATH, load_config
from fetal_mri_spina_bifida_xai.preprocessing import Record, cache_key, preprocess_all


def main() -> int:
    """Run the preprocessing and print a short report.

    Returns:
        0 if every volume is in the cache, 1 if at least one failed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = load_config(args.config)
    labels = pd.read_csv(config.paths.labels_csv)
    records = [
        Record(key=cache_key(Path(image)), image_path=Path(image), seg_path=Path(seg))
        for image, seg in zip(labels["image_path"], labels["seg_path"], strict=True)
    ]
    report = preprocess_all(records, config.paths.processed_dir, config.preprocessing)

    print(
        f"processed {len(report.processed)}, skipped {len(report.skipped)}, "
        f"failed {len(report.failed)}"
    )
    for key, message in report.failed.items():
        print(f"  FAILED {key}: {message}")
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
