"""Write one QC montage per class from the preprocessed cache to reports/qc/."""

import argparse
import logging
from pathlib import Path

import numpy as np

from fetal_mri_spina_bifida_xai.config import DEFAULT_CONFIG_PATH, load_config
from fetal_mri_spina_bifida_xai.data.labels import read_labels
from fetal_mri_spina_bifida_xai.data.preprocessing import cache_key
from fetal_mri_spina_bifida_xai.viz import save_qc_montage


def main() -> None:
    """Draw a seeded sample of subjects per class: three central views, brain mask outlined."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--per-class", type=int, default=8)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = load_config(args.config)
    labels = read_labels(config.paths.labels_csv)
    rng = np.random.default_rng(config.seed)
    for name, group in labels.groupby("label_name"):
        chosen = group.iloc[np.sort(rng.choice(len(group), min(args.per_class, len(group)), False))]
        items = []
        for row in chosen.itertuples():
            key = cache_key(Path(str(row.image_path)))
            image = np.load(config.paths.processed_dir / f"{key}_image.npy").astype(np.float32)
            mask = np.load(config.paths.processed_dir / f"{key}_mask.npy")
            title = f"{row.subject_id} {row.recon_method} GA {row.gestational_age_weeks}"
            items.append((title, image, mask))
        save_qc_montage(items, config.paths.reports_dir / "qc" / f"{name}.png")


if __name__ == "__main__":
    main()
