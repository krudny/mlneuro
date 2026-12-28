"""Build data/labels.csv from the FeTA archive and the extended participants table."""

import argparse
import logging
import sys
from pathlib import Path

from fetal_mri_spina_bifida_xai.config import DEFAULT_CONFIG_PATH, load_config
from fetal_mri_spina_bifida_xai.data.labels import build_labels, find_dataset_dir
from fetal_mri_spina_bifida_xai.data.metadata import read_overrides, read_participants


def main() -> int:
    """Write labels.csv and print what was included and excluded.

    Returns:
        0 on success.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = load_config(args.config)
    dataset_dir = find_dataset_dir(config.paths.raw_dir)
    result = build_labels(
        read_participants(config.paths.participants_tsv),
        dataset_dir,
        config.paths.raw_dir,
        read_participants(dataset_dir / "participants.tsv"),
        read_overrides(config.paths.metadata_overrides),
    )
    result.table.to_csv(config.paths.labels_csv, index=False)

    table = result.table
    print(f"wrote {len(table)} subjects to {config.paths.labels_csv}")
    print(table["label_name"].value_counts().to_string())
    print(
        f"excluded, other pathology ({len(result.excluded_other_pathology)}): "
        f"{result.excluded_other_pathology}"
    )
    print(
        f"excluded, no images in the archive ({len(result.excluded_not_in_archive)}): "
        f"{result.excluded_not_in_archive}"
    )
    print(f"sidecars repaired (trailing commas): {len(result.repaired_sidecars)}")
    print(f"gestational age conflicts: {table.loc[table['ga_conflict'], 'subject_id'].tolist()}")
    print(
        f"qc flags: {table.loc[table['qc_flag'] != '', ['subject_id', 'qc_flag']].values.tolist()}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
