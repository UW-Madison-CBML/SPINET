import os
import re

import pandas as pd

DATASETS = ("atlas", "mdcath")

DEFAULT_VAL_FOLD = 0

DEFAULT_TEST_FOLD = 4

MAX_LENGTH = 3000

SEED = 42

DEFAULT_INDEX_CSV = {
    "atlas": "atlas_cross_val_index.csv",
    "mdcath": "mdcath_320_0_topology_split.csv",
}
DEFAULT_H5 = {
    "atlas": "atlas_data.h5",
    "mdcath": "mdcath_spinet_320_0.h5",
}

WINDOW_LEN = 128
WINDOW_STEP = 32
TRAJ_LEN = {"atlas": 1000, "mdcath": None}
SHEAF_REQUIRED_DATASETS = ("coordinates", "dihedrals", "spinet_features", "frame_maps", "residues")

ID_COLUMN = {"atlas": "pdb", "mdcath": "domain"}


def default_index_csv(ds_name):
    return os.environ.get("DS_CSV_FILE") or DEFAULT_INDEX_CSV[_check(ds_name)]


def default_h5(ds_name):
    return os.environ.get("DS_H5_FILE") or DEFAULT_H5[_check(ds_name)]


def dataset_tag(ds_name, h5=None):
    """
    Short label naming the dataset *build*, e.g. ``atlas``, ``mdcath320``, ``mdcath450``.
    """
    ds_name = _check(ds_name)
    name = os.path.basename(str(h5 or default_h5(ds_name)))
    match = re.fullmatch(r"mdcath_spinet_(\d+)_(\d+)(?:_[A-Za-z0-9]+)*\.h5", name)
    if ds_name != "mdcath" or match is None:
        return ds_name
    temperature, replica = match.groups()
    return "mdcath{}".format(temperature) + ("" if replica == "0" else "_r{}".format(replica))


def id_column(ds_name):
    return ID_COLUMN[_check(ds_name)]


def _check(ds_name):
    ds_name = ds_name.lower()
    if ds_name not in DATASETS:
        raise ValueError("unknown dataset {!r}, expected one of {}".format(ds_name, DATASETS))
    return ds_name


def get_splits(ds_name, index_csv=None, val_fold=DEFAULT_VAL_FOLD, test_fold=DEFAULT_TEST_FOLD):
    ds_name = _check(ds_name)
    index_df = pd.read_csv(index_csv or default_index_csv(ds_name))

    if ds_name == "atlas":
        if val_fold == test_fold:
            raise ValueError(
                "val_fold and test_fold are both {} -- the validation and test splits would be "
                "the same proteins".format(val_fold)
            )
        val_mask = index_df["cross_val"] == val_fold
        test_mask = index_df["cross_val"] == test_fold
        return (index_df.loc[~(val_mask | test_mask), "pdb"].tolist(),
                index_df.loc[val_mask, "pdb"].tolist(),
                index_df.loc[test_mask, "pdb"].tolist())

    train_ids = index_df.loc[index_df["split"] == "train", "domain"].tolist()
    val_ids = index_df.loc[index_df["split"] == "validation", "domain"].tolist()
    test_ids = index_df.loc[index_df["split"] == "test", "domain"].tolist()
    return train_ids, val_ids, test_ids


def all_ids(ds_name, index_csv=None):
    """Every protein id in the dataset's index in file order."""
    ds_name = _check(ds_name)
    index_df = pd.read_csv(index_csv or default_index_csv(ds_name))
    return index_df[id_column(ds_name)].tolist()
