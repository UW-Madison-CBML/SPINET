"""Train DynamicMPNN on MD conformer pools built from an hdf5 trajectory store.
Logs train loss, recovery, perplexity and per-residue metrics to Weights & Biases.
"""

import argparse
import os
import random
import sys
import time
import zlib
from pathlib import Path

import h5py
import hydra
import numpy as np
import torch
import wandb
from loguru import logger
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torch_geometric.data import Data
from tqdm import tqdm

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]

for extra_path in (REPO_ROOT / "lib", REPO_ROOT / "scripts"):
    if str(extra_path) not in sys.path:
        sys.path.insert(0, str(extra_path))

DYNAMICMPNN_SRC = THIS_DIR / "DynamicMPNN" / "src"
if str(DYNAMICMPNN_SRC) not in sys.path:
    sys.path.insert(0, str(DYNAMICMPNN_SRC))

import dataset_splits  # noqa: E402
from load_dynamics import BACKBONE_ATOMS
from residue_classifier_dataset import ResidueClassifierDataset
from stats_utils import ResidueMetrics, three_letter_codes

from dynamicmpnn import constants
from dynamicmpnn.eval.scoring import compute_tm_score
from dynamicmpnn.datamodules.sampler import safe_collate
from dynamicmpnn.types import (
    BASE_AMINO_ACIDS,
    DISTANCE_EPS,
    STANDARD_AMINO_ACID_MAPPING_3_TO_1,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# DynamicMPNN's "ca_bb" representation expects the first 3 atom channels to be N, CA, C.
NCA_C_ATOM_IDX = [BACKBONE_ATOMS.index(atom) for atom in ("N", "CA", "C")]
CA_ATOM_IDX = BACKBONE_ATOMS.index("CA")

NM_TO_ANGSTROM = 10.0

# Keep the coarse grain for the sweep, but not for real training.
DEFAULT_COARSE_GRAIN = {"atlas": 25, "mdcath": 1}

CA_CA_ANGSTROM = 3.80
CA_CA_TOLERANCE = 0.30  # observed spread over 60 trajectories per store is < 0.03 A


# ATLAS stores coordinates in nanometres and mdCATH in Angstroms
def detect_coord_scale(coords_ds) -> float:
    """Return the factor that converts this store's coordinates to Angstroms.
    Returns 1.0 for an Angstrom store and NM_TO_ANGSTROM for a nanometre store.
    """
    ca = np.asarray(coords_ds[:, 0, CA_ATOM_IDX, :], dtype=np.float64)  # num_res, 3 @ frame 0
    if ca.shape[0] < 2:
        raise ValueError("cannot detect coordinate units from a single-residue chain")
    spacing = float(np.median(np.linalg.norm(np.diff(ca, axis=0), axis=1)))

    for scale in (1.0, NM_TO_ANGSTROM):
        if abs(spacing * scale - CA_CA_ANGSTROM) <= CA_CA_TOLERANCE:
            return scale
    raise ValueError(
        f"median consecutive CA-CA distance is {spacing:.4f}, which is neither "
        f"{CA_CA_ANGSTROM} A (Angstrom store) nor {CA_CA_ANGSTROM / NM_TO_ANGSTROM} "
        f"(nanometre store) within {CA_CA_TOLERANCE}. Cannot guess. "
    )
GAP_TOKEN = len(BASE_AMINO_ACIDS)      # 20
UNKNOWN_TOKEN = len(BASE_AMINO_ACIDS) + 1  # 21


def index_h5_groups(h5_file: h5py.File) -> dict:
    """Map pdb_code to its hdf5 trajectory group paths in store order."""
    required = ResidueClassifierDataset.REQUIRED_DATASETS
    lookup = {}

    def visit(name, obj):
        if isinstance(obj, h5py.Group) and all(ds in obj for ds in required):
            lookup.setdefault(name.split("/")[0], []).append(name)

    h5_file.visititems(visit)
    return lookup


def resolve_group(pdb_id: str, group_lookup: dict):
    for candidate in (pdb_id, pdb_id.upper(), pdb_id.lower()):
        if candidate in group_lookup:
            return group_lookup[candidate]
    return None

def window_id(pdb_id, window_key):
    return f"{pdb_id}__{traj_frames.frame_key_filename(pdb_id, window_key, suffix='')}"



def _batched_tm(reference: np.ndarray, mobiles: np.ndarray) -> np.ndarray:
    """Batched `compute_tm_score(reference, mobile)` over every mobile in ``mobiles`` (M, R, 3).
    Uses the same Kabsch superposition, the same reflection correction and the same d0.
    """
    ref_c = reference - reference.mean(axis=0)
    mob_c = mobiles - mobiles.mean(axis=1, keepdims=True)
    covariance = np.einsum("mra,rb->mab", mob_c, ref_c)
    v_matrix, _, w_transpose = np.linalg.svd(covariance)
    correction = np.broadcast_to(np.eye(3), covariance.shape).copy()
    correction[np.linalg.det(v_matrix @ w_transpose) < 0, -1, -1] = -1.0
    rotation = v_matrix @ correction @ w_transpose
    aligned = mob_c @ rotation
    distances = np.linalg.norm(ref_c[None] - aligned, axis=-1)  # M, R
    length = reference.shape[0]
    d0 = max(1.24 * max(length - 15, 1) ** (1.0 / 3.0) - 1.8, 0.5)
    return np.mean(1.0 / (1.0 + np.square(distances / d0)), axis=1)


def compute_pairwise_tm(coords: torch.Tensor) -> torch.Tensor:
    """T x T TM-similarity matrix over one frame window, 1.0 on the diagonal.
    coords: T, num_res, num_atoms, 3 in BACKBONE_ATOMS order and Angstroms.
    """
    torch.set_num_threads(1)  # one thread per worker, so workers do not fight for cores
    ca = coords[:, :, CA_ATOM_IDX, :].double().numpy()  # T, num_res, 3

    T = ca.shape[0]
    # One row at a time, vectorised over the partner frames.
    tm_matrix = np.eye(T, dtype=np.float32)
    for i in range(T - 1):
        row = _batched_tm(ca[i], ca[i + 1:]).astype(np.float32)
        tm_matrix[i, i + 1:] = row
        tm_matrix[i + 1:, i] = row
    if T > 1:  # the batched path must match DynamicMPNN's own scorer exactly
        reference = compute_tm_score(ca[0], ca[T - 1])
        if abs(reference - float(tm_matrix[0, T - 1])) > 1e-4:
            raise RuntimeError(f"batched TM {tm_matrix[0, T - 1]:.6f} != compute_tm_score {reference:.6f}")
    return torch.from_numpy(tm_matrix)


def farthest_point_sample(dissimilarity: torch.Tensor, pool_size: int) -> list:
    """Greedy max-min selection over a frame-to-frame dissimilarity matrix (1 - TM)."""
    T = dissimilarity.shape[0]
    pool_size = min(pool_size, T)

    flat_idx = torch.argmax(dissimilarity).item()
    i0, j0 = divmod(flat_idx, T)
    selected = [i0, j0] if i0 != j0 else [i0]

    while len(selected) < pool_size:
        min_dist_to_selected = dissimilarity[selected].min(dim=0).values
        min_dist_to_selected[selected] = -1.0  # never re-pick an already-selected frame
        selected.append(int(torch.argmax(min_dist_to_selected).item()))

    return selected[:pool_size]


def residues_to_type_ids(raw_residues: np.ndarray) -> torch.Tensor:
    """Map 3-letter residue codes to DynamicMPNN's BASE_AMINO_ACIDS ids (20 gap, 21 unknown).
    The featuriser deletes every position typed 20 or 21, so force-field names are aliased first.
    """
    aliases = ResidueClassifierDataset.RESIDUE_ALIASES
    ids = []
    for raw in raw_residues:
        code3 = raw.decode().strip()[:3].upper()
        code3 = aliases.get(code3, code3)
        one_letter = STANDARD_AMINO_ACID_MAPPING_3_TO_1.get(code3)
        if one_letter is not None and one_letter in BASE_AMINO_ACIDS:
            ids.append(BASE_AMINO_ACIDS.index(one_letter))
        else:
            ids.append(UNKNOWN_TOKEN)
    return torch.tensor(ids, dtype=torch.long)


def frame_to_pyg_data(frame_coords: np.ndarray, residue_type: torch.Tensor) -> Data:
    """Pack one conformer into the fields the featuriser reads.
    frame_coords: num_res, num_atoms in BACKBONE_ATOMS order, 3.
    """
    coords = torch.from_numpy(frame_coords[:, NCA_C_ATOM_IDX, :]).float()  # num_res, 3 (N,CA,C), 3
    residue_index = torch.arange(coords.shape[0], dtype=torch.long)
    return Data(coords=coords, residue_type=residue_type, residue_index=residue_index)


FRAME_SELECTIONS = ("fps", "uniform")


def _read_replicas(h5_file, group_names, pdb_id):
    """Return ``(residues, [(group name, coords dataset, unit scale)])``.
    Replicas that disagree with the first one on the residue sequence are left out.
    """
    residues = h5_file[group_names[0] + "/residues"][:]
    replicas = []
    for group_name in group_names:
        group_residues = h5_file[group_name + "/residues"][:]
        if len(group_residues) != len(residues) or not np.array_equal(group_residues, residues):
            logger.warning(f"{pdb_id}: {group_name} disagrees with {group_names[0]} on the residue "
                           f"sequence -- left out of the conformer pool.")
            continue
        coords_ds = h5_file[group_name + "/coordinates"]  # num_res, T, num_atoms, 3
        replicas.append((group_name, coords_ds, detect_coord_scale(coords_ds)))
    return residues, replicas


def build_ensemble(
    h5_file: h5py.File,
    group_names: list,
    pdb_id: str,
    pool_size: int,
    coarse_grain: int,
    selection: str = "fps",
    seed: int = dataset_splits.SEED,
) -> tuple:
    """Build one pdb's `.pt` contents: `pool_size` conformers drawn from all of its replicas.
    ``selection`` is "fps" (farthest-point sampling on 1 - TM) or "uniform" (random frames).
    """
    if selection not in FRAME_SELECTIONS:
        raise ValueError(f"selection must be one of {FRAME_SELECTIONS}, got {selection!r}")
    residues, replicas = _read_replicas(h5_file, group_names, pdb_id)
    used_groups = [g for g, _, _ in replicas]

    if selection == "fps":
        candidates, coarse_blocks = [], []
        for g, (_, coords_ds, to_angstrom) in enumerate(replicas):
            candidates.extend((g, f) for f in range(0, coords_ds.shape[1], coarse_grain))
            coarse_blocks.append(torch.from_numpy(coords_ds[:, ::coarse_grain]).permute(1, 0, 2, 3).float()
                                 * to_angstrom)
        coarse_coords = torch.cat(coarse_blocks)  # candidates, num_res, num_atoms, 3

        tm_matrix = compute_pairwise_tm(coarse_coords)
        off_diagonal = ~torch.eye(tm_matrix.shape[0], dtype=torch.bool)
        # TM >= 0.9 for every pair of frames means the trajectory never left its starting fold.
        is_flat = bool(off_diagonal.any() and tm_matrix[off_diagonal].min().item() >= 0.9)

        coarse_states = farthest_point_sample(1.0 - tm_matrix, pool_size)
        # Sort into (replica, time) order and permute the TM sub-matrix the same way, so
        # `tm_scores[i, j]` still refers to `cluster_members[i]` and `cluster_members[j]`.
        pool_order = sorted(int(c) for c in coarse_states)
        pool_tm = tm_matrix[torch.tensor(pool_order)][:, torch.tensor(pool_order)]
        # Candidate c is row c of coarse_coords, already read and scaled for the TM pass.
        pool = [(candidates[c], coarse_coords[c].numpy()) for c in pool_order]
    else:
        candidates = [(g, f) for g, (_, coords_ds, _) in enumerate(replicas) for f in range(coords_ds.shape[1])]
        rng = np.random.default_rng([seed, zlib.crc32(pdb_id.encode())])
        picks = sorted(rng.choice(len(candidates), size=min(pool_size, len(candidates)), replace=False).tolist())
        chosen = [candidates[c] for c in picks]  # (replica, time) order
        pool = []
        for g, (_, coords_ds, to_angstrom) in enumerate(replicas):
            frames = [f for gg, f in chosen if gg == g]
            if frames:  # h5py fancy indexing needs increasing indices, and `chosen` is sorted
                block = np.asarray(coords_ds[:, frames], dtype=np.float32) * np.float32(to_angstrom)
                pool.extend(((g, f), block[:, i]) for i, f in enumerate(frames))
        pool_tm, is_flat = None, False

    residue_type = residues_to_type_ids(residues)
    pyg_dict, pool_sources = {}, []
    for (g, frame_idx), frame in pool:
        pyg_dict[f"{pdb_id}_r{g}_frame{frame_idx}"] = frame_to_pyg_data(frame, residue_type)
        pool_sources.append((used_groups[g], frame_idx))

    # With `tm_scores` present the featuriser draws its k conformers by TM dissimilarity;
    # without them it falls back to `random.sample`.
    fields = dict(pyg_dict=pyg_dict, cluster_members=list(pyg_dict.keys()),
                  source_groups=used_groups, pool_sources=pool_sources,
                  selection=selection, pool_size=int(pool_size),
                  coarse_grain=int(coarse_grain) if selection == "fps" else None)
    if pool_tm is not None:
        fields.update(tm_scores=pool_tm, tm_score_representatives=list(pyg_dict.keys()))
    return Data(**fields), is_flat


def _default_prep_workers() -> int:
    """CPUs this job may use: OMP_NUM_THREADS if set, else the affinity mask capped at 8."""
    try:
        return max(1, int(os.environ["OMP_NUM_THREADS"]))
    except (KeyError, ValueError):
        return max(1, min(len(os.sched_getaffinity(0)), 8))


# Per-worker state for `_build_one` (one h5 handle per process).
_PREP = {}


def _init_prep_worker(traj_h5_path, processed_dir, pool_size, coarse_grain, selection):
    _PREP.update(h5=h5py.File(traj_h5_path, "r"), processed_dir=processed_dir,
                 pool_size=pool_size, coarse_grain=coarse_grain, selection=selection)


def _build_one(job):
    """Build and save one protein's pool. Returns ``(pdb_id, is_flat, error)``."""
    pdb_id, group_names = job
    try:
        ensemble, is_flat = build_ensemble(_PREP["h5"], group_names, pdb_id, _PREP["pool_size"],
                                           _PREP["coarse_grain"], _PREP["selection"])
        path = _PREP["processed_dir"] / f"{pdb_id}.pt"
        torch.save(ensemble, str(path) + ".tmp")
        os.replace(str(path) + ".tmp", path)
        return pdb_id, is_flat, None
    except Exception as exc:  # noqa: BLE001 - the caller reports it and skips the protein
        return pdb_id, False, str(exc)


def build_processed_dataset(
    pdb_ids: list,
    traj_h5_path: Path,
    processed_dir: Path,
    pool_size: int,
    coarse_grain: int,
    force_rebuild: bool,
    workers: int = None,
    selection: str = "fps",
) -> None:
    """Build the conformer pool of every protein that has no current one in ``processed_dir``.
    A cached pool built with a different selection, pool size or coarse grain is rebuilt.
    """
    processed_dir.mkdir(parents=True, exist_ok=True)
    workers = workers or _default_prep_workers()

    def needs_rebuild(pdb_id):
        path = processed_dir / f"{pdb_id}.pt"
        if force_rebuild or not path.exists():
            return True
        try:
            ensemble = torch.load(path, weights_only=False)
            built_with = (getattr(ensemble, "selection", None), getattr(ensemble, "pool_size", None),
                          getattr(ensemble, "coarse_grain", None))
            wanted = (selection, int(pool_size), int(coarse_grain) if selection == "fps" else None)
            return built_with != wanted
        except Exception:
            return True

    pending = [p for p in pdb_ids if needs_rebuild(p)]
    if not pending:
        logger.info(f"All {len(pdb_ids)} ensembles already built in {processed_dir}, skipping.")
        return
    logger.info(f"Building {len(pending)}/{len(pdb_ids)} ensembles into {processed_dir}")

    with h5py.File(traj_h5_path, "r") as h5_file:
        group_lookup = index_h5_groups(h5_file)
    jobs = []
    for pdb_id in pending:
        group_names = resolve_group(pdb_id, group_lookup)
        if not group_names:
            logger.warning(f"{pdb_id}: no matching trajectory group in {traj_h5_path}, skipping.")
            continue
        jobs.append((pdb_id, group_names))

    init_args = (traj_h5_path, processed_dir, pool_size, coarse_grain, selection)
    flat_trajectories, failed = [], {}
    if workers > 1:
        import multiprocessing
        pool = multiprocessing.get_context("fork").Pool(workers, initializer=_init_prep_worker,
                                                        initargs=init_args)
        results = pool.imap_unordered(_build_one, jobs, chunksize=4)
    else:
        pool = None
        _init_prep_worker(*init_args)
        results = map(_build_one, jobs)
    try:
        for pdb_id, is_flat, error in tqdm(results, total=len(jobs),
                                           desc=f"Building conformer ensembles ({workers} workers)"):
            if error is not None:
                failed[pdb_id] = error
            elif is_flat:
                flat_trajectories.append(pdb_id)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
        elif "h5" in _PREP:
            _PREP.pop("h5").close()
    for pdb_id, error in failed.items():
        logger.warning(f"{pdb_id}: building its conformer pool failed ({error}), skipping.")

    if flat_trajectories:
        logger.warning(
            f"{len(flat_trajectories)} trajectories are conformationally flat (all pairwise TM >= 0.9): "
            f"{flat_trajectories} -- these are an easy win for any model, keep in mind when "
            "comparing recovery numbers."
        )


def check_pool_sizes(processed_dir: Path, pdb_ids: list, max_k: int, coarse_grain=None) -> None:
    """Fail before training if any protein's saved pool is smaller than the largest k.
    The featuriser pads a pool smaller than k with duplicate frames, and it does so silently.
    """
    short = {}
    for pdb_id in pdb_ids:
        path = processed_dir / f"{pdb_id}.pt"
        if not path.exists():  # build_processed_dataset already warned and skipped it
            continue
        n = len(torch.load(path, weights_only=False).cluster_members)
        if n < max_k:
            short[pdb_id] = n
    if short:
        worst = min(short.values())
        raise RuntimeError(
            f"{len(short)} protein(s) have a conformer pool smaller than the largest k "
            f"({max_k}); the smallest is {worst}. The featurizer would pad these by "
            f"duplicating frames, which looks like the recovery curve flattening. "
            f"Offenders: {dict(sorted(short.items(), key=lambda kv: kv[1])[:10])}"
            f"{' ...' if len(short) > 10 else ''}. {_pool_remedy(worst, max_k, coarse_grain)}"
        )


def _pool_remedy(worst: int, max_k: int, coarse_grain) -> str:
    """Build the advice half of check_pool_sizes' error message.
    The shortest trajectory holds about `worst * coarse_grain` frames, which sets the stride.
    """
    if not coarse_grain:
        return (f"Lower --coarse-grain so more frames survive subsampling (then "
                f"--force-rebuild), or lower k to {worst}.")
    suggested = max(1, (worst * coarse_grain) // max_k)
    if suggested >= coarse_grain:
        return (f"The shortest trajectory has only ~{worst * coarse_grain} frames, so k={max_k} "
                f"is out of reach at any stride; lower k to {worst} "
                f"or drop these proteins.")
    return (f"--coarse-grain is {coarse_grain}, tuned for a longer-trajectory store; the "
            f"shortest trajectory here holds only ~{worst * coarse_grain} frames. Rerun with "
            f"--coarse-grain {suggested} --force-rebuild to fit k={max_k}, or lower k to "
            f"{worst}.")




def load_pretrained_weights(model: torch.nn.Module, ckpt_path: Path) -> None:
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    prefix = "GNN_model."
    stripped = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
    if not stripped:
        raise RuntimeError(f"No '{prefix}' keys found in {ckpt_path.name}; nothing to load.")
    missing, unexpected = model.load_state_dict(stripped, strict=False)
    # `strict=False` only tolerates the Lightning wrapper keys; any other difference means
    # part of the model is still random. Both released checkpoints load with no missing keys
    # and still score at chance, so judge a checkpoint by eval recovery, not by key counts.
    if missing or unexpected:
        raise RuntimeError(
            f"Partial load of {ckpt_path.name} ({len(stripped)} checkpoint tensors): "
            f"{len(missing)} missing key(s) {sorted(missing)}, "
            f"{len(unexpected)} unexpected key(s) {sorted(unexpected)}. "
            "Reconcile the model config with the checkpoint's hyper_parameters, "
            "or pass --from-scratch. (To fine-tune a released checkpoint, use finetune.py, "
            "which builds the model from the checkpoint's own config.)"
        )
    logger.info(f"Loaded pretrained weights from {ckpt_path} ({len(stripped)} tensors)")


def save_weights(model: torch.nn.Module, optimizer: torch.optim.Optimizer, save_path: Path,
                 epoch: int, step: int, model_cfg, features_cfg, args,
                 extra_hparams: dict = None) -> None:
    # Keys carry upstream's `GNN_model.` prefix, so `--ckpt <path>` reloads a saved run.
    checkpoint = {
        "state_dict": {f"GNN_model.{k}": v for k, v in model.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "step": step,
        "hyper_parameters": {
            "model": OmegaConf.to_container(model_cfg, resolve=True),
            "features": OmegaConf.to_container(features_cfg, resolve=True),
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            **(extra_hparams or {}),
        },
    }
    # Write then rename, so an eviction mid-save leaves no truncated file behind.
    tmp_path = save_path.with_suffix(".tmp")
    torch.save(checkpoint, tmp_path)
    tmp_path.replace(save_path)


class PdbTrackingFeaturiser:
    """Wrap a featuriser and record, in order, which pdb_codes survive featurisation.
    `PTFileDataset` cannot do this: its filtered data and unfiltered pdb_codes go out of sync.
    """

    def __init__(self, featuriser):
        self.featuriser = featuriser
        self.kept_pdb_codes = []

    def __call__(self, protein, pdb_code=None):
        result = self.featuriser(protein, pdb_code=pdb_code)
        if result is not None:
            self.kept_pdb_codes.append(pdb_code)
        return result

    def __getattr__(self, name):
        return getattr(self.featuriser, name)



def _protein_seed(seed: int, pdb_code: str) -> int:
    """Return a per-protein seed that does not depend on split order, batch layout or worker."""
    return (int(seed) * 1_000_003 + zlib.crc32(pdb_code.encode())) % (2 ** 31)


def _featurise_seeded(featuriser, protein, pdb_code, seed):
    """Featurise with the python, numpy and torch RNGs seeded by ``seed``.
    The RNG states are restored afterwards, so the caller's streams do not move.
    """
    states = random.getstate(), np.random.get_state(), torch.get_rng_state()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        return featuriser(protein, pdb_code=pdb_code)
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])


def _load_featurisable(pdb_codes, featuriser, processed_dir, desc, seed=None):
    """Load each protein's raw conformer pool and keep the ones the featuriser accepts.
    The featurised graph is thrown away, because it runs to tens of MB per protein.
    """
    proteins, kept = [], []
    for pdb_code in tqdm(pdb_codes, desc=desc):
        path = processed_dir / f"{pdb_code}.pt"
        if not path.exists():
            continue  # build_processed_dataset already warned about it
        protein = torch.load(path, weights_only=False)
        featurised = (featuriser(protein, pdb_code=pdb_code) if seed is None else
                      _featurise_seeded(featuriser, protein, pdb_code, _protein_seed(seed, pdb_code)))
        if featurised is None:
            logger.warning(f"Skipping {pdb_code}: featuriser rejected it.")
            continue
        proteins.append(protein)
        kept.append(pdb_code)
    return proteins, kept


class ResamplingDataset(torch.utils.data.Dataset):
    """Training split that re-featurises each protein on every `__getitem__`.
    Each draw picks new conformers and new train-time coordinate noise.
    """

    MAX_REDRAWS = 5

    def __init__(self, pdb_codes, featuriser, processed_dir):
        self.featuriser = featuriser
        self.proteins, self.pdb_codes = _load_featurisable(
            pdb_codes, featuriser, processed_dir, "Loading train ensembles")

    def __len__(self):
        return len(self.proteins)

    def __getitem__(self, idx):
        for _ in range(self.MAX_REDRAWS):
            featurised = self.featuriser(self.proteins[idx], pdb_code=self.pdb_codes[idx])
            if featurised is not None:
                return featurised
        raise RuntimeError(f"{self.pdb_codes[idx]}: featuriser rejected {self.MAX_REDRAWS} "
                           f"draws in a row after accepting it up front")


class FixedDrawDataset(torch.utils.data.Dataset):
    """Val or test split featurised on demand, but always to the same input.
    The per-protein seed makes the k-of-pool draw identical in every epoch, worker and run.
    """

    def __init__(self, pdb_codes, featuriser, processed_dir, seed, desc):
        self.featuriser = featuriser
        self.seed = seed
        self.proteins, self.pdb_codes = _load_featurisable(
            pdb_codes, featuriser, processed_dir, desc, seed=seed)

    def __len__(self):
        return len(self.proteins)

    def __getitem__(self, idx):
        pdb_code = self.pdb_codes[idx]
        featurised = _featurise_seeded(self.featuriser, self.proteins[idx], pdb_code,
                                       _protein_seed(self.seed, pdb_code))
        if featurised is None:
            raise RuntimeError(f"{pdb_code}: featuriser rejected the same seeded draw it accepted up front")
        return featurised


class EarlyStopping:
    """Early stopping on val perplexity, with the best epoch's weights kept for test.
    MapDiff and PiFold follow the same protocol. `patience` 0 still selects the best epoch.
    """

    def __init__(self, patience: int = 10):
        self.patience = patience
        self.best_perplexity, self.best_epoch, self.best_state = float("inf"), None, None

    def update(self, model: torch.nn.Module, perplexity: float, epoch: int) -> bool:
        """Record this epoch's val perplexity. Return True if it is a new best."""
        if not perplexity < self.best_perplexity:  # also rejects NaN
            return False
        self.best_perplexity, self.best_epoch = perplexity, epoch
        self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        logger.info(f"New best val perplexity {perplexity:.4f} at epoch {epoch}")
        return True

    def should_stop(self, epoch: int) -> bool:
        if self.patience <= 0 or self.best_epoch is None:
            return False
        epochs_since_best = epoch - self.best_epoch
        if epochs_since_best < self.patience:
            return False
        logger.info(f"Early stopping at epoch {epoch}: val perplexity has not improved in "
                    f"{epochs_since_best} epochs (best {self.best_perplexity:.4f} at epoch "
                    f"{self.best_epoch})")
        return True

    def restore(self, model: torch.nn.Module) -> None:
        if self.best_state is None:
            logger.warning("No finite val perplexity was ever recorded; testing the final weights.")
            return
        model.load_state_dict(self.best_state)
        logger.info(f"Restored the best val epoch ({self.best_epoch}, perplexity "
                    f"{self.best_perplexity:.4f})")


def run_validation(model, val_loader, crit, val_pdb_order,
                   epoch, run, num_params=0, split_name="val"):
    """Score one held-out split and log the same metric keys as the sheaf model.
    ``split_name`` prefixes those keys, so "val" and "test" stay separate W&B series.
    """
    model.eval()

    metrics = ResidueMetrics(three_letter_codes(BASE_AMINO_ACIDS), val_name=split_name)
    # Score with a plain cross-entropy, so perplexity matches the sheaf model's definition.
    scoring_crit = torch.nn.CrossEntropyLoss()
    sample_offset = 0

    with torch.no_grad():
        for batch in tqdm(val_loader, desc=f"{split_name.capitalize()} eval"):
            batch = batch.to(DEVICE)
            logits, valid_mask = model(batch)
            target = batch.seq

            num_proteins_in_batch = batch.batch.max().item() + 1
            batch_pdb_ids = val_pdb_order[sample_offset:sample_offset + num_proteins_in_batch]
            sample_offset += num_proteins_in_batch

            for p_idx, pdb_id in zip(range(num_proteins_in_batch), batch_pdb_ids):
                protein_mask = (batch.batch == p_idx) & valid_mask
                if not protein_mask.any():
                    continue

                masked_logits = logits[protein_mask].cpu()
                masked_seq = target[protein_mask].cpu()

                pred_idx = masked_logits.argmax(dim=-1)
                design = ''.join(BASE_AMINO_ACIDS[i] for i in pred_idx.tolist())

                # GAP and UNKNOWN targets have no column in the 20-class confusion matrix.
                keep = masked_seq < len(BASE_AMINO_ACIDS)
                if keep.any():
                    kept_logits, kept_seq = masked_logits[keep], masked_seq[keep]
                    metrics.add_protein(
                        kept_logits, kept_seq, pdb_id=pdb_id,
                        nll=scoring_crit(kept_logits, kept_seq).item(),
                        sequence=design,
                    )

    log_dict = metrics.to_log_dict(
        cm_title=f"{split_name.capitalize()} Amino Acid Confusion Matrix", epoch=epoch)
    if run:
        run.log(log_dict)
    print(metrics.summary_line(num_params))
    return log_dict


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ds-name", type=str, default="atlas", choices=dataset_splits.DATASETS,
                         help="Which shared dataset to train and evaluate on.")
    parser.add_argument("--traj-h5", type=Path, default=None,
                         help="Trajectory store the conformer ensembles are built from.")
    parser.add_argument("--index-csv", type=Path, default=None,
                         help="Split index csv.")
    parser.add_argument("--val-fold", type=int, default=dataset_splits.DEFAULT_VAL_FOLD,
                         help="ATLAS only: cross_val fold used as the validation split.")
    parser.add_argument("--test-fold", type=int, default=dataset_splits.DEFAULT_TEST_FOLD,
                         help="ATLAS only: cross_val fold held out as the test split.")
    parser.add_argument("--processed-dir", type=Path, default=None,
                         help="Where the .pt conformer ensembles live.")
    parser.add_argument("--max-length", type=int, default=dataset_splits.MAX_LENGTH,
                         help="Drop proteins longer than this many residues; 0 disables the cutoff.")
    parser.add_argument("--k", type=int, default=2, help="Conformers sampled per protein per draw.")
    parser.add_argument("--pool-size", type=int, default=64,
                        help="Conformer pool saved per protein; keep it well above --k.")
    parser.add_argument("--frame-selection", choices=FRAME_SELECTIONS, default="fps",
                        help="How the pool is chosen: 'fps' by TM-score, 'uniform' at random.")
    parser.add_argument("--coarse-grain", type=int, default=None,
                        help="Time subsampling for the pairwise-TM matrix, keyed on --ds-name "
                             f"(default: {DEFAULT_coarse_GRAIN}).")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--batch-size", type=int, default=2,
                        help="Proteins per forward pass; lower this for large --k.")
    parser.add_argument("--effective-batch-size", type=int, default=32,
                        help="Proteins per optimizer step, reached by accumulating gradients.")
    parser.add_argument("--epochs", type=int, default=200,
                        help="Upper bound on epochs; early stopping normally ends the run first.")
    parser.add_argument("--early-stopping-patience", type=int, default=10,
                        help="Stop after this many epochs with no better val perplexity; 0 disables it.")
    parser.add_argument("--max-hours", type=float, default=None,
                        help="Wall-clock budget, counted from process start; test is still scored.")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=dataset_splits.SEED)
    parser.add_argument("--from-scratch", action="store_true", help="Skip loading a pretrained checkpoint.")
    parser.add_argument("--ckpt", type=Path, default=None, help="Override the default single_chain_k{k}.ckpt.")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--save-dir", type=Path, default=THIS_DIR / "weights",
                        help="Trained weights land here as <run_name>_<wandb run id>.ckpt.")
    return parser.parse_args()


def main():
    start_time = time.monotonic()
    args = parse_args()
    if args.effective_batch_size % args.batch_size:
        raise ValueError(f"--effective-batch-size {args.effective_batch_size} is not a multiple "
                         f"of --batch-size {args.batch_size}")
    accum_steps = args.effective_batch_size // args.batch_size
    if args.pool_size < args.k:
        raise ValueError(f"--pool-size {args.pool_size} < --k {args.k}: the featurizer would "
                         f"pad every ensemble with duplicated frames (see check_pool_sizes)")
    if args.coarse_grain is None:
        args.coarse_grain = DEFAULT_coarse_GRAIN[args.ds_name]
        logger.info(f"--coarse-grain defaulted to {args.coarse_grain} for {args.ds_name}")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    traj_h5 = args.traj_h5 or Path(dataset_splits.default_h5(args.ds_name))
    index_csv = args.index_csv or Path(dataset_splits.default_index_csv(args.ds_name))
    ds_tag = dataset_splits.dataset_tag(args.ds_name, traj_h5)
    selection_suffix = "" if args.frame_selection == "fps" else f"_{args.frame_selection}"
    processed_dir = args.processed_dir or (THIS_DIR / f"processed_data_{ds_tag}{selection_suffix}")
    run_name = args.run_name or f"DynamicMPNN_{ds_tag}{selection_suffix}"

    wandb.login(key=os.getenv("WANDB_KEY"))
    run = wandb.init(
        entity="jenslundsgaard7-uw-madison",
        project="SheafProtein",
        name=run_name,
        config={
            "ds_name": args.ds_name,
            "traj_h5": str(traj_h5),
            "index_csv": str(index_csv),
            "val_fold": args.val_fold,
            "max_length": args.max_length,
            "k": args.k,
            "pool_size": args.pool_size,
            "frame_selection": args.frame_selection,
            "coarse_grain": args.coarse_grain,
            "batch_size": args.batch_size,
            "effective_batch_size": args.effective_batch_size,
            "epochs": args.epochs,
            "early_stopping_patience": args.early_stopping_patience,
            "max_hours": args.max_hours,
            "lr": args.lr,
            "seed": args.seed,
            "from_scratch": args.from_scratch,
            "task": f"predicting residues from {args.ds_name} MD conformer ensembles (DynamicMPNN)",
        },
    )

    # Log this script and its dependencies as a W&B artifact.
    artifact = wandb.Artifact(name="scripts", type="model_file")
    artifact.add_file(os.path.abspath(__file__))
    for dependency in (REPO_ROOT / "lib" / "stats_utils.py",
                       REPO_ROOT / "lib" / "residue_classifier_dataset.py",
                       REPO_ROOT / "lib" / "dataset_splits.py",
                       REPO_ROOT / "scripts" / "load_dynamics.py"):
        if dependency.exists():
            artifact.add_file(str(dependency))
    run.log_artifact(artifact)

    train_pdbs, val_pdbs, test_pdbs = dataset_splits.get_splits(
        args.ds_name, index_csv, val_fold=args.val_fold, test_fold=args.test_fold)
    train_pdbs = traj_frames.TrajectoryStore.index(train_pdbs, traj_h5, args.max_length, windows=True)
    val_pdbs = traj_frames.TrajectoryStore.index(val_pdbs, traj_h5, args.max_length, windows=True)
    test_pdbs = traj_frames.TrajectoryStore.index(test_pdbs, traj_h5, args.max_length, windows=True)
    logger.info(f"{args.ds_name}: {len(train_pdbs)} train / {len(val_pdbs)} val / "
                f"{len(test_pdbs)} test proteins (val fold {args.val_fold}, test fold "
                f"{args.test_fold}, max_length={args.max_length})")

    build_processed_dataset(
        pdb_ids=train_pdbs + val_pdbs + test_pdbs,
        traj_h5_path=traj_h5,
        processed_dir=processed_dir,
        pool_size=args.pool_size,
        coarse_grain=args.coarse_grain,
        force_rebuild=args.force_rebuild,
        selection=args.frame_selection,
    )
    # A pool shorter than k is padded with duplicate frames, silently. Fail instead.
    check_pool_sizes(processed_dir, train_pdbs + val_pdbs + test_pdbs, args.k, args.coarse_grain)
    # Drop the ids that have no .pt, because build_processed_dataset only warned about them.
    train_pdbs, val_pdbs, test_pdbs = (
        [p for p in ids if (processed_dir / f"{p}.pt").exists()]
        for ids in (train_pdbs, val_pdbs, test_pdbs))
    logger.info(f"{args.ds_name}: {len(train_pdbs)} train / {len(val_pdbs)} val / "
                f"{len(test_pdbs)} test proteins with a built ensemble")

    model_cfg = OmegaConf.load(constants.HYDRA_CONFIG_PATH / "model" / "AR1_single_chain.yaml")
    features_cfg = OmegaConf.load(constants.HYDRA_CONFIG_PATH / "features" / "ca_bb_single_chain.yaml")
    features_cfg.k = args.k
    # This config pairing is upstream's own `experiment=single_chain_k_conf`, used as shipped.
    # The released checkpoints need a different config, so they are not our init.

    model = hydra.utils.instantiate(model_cfg).to(DEVICE)

    pytorch_total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    run.log({"params": pytorch_total_params})

    if not args.from_scratch:
        ckpt_path = args.ckpt or (THIS_DIR / "DynamicMPNN" / "checkpoints" / f"single_chain_k{args.k}.ckpt")
        if ckpt_path.exists():
            load_pretrained_weights(model, ckpt_path)
        else:
            logger.warning(f"No checkpoint found at {ckpt_path}, training from scratch instead.")

    # Train draws fresh conformers and fresh noise per epoch. Val and test use a fixed seed.
    train_dataset = ResamplingDataset(
        train_pdbs,
        hydra.utils.instantiate(features_cfg, split="train", device="cpu", distance_eps=DISTANCE_EPS),
        processed_dir,
    )
    if len(train_dataset) == 0:
        raise RuntimeError("No training protein survived featurisation.")
    # `pdb_codes` lists the kept proteins in dataset order, which run_validation labels with.
    val_dataset = FixedDrawDataset(
        val_pdbs, hydra.utils.instantiate(features_cfg, split="val", device="cpu", distance_eps=DISTANCE_EPS),
        processed_dir, args.seed, "Loading val ensembles")
    val_pdb_order = val_dataset.pdb_codes

    test_dataset = FixedDrawDataset(
        test_pdbs, hydra.utils.instantiate(features_cfg, split="test", device="cpu", distance_eps=DISTANCE_EPS),
        processed_dir, args.seed, "Loading test ensembles")
    test_pdb_order = test_dataset.pdb_codes

    # MapDiff and PiFold log the same summary key, so the three held-out sets can be compared.
    for split, wanted, kept in (("val", val_pdbs, val_pdb_order), ("test", test_pdbs, test_pdb_order)):
        logger.info(f"{args.ds_name}: featurized {len(kept)}/{len(wanted)} {split} proteins; "
                    f"dropped {sorted(set(wanted) - set(kept))}")
    run.summary["split_counts"] = {"train": len(train_dataset), "val": len(val_dataset),
                                   "test": len(test_dataset)}
    run.summary["val_split_ids"] = list(val_pdb_order)
    run.summary["test_split_ids"] = list(test_pdb_order)

    # On one GPU, the paper's batch of 32 becomes `accum_steps` forward passes per step.
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.num_workers, collate_fn=safe_collate,
        persistent_workers=args.num_workers > 0,
    )
    if len(train_loader) == 0:
        raise RuntimeError(f"{len(train_dataset)} training proteins is less than one "
                           f"--batch-size {args.batch_size} batch.")
    steps_per_epoch = -(-len(train_loader) // accum_steps)
    logger.info(f"{len(train_loader)} forward passes of {args.batch_size} per epoch, accumulated "
                f"{accum_steps} at a time -> {steps_per_epoch} optimizer steps of up to "
                f"{args.effective_batch_size} proteins")
    run.summary["steps_per_epoch"] = steps_per_epoch
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=safe_collate,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=safe_collate,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    crit = torch.nn.CrossEntropyLoss(label_smoothing=0.05, ignore_index=GAP_TOKEN)

    # The W&B run id keeps resubmitted jobs from overwriting each other's weights.
    args.save_dir.mkdir(parents=True, exist_ok=True)
    save_path = args.save_dir / f"{run_name}_{run.id}.ckpt"
    best_path = args.save_dir / f"{run_name}_{run.id}_best.ckpt"
    run.summary["weights_path"] = save_path.name
    run.summary["best_weights_path"] = best_path.name

    stopper = EarlyStopping(args.early_stopping_patience)
    stopped_epoch = args.epochs - 1
    step = 0
    deadline = start_time + args.max_hours * 3600 if args.max_hours else None
    for epoch in range(args.epochs):
        epoch_start = time.monotonic()
        model.train()

        total_loss, window_loss = 0.0, 0.0
        optimizer.zero_grad()
        for batch_idx, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch} Train")):
            batch = batch.to(DEVICE)
            # The epoch's last window can be short, so average over the passes it has.
            window_start = batch_idx - batch_idx % accum_steps
            window_size = min(accum_steps, len(train_loader) - window_start)

            logits, valid_mask = model(batch)
            loss = crit(logits[valid_mask], batch.seq[valid_mask])
            (loss / window_size).backward()
            total_loss += loss.item()
            window_loss += loss.item() / window_size

            if batch_idx - window_start + 1 == window_size:
                optimizer.step()
                optimizer.zero_grad()
                step += 1
                run.log({"train_loss": window_loss, "epoch": epoch, "step": step})
                window_loss = 0.0

        logger.info(f"Epoch {epoch}: train loss {total_loss / len(train_loader):.4f}")

        metrics = run_validation(model, val_loader, crit, val_pdb_order, epoch, run,
                                  num_params=pytorch_total_params)
        print(f"Val Perplexity: {metrics['val_perp_mean']:.4f} \\pm {metrics['val_perp_std']:.4f}")
        print(f"Top-1 Recovery: {metrics['val_top1_acc_mean']:.4f} \\pm {metrics['val_top1_acc_std']:.4f}")
        print(f"Top-5 Recovery: {metrics['val_top5_acc_mean']:.4f} \\pm {metrics['val_top5_acc_std']:.4f}")
        print(f"Top-10 Recovery: {metrics['val_top10_acc_mean']:.4f} \\pm {metrics['val_top10_acc_std']:.4f}")

        # Overwrite every epoch, so an evicted job still brings home its latest weights.
        save_weights(model, optimizer, save_path, epoch, step, model_cfg, features_cfg, args)
        logger.info(f"Saved epoch {epoch} weights to {save_path}")
        if stopper.update(model, metrics["val_perp_mean"], epoch):
            # Save the best weights too, so an evicted job brings them home.
            save_weights(model, optimizer, best_path, epoch, step, model_cfg, features_cfg, args)
            run.log({"best_val_perp_mean": stopper.best_perplexity,
                     "best_val_epoch": stopper.best_epoch, "epoch": epoch})
        if stopper.should_stop(epoch):
            run.log({"early_stopped_epoch": epoch, "epoch": epoch})
            stopped_epoch = epoch
            break
        if deadline is not None:
            now = time.monotonic()
            if now + (now - epoch_start) > deadline:
                logger.info(f"Stopping at epoch {epoch}: another {(now - epoch_start) / 60:.1f}-min "
                            f"epoch would pass --max-hours {args.max_hours} "
                            f"({(now - start_time) / 3600:.2f} h elapsed)")
                run.log({"time_stopped_epoch": epoch, "epoch": epoch})
                stopped_epoch = epoch
                break

    run.summary.update({"best_val_perp_mean": stopper.best_perplexity,
                        "best_val_epoch": stopper.best_epoch, "stopped_epoch": stopped_epoch})

    # Score the test split exactly once, with the best val epoch's weights.
    stopper.restore(model)
    logger.info(f"Scoring the held-out test split ({len(test_pdb_order)} proteins)")
    test_metrics = run_validation(model, test_loader, crit, test_pdb_order, stopper.best_epoch, run,
                                   num_params=pytorch_total_params, split_name="test")
    print(f"Test Perplexity: {test_metrics['test_perp_mean']:.4f} \\pm {test_metrics['test_perp_std']:.4f}")
    print(f"Test Top-1 Recovery: {test_metrics['test_top1_acc_mean']:.4f} \\pm {test_metrics['test_top1_acc_std']:.4f}")
    print(f"Test Top-5 Recovery: {test_metrics['test_top5_acc_mean']:.4f} \\pm {test_metrics['test_top5_acc_std']:.4f}")
    print(f"Test Top-10 Recovery: {test_metrics['test_top10_acc_mean']:.4f} \\pm {test_metrics['test_top10_acc_std']:.4f}")
    run.summary.update({k: v for k, v in test_metrics.items() if isinstance(v, (int, float))})

    run.finish()


if __name__ == "__main__":
    main()
