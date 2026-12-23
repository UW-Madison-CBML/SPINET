import os
import os.path as osp
import sys

import numpy as np

HERE = osp.dirname(osp.abspath(__file__))

try:
    import dataset_splits
    import relaxed_pdb
    import traj_frames
except ImportError:
    for _up in ('.', '..', '../..', '../../..'):
        _cand = osp.join(HERE, _up, 'lib')
        if osp.isdir(_cand):
            sys.path.insert(0, osp.abspath(_cand))
            break
    import dataset_splits
    import relaxed_pdb
    import traj_frames

SAMPLING_MODES = ('uniform', 'random', 'tm')

CA_ATOM_IDX = relaxed_pdb.BACKBONE_ATOMS.index('CA')


def window_id(protein_id, window_key):
    """Name one window, e.g. ``1abc_A__temp_1+1abc_A_R1__00064``.
    """
    return '{}__{}'.format(
        protein_id, traj_frames.frame_key_filename(protein_id, window_key, suffix=''))


# TM score copied from DynamicMPNN
def _batched_tm(reference, mobiles):
    """TM score of every frame in ``mobiles`` (M, R, 3) against ``reference`` (R, 3)."""
    ref_c = reference - reference.mean(axis=0)
    mob_c = mobiles - mobiles.mean(axis=1, keepdims=True)
    covariance = np.einsum('mra,rb->mab', mob_c, ref_c)
    v_matrix, _, w_transpose = np.linalg.svd(covariance)
    correction = np.broadcast_to(np.eye(3), covariance.shape).copy()
    correction[np.linalg.det(v_matrix @ w_transpose) < 0, -1, -1] = -1.0
    rotation = v_matrix @ correction @ w_transpose
    aligned = mob_c @ rotation
    distances = np.linalg.norm(ref_c[None] - aligned, axis=-1)  # M, R
    length = reference.shape[0]
    d0 = max(1.24 * max(length - 15, 1) ** (1.0 / 3.0) - 1.8, 0.5)
    return np.mean(1.0 / (1.0 + np.square(distances / d0)), axis=1)


def pairwise_tm(coords):
    """``(T, T)`` TM-similarity matrix over one window, 1.0 on the diagonal.

    ``coords`` is ``(T, R, 4, 3)`` in `relaxed_pdb.BACKBONE_ATOMS` order and Angstroms -- what
    `traj_frames.TrajectoryStore.read_frames` returns.
    """
    ca = np.asarray(coords[:, :, CA_ATOM_IDX, :], dtype=np.float64)  # T, R, 3
    num_frames = ca.shape[0]
    matrix = np.eye(num_frames, dtype=np.float32)
    for i in range(num_frames - 1):
        row = _batched_tm(ca[i], ca[i + 1:]).astype(np.float32)
        matrix[i, i + 1:] = row
        matrix[i + 1:, i] = row
    return matrix


def tm_dissimilar_indices(tm_matrix, n_states):
    """Grab n most dissimilar pairs from tm score matrix."""
    num_frames = tm_matrix.shape[0]
    if n_states >= num_frames:
        return list(range(num_frames))
    if n_states <= 0:
        raise ValueError('n_states must be >= 1, got {}'.format(n_states))

    working = np.array(tm_matrix, dtype=np.float64, copy=True)
    if n_states == 1:
        # No pair to be far apart. Take the frame closest to all the others, the window's
        # single most representative conformation.
        return [int(working.mean(axis=1).argmax())]

    np.fill_diagonal(working, np.inf)
    first, second = np.unravel_index(int(working.argmin()), working.shape)
    chosen = [int(first), int(second)]

    np.fill_diagonal(working, 1.0)
    while len(chosen) < n_states:
        worst_similarity = working[chosen].max(axis=0)  # per frame, vs. everything chosen
        worst_similarity[chosen] = np.inf
        chosen.append(int(worst_similarity.argmin()))
    return sorted(chosen)


def state_positions(mode, window_len, n_states, tm_matrix=None, rng=None):
    """Which positions inside a window to use as ADFLIP's states. Returns sorted ints.

    ``mode`` is one of `SAMPLING_MODES`. ``tm_matrix`` is required for ``tm`` and ignored
    otherwise; ``rng`` (a `numpy.random.Generator`) is required for ``random``.
    """
    n_states = min(int(n_states), int(window_len))
    if mode == 'uniform':
        return traj_frames.select_frames(window_len, max_frames=n_states)
    if mode == 'random':
        if rng is None:
            raise ValueError("mode 'random' needs an rng")
        return sorted(int(i) for i in rng.choice(window_len, size=n_states, replace=False))
    if mode == 'tm':
        if tm_matrix is None:
            raise ValueError("mode 'tm' needs a TM matrix")
        return tm_dissimilar_indices(tm_matrix, n_states)
    raise ValueError('unknown sampling mode {!r}, want one of {}'.format(mode, SAMPLING_MODES))


class WindowSet:
    """Every 128-frame window of a set of proteins, and the PDB files one window turns into.

    `windows` is a list of ``(protein_id, window_key)``, which is the item list a split's
    DataLoader indexes. Build one per run and share it across train, val and test.
    """

    def __init__(self, traj_h5, ds_name, protein_ids, max_length=None, limit_windows=0,
                 verbose=True):
        self.store = traj_frames.TrajectoryStore(traj_h5)
        self.ds_name = ds_name
        # windows=True needs every sheaf frame, so stride stays 1 and max_frames stays None.
        self.entries, self.failures = self.store.index(
            protein_ids, ds_name, max_length=max_length, windows=True, verbose=verbose)

        self.windows = []
        for protein_id, entry in self.entries.items():
            keys = entry['windows']
            if limit_windows:
                keys = keys[:limit_windows]
            self.windows.extend((protein_id, key) for key in keys)

    def close(self):
        self.store.close()

    def windows_of(self, protein_ids):
        wanted = set(protein_ids)
        return [(pid, key) for pid, key in self.windows if pid in wanted]

    def read_window(self, protein_id, window_key):
        """``(frame keys, coords)`` for a whole window. ``coords`` is ``(128, R, 4, 3)``."""
        keys = traj_frames.window_frame_keys(window_key)
        return keys, self.store.read_frames(self.entries[protein_id], keys)

    def tm_matrix(self, protein_id, window_key, cache_dir=None):
        """This window's ``(128, 128)`` TM matrix, cached on disk when ``cache_dir`` is given.

        The matrix costs ~128*127/2 superpositions and does not change between epochs, so the
        cache is what makes ``--state-sampling tm`` affordable over a long run.
        """
        path = None
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            path = osp.join(cache_dir, window_id(protein_id, window_key) + '.tm.npy')
            if osp.exists(path):
                return np.load(path)

        _keys, coords = self.read_window(protein_id, window_key)
        matrix = pairwise_tm(coords)
        if path:
            np.save(path + '.tmp.npy', matrix)
            os.replace(path + '.tmp.npy', path)
        return matrix

    def state_paths(self, protein_id, window_key, out_dir, n_states, mode='uniform',
                    rng=None, tm_cache_dir=None):
        """Write this window's chosen frames out as PDBs. Returns ``(paths, positions)``.

        ``positions`` are the indices inside the window that were drawn, for logging.

        Each file stem holds the protein, the replica group, the window start and the frame
        index, because `multi_state.prepare_states` refuses two states with the same stem:
        ADFLIP's `sc_packing` writes ``<stem>_0.pdb`` and they would overwrite each other.
        """
        tm = (self.tm_matrix(protein_id, window_key, tm_cache_dir) if mode == 'tm' else None)
        positions = state_positions(mode, dataset_splits.WINDOW_LEN, n_states,
                                    tm_matrix=tm, rng=rng)

        keys = traj_frames.window_frame_keys(window_key)
        chosen = [keys[i] for i in positions]

        name = window_id(protein_id, window_key)
        folder = osp.join(out_dir, name)
        os.makedirs(folder, exist_ok=True)

        paths = []
        entry = self.entries[protein_id]
        for key, record in zip(chosen, self.store.frame_records(protein_id, entry,
                                                                frame_keys=chosen)):
            path = osp.join(folder, '{}_f{:05d}.pdb'.format(name, int(key[1])))
            relaxed_pdb.write_record_pdb(record, path)
            paths.append(path)
        return paths, positions
