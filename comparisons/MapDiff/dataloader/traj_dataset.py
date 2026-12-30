"""MapDiff datasets over MD frames: one frame per item for training, one 128-frame window for scoring.
The Online* classes featurize in the DataLoader workers, because saved graphs cost ~4 KB per residue per frame.
"""
import bisect
import os
import sys
import tempfile
import warnings

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from dataloader.collator import CollatorDiff
from dataloader.large_dataset import to_model_graph

try:
    import traj_frames
except ImportError:
    for _up in ('.', '..', '../..', '../../..'):
        _cand = os.path.join(os.path.dirname(os.path.abspath(__file__)), _up, 'lib')
        if os.path.isdir(_cand):
            sys.path.insert(0, os.path.abspath(_cand))
            break
    import traj_frames

import dataset_splits
import relaxed_pdb  # from lib/, which the import above put on sys.path

average_frame_logits = traj_frames.average_frame_logits


def list_frame_files(protein_id, protein_dir, max_frames=None):
    """Sorted ``(frame_key, path)`` pairs for one protein, where ``frame_key`` is
    ``(trajectory group, frame index)``."""
    if not os.path.isdir(protein_dir):
        return []
    keyed = sorted((traj_frames.parse_frame_filename(protein_id, f), f)
                   for f in os.listdir(protein_dir) if f.endswith('.pt'))
    if max_frames is not None and 0 < max_frames < len(keyed):
        keyed = [keyed[i] for i in traj_frames.select_frames(len(keyed), max_frames=max_frames)]
    return [(key, os.path.join(protein_dir, f)) for key, f in keyed]


class TrajFrames(Dataset):
    """One featurized MD frame per item, read from saved .pt graphs.
    ``windows=True`` also builds the 128-frame windows the sheaf model scores."""

    def __init__(self, split_dir, protein_ids, max_length=None, max_frames=None, verbose=True,
                 windows=False):
        if windows and max_frames is not None:
            raise ValueError(
                'windows=True needs every sheaf frame, so max_frames must be None. '
                'Got max_frames {}'.format(max_frames))
        self.split_dir = split_dir
        self.protein_ids, self.frame_counts, self.items = [], [], []
        self.missing, self.too_long = [], []

        iterator = tqdm(protein_ids, desc=f'indexing frames in {split_dir}') if verbose else protein_ids
        for protein_id in iterator:
            frames = list_frame_files(protein_id, os.path.join(split_dir, protein_id), max_frames)
            if not frames:
                self.missing.append(protein_id)
                continue
            if max_length is not None and torch.load(frames[0][1]).x.shape[0] > max_length:
                self.too_long.append(protein_id)
                continue
            self.protein_ids.append(protein_id)
            self.frame_counts.append(len(frames))
            self.items.extend((protein_id, frame_key, path) for frame_key, path in frames)

        self.list_IDs = [f'{p}.pt' for p in self.protein_ids]
        self.position_of = {(protein_id, frame_key): position
                            for position, (protein_id, frame_key, _) in enumerate(self.items)}
        self.windows, self.incomplete_windows = self._build_windows() if windows else ([], [])
        if verbose:
            print(f'{split_dir}: {len(self.protein_ids)} proteins, {len(self.items)} frames')
            if windows:
                print(f'{split_dir}: {len(self.windows)} windows of {dataset_splits.WINDOW_LEN} frames')
            if self.incomplete_windows:
                print(f'{split_dir}: dropped {len(self.incomplete_windows)} windows with a missing '
                      f'frame: {self.incomplete_windows[:10]}')
            if self.missing:
                print(f'{split_dir}: {len(self.missing)}/{len(protein_ids)} proteins have no featurized '
                      f'frame and are skipped: {self.missing}')
            if self.too_long:
                print(f'{split_dir}: dropped {len(self.too_long)} proteins over max_length={max_length}')

    def _build_windows(self):
        by_group = {}
        for protein_id, (group_name, frame_index), _ in self.items:
            by_group.setdefault((protein_id, group_name), set()).add(frame_index)
        kept, incomplete = [], []
        for (protein_id, group_name), present in by_group.items():
            length = max(present) + 1
            if length < dataset_splits.WINDOW_LEN:
                continue
            for start in range(0, length - dataset_splits.WINDOW_LEN + 1, dataset_splits.WINDOW_STEP):
                target = kept if all(start + i in present
                                     for i in range(dataset_splits.WINDOW_LEN)) else incomplete
                target.append((protein_id, (group_name, start)))
        return kept, incomplete

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        protein_id, (group_name, frame_index), path = self.items[index]
        graph = to_model_graph(torch.load(path), protein_id)
        graph.frame_index = frame_index
        graph.traj_group = group_name
        return graph

    def sampler(self, frames_per_protein=None, shuffle=True, seed=0):
        """Draw ``frames_per_protein`` random frames of each protein per epoch.
        Pass the result as ``DataLoader(sampler=...)``."""
        return traj_frames.FramesPerProteinSampler(self.frame_counts, frames_per_protein, shuffle, seed)


class TrajEnsembles(Dataset):
    """One group of frames per item: a 128-frame window with ``windows=True``, else one protein.
    It wraps a `TrajFrames`, so both agree on the proteins and frames they keep."""

    def __init__(self, split_dir, protein_ids, max_length=None, max_frames=None, verbose=True,
                 windows=False):
        self.frames = TrajFrames(split_dir, protein_ids, max_length, max_frames, verbose, windows)
        self.protein_ids = self.frames.protein_ids
        self.frame_counts = self.frames.frame_counts
        self.list_IDs = self.frames.list_IDs
        self.windows = self.frames.windows
        offsets, total = [], 0
        for n in self.frame_counts:
            offsets.append(total)
            total += n
        self.offsets = offsets

    def __len__(self):
        return len(self.windows) if self.windows else len(self.protein_ids)

    def __getitem__(self, index):
        if self.windows:
            protein_id, window_key = self.windows[index]
            graphs = [self.frames[self.frames.position_of[(protein_id, key)]]
                      for key in traj_frames.window_frame_keys(window_key)]
            return protein_id, window_key, graphs
        start = self.offsets[index]
        graphs = [self.frames[i] for i in range(start, start + self.frame_counts[index])]
        return self.protein_ids[index], graphs


class EnsembleCollator:
    """Collate one `TrajEnsembles` item into model-ready chunks. Use ``batch_size=1``.
    The chunks stay in frame order, which is what `average_frame_logits` expects."""

    def __init__(self, chunk_size=None):
        self.chunk_size = chunk_size
        self.collate = CollatorDiff()

    def __call__(self, batch):
        if len(batch) != 1:
            raise ValueError('EnsembleCollator collates one protein at a time -- use batch_size=1')
        item = batch[0]
        if len(item) == 3:
            protein_id, window_key, graphs = item
        else:
            (protein_id, graphs), window_key = item, None
        lengths = {g.x.shape[0] for g in graphs}
        if len(lengths) != 1:
            raise ValueError(f'{protein_id}: frames disagree on residue count {sorted(lengths)}')
        size = self.chunk_size or len(graphs)
        return {
            'name': protein_id,
            'window': window_key,
            'frame_keys': [(g.traj_group, int(g.frame_index)) for g in graphs],
            'num_frames': len(graphs),
            'chunks': [self.collate(graphs[i:i + size]) for i in range(0, len(graphs), size)],
            'target': graphs[0].x.argmax(dim=-1),
        }


# On-the-fly featurization: no graphs on disk.

def featurize_record(record):
    """Turn one frame record into a raw `pdb2graph` graph, through a temporary PDB file."""
    from data.generate_graph_cath import pdb2graph  # lazy: this import pulls in the CATH code

    fd, tmp_path = tempfile.mkstemp(suffix='.pdb')
    os.close(fd)
    try:
        relaxed_pdb.write_record_pdb(record, tmp_path)
        return pdb2graph(tmp_path)
    finally:
        os.remove(tmp_path)


class OnlineTrajFrames(Dataset):
    """`TrajFrames` without the .pt files: a DataLoader worker featurizes each frame when asked.
    It indexes the same frames data/graphs_from_traj.py would write, so both modes see one set."""

    MAX_FALLBACK = 8

    def __init__(self, h5_path, protein_ids, ds_name, max_length=None, max_frames=None, stride=1,
                 fallback=True, verbose=True, windows=False):
        self.store = traj_frames.TrajectoryStore(h5_path)
        self.entries, self.missing = self.store.index(protein_ids, ds_name, stride=stride, max_frames=max_frames,
                                                      max_length=max_length, verbose=verbose, windows=windows)
        self.store.close()  # reopened lazily in each worker
        self.protein_ids = [p for p in dict.fromkeys(protein_ids) if p in self.entries]
        self.frame_counts = [len(self.entries[p]['frames']) for p in self.protein_ids]
        self.offsets, total = [], 0
        for n in self.frame_counts:
            self.offsets.append(total)
            total += n
        self._len = total
        self.position_of = {}
        for offset, protein_id in zip(self.offsets, self.protein_ids):
            for j, frame_key in enumerate(self.entries[protein_id]['frames']):
                self.position_of[frame_key] = offset + j
        self.windows = [(protein_id, window_key)
                        for protein_id in self.protein_ids
                        for window_key in self.entries[protein_id].get('windows', ())]
        self.list_IDs = [f'{p}.pt' for p in self.protein_ids]
        self.fallback = fallback
        if verbose:
            print(f'{h5_path}: {len(self.protein_ids)} proteins, {total} frames (featurized on the fly)')
            if self.missing:
                print(f'{len(self.missing)}/{len(protein_ids)} proteins dropped: {self.missing}')

    def __len__(self):
        return self._len

    def locate(self, index):
        """``(protein position, frame position within that protein)`` of flat item ``index``."""
        if not 0 <= index < self._len:
            raise IndexError(index)
        position = bisect.bisect_right(self.offsets, index) - 1
        return position, index - self.offsets[position]

    def featurize(self, protein_id, frame_key):
        entry = self.entries[protein_id]
        record = next(self.store.frame_records(protein_id, entry, [frame_key]))
        raw = featurize_record(record)
        if raw is None:
            raise ValueError('pdb2graph returned None')
        graph = to_model_graph(raw, protein_id)
        graph.frame_index = int(frame_key[1])
        graph.traj_group = frame_key[0]
        return graph

    def __getitem__(self, index):
        position, j = self.locate(index)
        protein_id = self.protein_ids[position]
        frames = self.entries[protein_id]['frames']
        attempts = min(len(frames), self.MAX_FALLBACK) if self.fallback else 1
        errors = []
        for t in range(attempts):
            frame_key = frames[(j + t) % len(frames)]
            try:
                return self.featurize(protein_id, frame_key)
            except Exception as exc:  # noqa: BLE001 -- one bad frame skips just that frame
                errors.append((frame_key, str(exc)))
        if not self.fallback:
            warnings.warn(f'{protein_id}: skipping frame {errors[0][0]} ({errors[0][1]})')
            return None
        raise RuntimeError(f'{protein_id}: {attempts} consecutive frames failed to featurize: {errors}')

    def sampler(self, frames_per_protein=None, shuffle=True, seed=0):
        """Same as `TrajFrames.sampler`."""
        return traj_frames.FramesPerProteinSampler(self.frame_counts, frames_per_protein, shuffle, seed)


def _subsample_windows(windows, windows_per_protein=None):
    """Keep at most `windows_per_protein` of each protein's windows, spread evenly along its
    trajectory (a single window is taken from the middle, not the start, which is still
    equilibrating).

    `WINDOW_STEP` (32) is a quarter of `WINDOW_LEN` (128), so consecutive windows overlap by
    75% and scoring all of them spends most of the time re-scoring frames. Validation only has
    to rank checkpoints for model selection, so one window per protein is enough; `None` (the
    default, and what the test split uses) keeps every window.
    """
    if not windows_per_protein or not windows:
        return windows
    by_protein = {}
    for protein_id, window_key in windows:
        by_protein.setdefault(protein_id, []).append(window_key)
    kept = []
    for protein_id, keys in by_protein.items():
        n = min(windows_per_protein, len(keys))
        if n == 1:
            picks = [len(keys) // 2]
        else:
            picks = sorted({round(i * (len(keys) - 1) / (n - 1)) for i in range(n)})
        kept.extend((protein_id, keys[i]) for i in picks)
    return kept


class OnlineTrajEnsembles:
    """An on-the-fly `TrajEnsembles` loader: it yields dicts like `EnsembleCollator`'s, but
    ``chunks`` is a generator, so read ``num_frames``, ``frame_keys`` and ``target`` only after it."""

    def __init__(self, frames, chunk_size=8, num_workers=8, windows_per_protein=None):
        if frames.fallback:
            raise ValueError('build the evaluation OnlineTrajFrames with fallback=False')
        self.frames = frames
        self.chunk_size = chunk_size or max(frames.frame_counts, default=1)
        self.num_workers = num_workers
        self.collate = CollatorDiff()
        self.protein_ids = frames.protein_ids
        self.frame_counts = frames.frame_counts
        self.list_IDs = frames.list_IDs
        # `self.windows` drives both `_batches()` and `self.units`, so subsample it once, here,
        # and the two stay in lockstep.
        self.windows = _subsample_windows(frames.windows, windows_per_protein)
        if self.windows:
            n_chunks = -(-dataset_splits.WINDOW_LEN // self.chunk_size)
            self.units = [(protein_id, window_key, n_chunks)
                          for protein_id, window_key in self.windows]
        else:
            self.units = [(protein_id, None, -(-n // self.chunk_size))
                          for protein_id, n in zip(self.protein_ids, self.frame_counts)]
        self.chunks_per_protein = [n_chunks for _, _, n_chunks in self.units]

    def __len__(self):
        return len(self.units)

    def _batches(self):
        if self.windows:
            for _, window_key in self.windows:
                items = [self.frames.position_of[key]
                         for key in traj_frames.window_frame_keys(window_key)]
                for start in range(0, len(items), self.chunk_size):
                    yield items[start:start + self.chunk_size]
            return
        for offset, n in zip(self.frames.offsets, self.frame_counts):
            for start in range(0, n, self.chunk_size):
                yield list(range(offset + start, offset + min(start + self.chunk_size, n)))

    def _collate(self, graphs):
        graphs = [g for g in graphs if g is not None]
        if not graphs:
            return None
        return {'keys': [(g.traj_group, int(g.frame_index)) for g in graphs], 'n': len(graphs),
                'target': graphs[0].x.argmax(dim=-1), 'batch': self.collate(graphs)}

    def _protein_chunks(self, stream, n_chunks, item):
        for _ in range(n_chunks):
            chunk = next(stream)
            if chunk is None:
                continue
            if 'target' in item and item['target'].shape != chunk['target'].shape:
                raise ValueError(f"{item['name']}: frames disagree on residue count")
            item['target'] = chunk['target']
            item['num_frames'] += chunk['n']
            item['frame_keys'].extend(chunk['keys'])
            yield chunk['batch']

    def __iter__(self):
        loader = DataLoader(self.frames, batch_sampler=list(self._batches()), num_workers=self.num_workers,
                            collate_fn=self._collate)
        stream = iter(loader)
        for protein_id, window_key, n_chunks in self.units:
            item = {'name': protein_id, 'window': window_key, 'num_frames': 0, 'frame_keys': []}
            chunks = self._protein_chunks(stream, n_chunks, item)
            item['chunks'] = chunks
            yield item
            for _ in chunks:  # the consumer stopped early: keep the stream aligned
                pass


def compute_marginal(frames, out_path, num_workers=8):
    """Write the amino-acid marginal over one frame of each protein."""
    first_frames = torch.utils.data.Subset(frames, frames.offsets)
    loader = DataLoader(first_frames, batch_size=1, num_workers=num_workers, collate_fn=lambda b: b[0])
    counts, used = torch.zeros(20), 0
    for graph in tqdm(loader, desc='computing amino-acid marginal'):
        if graph is None:
            continue
        counts += graph.x[:, :20].sum(dim=0)
        used += 1
    marginal = counts / counts.sum()
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    torch.save(marginal, out_path)
    print(f'Saved amino-acid marginal over {used} proteins ({int(counts.sum())} residues) to {out_path}')
    return marginal
