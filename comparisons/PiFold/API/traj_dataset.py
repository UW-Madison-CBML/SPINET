"""PiFold datasets over MD frames: train on single frames, evaluate one 128-frame window.
Frames and windows match the sheaf model's (lib/traj_frames.sheaf_windows).
"""
import os
import sys

import torch
import torch.utils.data as data

from .dataloader_gtrans import DataLoader_GTrans
from .featurizer import featurize_GTrans

try:
    import dataset_splits
    import traj_frames
except ImportError:
    for _up in ('.', '..', '../..', '../../..'):
        _cand = os.path.join(os.path.dirname(os.path.abspath(__file__)), _up, 'lib')
        if os.path.isdir(_cand):
            sys.path.insert(0, os.path.abspath(_cand))
            break
    import dataset_splits
    import traj_frames

ALPHABET = 'ACDEFGHIKLMNPQRSTVWY'
ATOM_INDEX = {atom: i for i, atom in enumerate(traj_frames.BACKBONE_ATOMS)}
SPLITS = ('train', 'valid', 'test')

# PiFold emits log-probabilities, so re-apply log_softmax after averaging, before an NLL.
average_frame_logits = traj_frames.average_frame_logits


def _entry(protein_id, seq, coords, frame_key, category):
    """One frame as a `featurize_GTrans` entry, with the same keys as `RelaxedStructures`."""
    return {
        'title': protein_id,
        'seq': seq,
        'N': coords[:, ATOM_INDEX['N']],
        'CA': coords[:, ATOM_INDEX['CA']],
        'C': coords[:, ATOM_INDEX['C']],
        'O': coords[:, ATOM_INDEX['O']],
        'score': 100.0,
        'category': category,
        # (trajectory group, frame index): replicas are separate groups.
        'frame_key': (str(frame_key[0]), int(frame_key[1])),
    }


class _TrajectorySplits:
    """Index of one dataset's trajectories. The per-split datasets share it, so the h5
    metadata is read once."""

    def __init__(self, path='./', ds_name='atlas', index_csv=None, traj_h5=None,
                 max_length=dataset_splits.MAX_LENGTH, frame_stride=1, max_frames=None,
                 val_fold=dataset_splits.DEFAULT_VAL_FOLD, test_fold=dataset_splits.DEFAULT_TEST_FOLD,
                 splits=SPLITS, windows=True):
        if windows and (frame_stride != 1 or max_frames is not None):
            raise ValueError('windows=True scores the sheaf model\'s 128-frame windows, which need '
                             'every frame: frame_stride must be 1 and max_frames None')
        self.ds_name = ds_name.lower()
        index_csv = index_csv or os.path.join(path, dataset_splits.default_index_csv(self.ds_name))
        traj_h5 = traj_h5 or os.path.join(path, dataset_splits.default_h5(self.ds_name))
        for f in (index_csv, traj_h5):
            if not os.path.exists(f):
                raise FileNotFoundError('no such file: {} !!!'.format(f))
        self.store = traj_frames.TrajectoryStore(traj_h5)

        train_ids, val_ids, test_ids = dataset_splits.get_splits(
            self.ds_name, index_csv, val_fold=val_fold, test_fold=test_fold)
        split_ids = dict(zip(SPLITS, (train_ids, val_ids, test_ids)))
        wanted = [p for s in splits for p in split_ids[s]]

        entries, failures = self.store.index(wanted, self.ds_name, stride=frame_stride, max_frames=max_frames,
                                             max_length=max_length, windows=windows)
        # Opened in the parent only to index; workers reopen their own handle.
        self.store.close()
        alphabet = set(ALPHABET)
        self.dropped = {'unusable_trajectory': {}, 'nonstandard_residue': []}
        for protein_id, reason in failures.items():
            self.dropped['unusable_trajectory'][protein_id] = reason
        self.split_entries = {}
        for split in SPLITS:
            kept = {}
            for protein_id in (split_ids[split] if split in splits else []):
                entry = entries.get(protein_id)
                if entry is None:
                    continue
                if set(entry['seq']) - alphabet:
                    self.dropped['nonstandard_residue'].append(protein_id)
                    continue
                kept[protein_id] = entry
            self.split_entries[split] = kept

        print('{}: {} train / {} valid / {} test trajectories ({} / {} / {} frames)'.format(
            self.ds_name, *(len(self.split_entries[s]) for s in SPLITS),
            *(sum(len(e['frames']) for e in self.split_entries[s].values()) for s in SPLITS)))
        if failures:
            print('{}: dropped {} protein(s) with unusable trajectories: {}'.format(
                self.ds_name, len(failures), failures))


class TrajectoryFrames(data.Dataset):
    """One MD frame per item, for training. Coordinates are read lazily, because every frame
    of every protein would need tens of GB of memory.
    """

    def __init__(self, index, mode, max_frames=None):
        self.index = index
        self.store = index.store
        self.mode = mode
        self.entries = index.split_entries[mode]
        self.protein_ids = list(self.entries)
        self.frames_of = {}
        for p in self.protein_ids:
            frames = self.entries[p]['frames']
            keep = traj_frames.select_frames(len(frames), max_frames=max_frames)
            self.frames_of[p] = [frames[i] for i in keep]
        self.frame_counts = [len(self.frames_of[p]) for p in self.protein_ids]
        self.items = [(p, f) for p in self.protein_ids for f in self.frames_of[p]]
        self.dropped = index.dropped
        self.category = index.ds_name.upper()

    @classmethod
    def from_splits(cls, mode='train', **kwargs):
        return cls(_TrajectorySplits(**kwargs), mode)

    def split_ids(self, mode=None):
        """Protein ids in this split, in split order. main.py logs them as a manifest."""
        return list(self.protein_ids)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        protein_id, frame_key = self.items[index]
        entry = self.entries[protein_id]
        coords = self.store.read_frames(entry, [frame_key])[0]
        return _entry(protein_id, entry['seq'], coords, frame_key, self.category)

    def sampler(self, frames_per_protein=None, shuffle=True, seed=dataset_splits.SEED):
        """``frames_per_protein`` random frames of each protein per epoch (``None`` = all)."""
        return traj_frames.FramesPerProteinSampler(self.frame_counts, frames_per_protein, shuffle, seed)


class TrajectoryEnsembles(TrajectoryFrames):
    """All of one protein's frames per item: ``(protein_id, [entry, ...])``.
    `load_traj_data` does not use this class.
    """

    def __len__(self):
        return len(self.protein_ids)

    def __getitem__(self, index):
        protein_id = self.protein_ids[index]
        entry = self.entries[protein_id]
        frames = self.frames_of[protein_id]
        coords = self.store.read_frames(entry, frames)
        return protein_id, [_entry(protein_id, entry['seq'], c, f, self.category)
                            for f, c in zip(frames, coords)]


class TrajectoryWindows(TrajectoryFrames):
    """One 128-frame window per item: ``(protein_id, window_key, [entry, ...])``.
    The sheaf model scores the same windows, so the two predictions are comparable.
    """

    def __init__(self, index, mode):
        super().__init__(index, mode)
        self.items = [(protein_id, window_key)
                      for protein_id in self.protein_ids
                      for window_key in self.entries[protein_id]['windows']]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        protein_id, window_key = self.items[index]
        entry = self.entries[protein_id]
        frames = traj_frames.window_frame_keys(window_key)
        coords = self.store.read_frames(entry, frames)
        return protein_id, window_key, [_entry(protein_id, entry['seq'], c, f, self.category)
                                        for f, c in zip(frames, coords)]


class EnsembleFeaturizer:
    """Collate one `TrajectoryWindows` or `TrajectoryEnsembles` item into chunks of frames.
    A trajectory frame keeps every residue, so the per-chunk log-probs stay frame-major.
    """

    def __init__(self, chunk_size=None):
        self.chunk_size = chunk_size

    def __call__(self, batch):
        if len(batch) != 1:
            raise ValueError('EnsembleFeaturizer collates one protein at a time -- use batch_size=1')
        item = batch[0]
        if len(item) == 3:                      # TrajectoryWindows
            protein_id, window_key, entries = item
        else:                                   # TrajectoryEnsembles
            (protein_id, entries), window_key = item, None
        size = self.chunk_size or len(entries)
        return {
            'name': protein_id,
            'window': window_key,
            'frame_keys': [e['frame_key'] for e in entries],
            'num_frames': len(entries),
            'entries': entries,
            'chunks': [featurize_GTrans(entries[i:i + size]) for i in range(0, len(entries), size)],
            'target': torch.tensor([ALPHABET.index(a) for a in entries[0]['seq']], dtype=torch.long),
        }


def load_traj_data(data_name, batch_size, data_root='./', num_workers=8, frames_per_protein=None,
                   eval_chunk_size=None, seed=dataset_splits.SEED, **kwargs):
    """``(train_loader, valid_loader, test_loader)``. All three yield single-frame batches, so
    upstream's epoch loops run unchanged; main.py scores the windows on ``.ensembles``.
    """
    ds_names = {'ATLAS': 'atlas', 'MDCATH': 'mdcath'}
    if data_name not in ds_names:
        raise ValueError('unknown dataset {}'.format(data_name))
    index = _TrajectorySplits(path=data_root, ds_name=ds_names[data_name], **kwargs)

    train_set = TrajectoryFrames(index, 'train')
    train_loader = DataLoader_GTrans(
        train_set, batch_size=batch_size, num_workers=num_workers, collate_fn=featurize_GTrans,
        sampler=train_set.sampler(frames_per_protein, shuffle=True, seed=seed))

    eval_loaders = []
    for mode in ('valid', 'test'):
        loader = DataLoader_GTrans(TrajectoryFrames(index, mode, max_frames=1), batch_size=batch_size,
                                   shuffle=False, num_workers=num_workers, collate_fn=featurize_GTrans)
        loader.ensembles = TrajectoryWindows(index, mode)
        loader.ensemble_featurizer = EnsembleFeaturizer(eval_chunk_size)
        eval_loaders.append(loader)
    return (train_loader, *eval_loaders)
