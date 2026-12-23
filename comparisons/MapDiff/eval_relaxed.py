"""Score a trained MapDiff checkpoint on a held-out split and log the metrics to Weights & Biases.
Needs MapDiff's full dependencies, DSSP included. See eval.sub / eval.sh to run this on CHTC.
"""
import argparse
import json
import os
import sys
import tempfile

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from tqdm import tqdm

from data.generate_graph_cath import pdb2graph, get_processed_graph
from dataloader.collator import CollatorDiff
from dataloader.traj_dataset import (EnsembleCollator, OnlineTrajEnsembles, OnlineTrajFrames, TrajEnsembles,
                                     average_frame_logits)
from dataloader.pyg_inspector_compat import patch_inspector_distribute
from dataloader.pyg_safe_globals import allow_pyg_data_pickles
from model.egnn_pytorch.egnn_net import EGNN_NET
from model.ipa.ipa_net import IPANetPredictor
from model.prior_diff import Prior_Diff
from utils import enable_dropout

# The job copies lib/*.py in flat next to this file; source-tree runs walk up to lib/ instead.
try:
    import dataset_splits
    import relaxed_pdb
    import stats_utils
    import traj_frames
except ImportError:
    for _up in ('.', '..', '../..', '../../..'):
        _cand = os.path.join(os.path.dirname(os.path.abspath(__file__)), _up, 'lib')
        if os.path.isdir(_cand):
            sys.path.insert(0, os.path.abspath(_cand))
            break
    import dataset_splits
    import relaxed_pdb
    import stats_utils
    import traj_frames

allow_pyg_data_pickles()
patch_inspector_distribute()

METRIC_KEYS = stats_utils.METRIC_KEYS

# MapDiff's 20-dim one-hot uses this exact order (data/generate_graph_cath.py).
AMINO_ACIDS = ['A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I',
               'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V']


def create_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run_dir', default='outputs/MapDiff_atlas_run',
                         help="Hydra output dir from train.py, used to default --checkpoint/--config")
    parser.add_argument('--checkpoint', default=None,
                         help="Path to the trained checkpoint .pt (default: newest *_best_*.pt under "
                              "<run_dir>/model/)")
    parser.add_argument('--config', default=None,
                         help="Path to the run's resolved Hydra config.yaml (default: <run_dir>/configs/config.yaml)")
    parser.add_argument('--ds-name', default='atlas', choices=dataset_splits.DATASETS,
                         help="Which shared dataset's held-out split to evaluate on")
    parser.add_argument('--split', default='test', choices=('test', 'val'),
                         help="Which held-out split to score.")
    parser.add_argument('--index-csv', default=None,
                         help="Split index csv (default: the dataset's standard file name)")
    parser.add_argument('--traj-h5', default=None,
                         help="Trajectory store to read (default: the dataset's standard file name).")
    parser.add_argument('--pdb-cache', default='./pdb_cache', help="Where downloaded RCSB entries are cached")
    parser.add_argument('--structure-source', default='relaxed', choices=('relaxed', 'frame', 'traj'),
                         help="Where coordinates come from: the deposited RCSB entry ('relaxed'), "
                              "one MD frame ('frame'), or 128-frame MD windows ('traj'). Match the "
                              "checkpoint.")
    parser.add_argument('--graph-root', default=None,
                         help="--structure-source traj only: read saved graphs from here, and "
                              "featurize any missing frame into it first.")
    parser.add_argument('--frame-stride', type=int, default=1,
                         help="--structure-source traj only: rejected, because a window needs every frame.")
    parser.add_argument('--max-frames', type=int, default=None,
                         help="--structure-source traj only: rejected, because a window needs every frame.")
    parser.add_argument('--frame-chunk', type=int, default=8,
                         help="--structure-source traj only: frames per forward pass.")
    parser.add_argument('--featurize-workers', type=int, default=8,
                         help="--structure-source traj only: how many featurizing workers to start.")
    parser.add_argument('--frame-seed', type=int, default=dataset_splits.SEED,
                         help="--structure-source frame only: seeds the frame draw, so use the seed "
                              "training used.")
    parser.add_argument('--frame-index', type=int, default=None,
                         help="--structure-source frame only: score this frame index for every protein.")
    parser.add_argument('--val-fold', type=int, default=dataset_splits.DEFAULT_VAL_FOLD,
                         help="ATLAS only: cross_val fold used as the validation split")
    parser.add_argument('--test-fold', type=int, default=dataset_splits.DEFAULT_TEST_FOLD,
                         help="ATLAS only: cross_val fold held out as the test split")
    parser.add_argument('--max_length', default=dataset_splits.MAX_LENGTH, type=int,
                         help="Skip proteins longer than this many residues, the cutoff every model "
                              "trains under. Pass 0 to disable.")
    parser.add_argument('--ensemble_num', default=None, type=int,
                         help="How many MC-dropout DDIM samples to average, overriding the config.")
    parser.add_argument('--ddim_steps', default=None, type=int, help="Override cfg.diffusion.ddim_steps")
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--wandb_key_file', default='./wandb_api.txt')
    parser.add_argument('--wandb_entity', default='jenslundsgaard7-uw-madison')
    parser.add_argument('--wandb_project', default='SheafProtein')
    parser.add_argument('--wandb_run_name', default=None)
    return parser.parse_args()


def find_checkpoint(run_dir):
    model_dir = os.path.join(run_dir, 'model')
    candidates = sorted(f for f in os.listdir(model_dir) if f.endswith('.pt'))
    if not candidates:
        raise FileNotFoundError(f"No checkpoint .pt files found under {model_dir}")
    best = [f for f in candidates if '_best_' in f]
    chosen = best[-1] if best else candidates[-1]
    return os.path.join(model_dir, chosen)


def load_split_entries(ds_name, index_csv, traj_h5, pdb_cache, val_fold, test_fold, max_length,
                        split='test', structure_source='relaxed', frame_seed=dataset_splits.SEED,
                        frame_index=None):
    """Featurize every protein in the split from its chosen structure source.
    The source must match what the checkpoint trained on, or the score measures domain shift."""
    _, val_ids, test_ids = dataset_splits.get_splits(
        ds_name, index_csv, val_fold=val_fold, test_fold=test_fold)
    split_ids = test_ids if split == 'test' else val_ids
    traj_h5 = dataset_splits.default_h5(ds_name) if traj_h5 is None else traj_h5

    if structure_source == 'frame':
        if not traj_h5:
            raise SystemExit('--structure-source frame needs --traj-h5')
        records, failures = traj_frames.load_frame_structures(
            split_ids, traj_h5, seed=frame_seed, frame_index=frame_index)
        if failures:
            print(f'{len(failures)}/{len(split_ids)} {split} proteins had no usable trajectory frame')
    else:
        reference_seqs = relaxed_pdb.reference_seqs_from_h5(traj_h5, split_ids) if traj_h5 else {}
        records, failures = relaxed_pdb.load_relaxed_structures(
            split_ids, cache_dir=pdb_cache, reference_seqs=reference_seqs)
        if failures:
            print(f'{len(failures)}/{len(split_ids)} {split} proteins had no usable deposited structure')

    entries = []
    for protein_id in tqdm(split_ids, desc=f'featurizing {ds_name} {split} proteins'):
        record = records.get(protein_id)
        if record is None:
            continue

        tmp_fd, tmp_path = tempfile.mkstemp(suffix='.pdb')
        os.close(tmp_fd)
        try:
            relaxed_pdb.write_record_pdb(record, tmp_path)
            graph = get_processed_graph(pdb2graph(tmp_path))
        except Exception as exc:
            print(f'skip {protein_id}: {exc}')
            continue
        finally:
            os.remove(tmp_path)

        if graph is None:
            continue
        if max_length and graph.x.shape[0] > max_length:
            continue
        entries.append({'title': protein_id, 'graph': graph})
    return entries


def load_traj_ensembles(args, split):
    """The scored split's 128-frame windows, featurized on the fly or read from saved graphs."""
    _, val_ids, test_ids = dataset_splits.get_splits(
        args.ds_name, args.index_csv, val_fold=args.val_fold, test_fold=args.test_fold)
    split_ids = test_ids if split == 'test' else val_ids
    traj_h5 = args.traj_h5 or dataset_splits.default_h5(args.ds_name)
    if args.max_frames is not None or args.frame_stride != 1:
        raise ValueError('--structure-source traj scores the sheaf model\'s 128-frame windows, '
                         'which need every frame: drop --max-frames and --frame-stride')
    if args.graph_root is None:
        frames = OnlineTrajFrames(traj_h5, split_ids, args.ds_name, max_length=args.max_length or None,
                                  fallback=False, windows=True)
        return OnlineTrajEnsembles(frames, args.frame_chunk, args.featurize_workers)

    from data import graphs_from_traj
    split_dir_name = 'test' if split == 'test' else 'validation'
    split_dir = os.path.join(args.graph_root, split_dir_name)

    store = traj_frames.TrajectoryStore(traj_h5)
    entries, failures = store.index(split_ids, args.ds_name, max_length=args.max_length or None)
    store.close()
    if failures:
        print(f'{len(failures)}/{len(split_ids)} {split} proteins had no usable trajectory: {failures}')
    # This resumes: it skips frames that are already featurized.
    graphs_from_traj.process_split(entries, split_dir_name, split_dir, args.featurize_workers, traj_h5)

    return TrajEnsembles(split_dir, [p for p in split_ids if p in entries],
                         max_length=args.max_length or None, windows=True)


@torch.no_grad()
def mc_logits(model, g_batch, ipa_batch, ensemble_num, ddim_steps, device):
    g_batch, ipa_batch = g_batch.to(device), ipa_batch.to(device)
    samples = [model.mc_ddim_sample(g_batch, ipa_batch, diverse=True, step=ddim_steps)[0]
               for _ in range(ensemble_num)]
    return torch.stack(samples).mean(dim=0).cpu()


def protein_metrics(title, mean_logits, target):
    target_onehot = F.one_hot(target, num_classes=mean_logits.shape[1]).float()
    return {
        'title': title,
        'length': target.shape[0],
        'design': ''.join(AMINO_ACIDS[i.item()] for i in mean_logits.argmax(dim=1)),
        'perplexity': stats_utils.perplexity_from_nll(F.cross_entropy(mean_logits, target_onehot, reduction='mean')),
        'recovery_top1': stats_utils.top_k_acc(mean_logits, target, 1),
        'recovery_top5': stats_utils.top_k_acc(mean_logits, target, 5),
        'recovery_top10': stats_utils.top_k_acc(mean_logits, target, 10),
    }


@torch.no_grad()
def evaluate_traj(model, ensembles, frame_chunk, ensemble_num, ddim_steps, device):
    """Per window: MC-sample mean on every frame, then the mean across the window's frames."""
    per_protein = []
    if isinstance(ensembles, OnlineTrajEnsembles):
        loader = ensembles  # this already yields items and featurizes in its own workers
    else:
        loader = torch.utils.data.DataLoader(ensembles, batch_size=1, shuffle=False, num_workers=4,
                                             collate_fn=EnsembleCollator(chunk_size=frame_chunk))
    for item in tqdm(loader, desc='evaluating held-out split (frame-averaged)'):
        # Consume every chunk first: num_frames and target fill in as the chunks arrive.
        frame_logits = [mc_logits(model, g, ipa, ensemble_num, ddim_steps, device) for g, ipa in item['chunks']]
        if not frame_logits:
            print(f"{item['name']}: no frame could be featurized, skipping")
            continue
        mean_logits = average_frame_logits(torch.cat(frame_logits), item['num_frames'])
        record = protein_metrics(item['name'], mean_logits, item['target'])
        record['num_frames'] = item['num_frames']
        per_protein.append(record)
    return per_protein


@torch.no_grad()
def evaluate(model, entries, collator, ensemble_num, ddim_steps, device):
    per_protein = []
    for entry in tqdm(entries, desc='evaluating held-out split'):
        g_batch, ipa_batch = collator([entry['graph']])
        g_batch, ipa_batch = g_batch.to(device), ipa_batch.to(device)

        ens_logits = []
        for _ in range(ensemble_num):
            logits, _ = model.mc_ddim_sample(g_batch, ipa_batch, diverse=True, step=ddim_steps)
            ens_logits.append(logits)
        mean_logits = torch.stack(ens_logits).mean(dim=0).cpu()

        target_onehot = g_batch.x.cpu()
        target = target_onehot.argmax(dim=1)

        pred_seq = ''.join(AMINO_ACIDS[i.item()] for i in mean_logits.argmax(dim=1))

        per_protein.append({
            'title': entry['title'],
            'length': target.shape[0],
            'design': pred_seq,
            'perplexity': stats_utils.perplexity_from_nll(F.cross_entropy(mean_logits, target_onehot, reduction='mean')),
            'recovery_top1': stats_utils.top_k_acc(mean_logits, target, 1),
            'recovery_top5': stats_utils.top_k_acc(mean_logits, target, 5),
            'recovery_top10': stats_utils.top_k_acc(mean_logits, target, 10),
        })
    return per_protein


def main():
    args = create_parser()

    checkpoint_path = args.checkpoint or find_checkpoint(args.run_dir)
    config_path = args.config or os.path.join(args.run_dir, 'configs', 'config.yaml')

    cfg = OmegaConf.load(config_path)
    device = torch.device(args.device)

    egnn = EGNN_NET(input_feat_dim=cfg.model.input_feat_dim, hidden_channels=cfg.model.hidden_dim,
                     edge_attr_dim=cfg.model.edge_attr_dim, dropout=cfg.model.drop_out, n_layers=cfg.model.depth,
                     update_edge=cfg.model.update_edge, norm_coors=cfg.model.norm_coors,
                     update_coors=cfg.model.update_coors, update_global=cfg.model.update_global,
                     embedding=cfg.model.embedding, embedding_dim=cfg.model.embedding_dim,
                     norm_feat=cfg.model.norm_feat, embed_ss=cfg.model.embed_ss)
    ipa = IPANetPredictor(dropout=cfg.model.ipa_drop_out, max_length=cfg.model.get('ipa_pe_max_len', 1200))
    model = Prior_Diff(egnn, ipa, timesteps=cfg.diffusion.timesteps, objective=cfg.diffusion.objective,
                        noise_type=cfg.diffusion.noise_type, sample_method=cfg.diffusion.sample_method,
                        min_mask_ratio=cfg.mask_prior.min_mask_ratio, dev_mask_ratio=cfg.mask_prior.dev_mask_ratio,
                        marginal_dist_path=cfg.dataset.marginal_train_dir).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model'], strict=True)
    model.eval()
    # mc_ddim_sample needs dropout active in eval mode, like trainer.py's test() does.
    enable_dropout(model)

    ensemble_num = args.ensemble_num or cfg.diffusion.ensemble_num
    ddim_steps = args.ddim_steps or cfg.diffusion.ddim_steps

    if args.structure_source == 'traj':
        entries = load_traj_ensembles(args, args.split)
    else:
        entries = load_split_entries(args.ds_name, args.index_csv, args.traj_h5, args.pdb_cache,
                                      args.val_fold, args.test_fold, args.max_length, split=args.split,
                                      structure_source=args.structure_source,
                                      frame_seed=args.frame_seed, frame_index=args.frame_index)
    if len(entries) == 0:
        raise RuntimeError("No usable {} proteins found for dataset {}".format(args.split, args.ds_name))
    print("Loaded {} {} {} proteins".format(len(entries), args.ds_name, args.split))

    if args.structure_source == 'traj':
        per_protein = evaluate_traj(model, entries, args.frame_chunk, ensemble_num, ddim_steps, device)
    else:
        per_protein = evaluate(model, entries, CollatorDiff(), ensemble_num, ddim_steps, device)
    # ddof=1 gives the sample standard deviation, as this script always reported.
    summary = stats_utils.summarize_per_protein(per_protein, METRIC_KEYS, ddof=1)

    print(json.dumps(summary, indent=2))

    run = stats_utils.init_wandb(
        args.wandb_key_file, args.wandb_entity, args.wandb_project,
        args.wandb_run_name or 'Eval_MapDiff_{}_{}'.format(
            dataset_splits.dataset_tag(args.ds_name, args.traj_h5), args.structure_source),
        config={
            'checkpoint': checkpoint_path,
            'config_path': config_path,
            'ds_name': args.ds_name,
            'index_csv': args.index_csv or dataset_splits.default_index_csv(args.ds_name),
            'split': args.split,
            'val_fold': args.val_fold,
            'test_fold': args.test_fold,
            'max_length': args.max_length,
            'ensemble_num': ensemble_num,
            'ddim_steps': ddim_steps,
            'n_eval_proteins': len(entries),
            'structure_source': args.structure_source,
            'max_frames': args.max_frames if args.structure_source == 'traj' else None,
        },
    )
    run.log(summary)
    stats_utils.log_per_protein_table(per_protein, METRIC_KEYS)
    # The designs go in the same table trainer.py logs, with columns pdb and seq.
    import wandb
    run.log({'pred_seqs' if args.split == 'val' else '{}_pred_seqs'.format(args.split): wandb.Table(
        columns=['pdb', 'seq'], data=[[p['title'], p['design']] for p in per_protein])})
    run.finish()


if __name__ == '__main__':
    main()
