import argparse
import json
import os
import os.path as osp
import shutil
import sys
import tempfile
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

HERE = osp.dirname(osp.abspath(__file__))
ADFLIP_ROOT = osp.join(HERE, 'ADFLIP')
if ADFLIP_ROOT not in sys.path:
    sys.path.insert(0, ADFLIP_ROOT)

try:
    import dataset_splits
    import stats_utils
except ImportError:
    for _up in ('.', '..', '../..', '../../..'):
        _cand = osp.join(HERE, _up, 'lib')
        if osp.isdir(_cand):
            sys.path.insert(0, osp.abspath(_cand))
            break
    import dataset_splits
    import stats_utils

import eval_pretrained  # noqa: E402  -- score_protein, load_flow_model, the 20-class mapping
import multi_state  # noqa: E402
import parse_h5  # noqa: E402

ALPHABET = eval_pretrained.ALPHABET
MASK_TOKEN = multi_state.MASK_TOKEN
DATA_NAMES = eval_pretrained.DATA_NAMES


def create_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ckpt', default=osp.join(ADFLIP_ROOT, 'results/weights/ADFLIP_v1.pt'),
                        help='Weights to start from')
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--res-dir', default='./results/train')
    parser.add_argument('--save-dir', default='./weights',
                        help='Trained weights land here as <run name>_<wandb run id>.pt')
    parser.add_argument('--keep-pdbs', default='', type=str,
                        help='Keep the per-state input PDBs under this directory (default: a '
                             'temporary directory, removed afterwards)')

    parser.add_argument('--data-name', default='MDCATH', choices=sorted(DATA_NAMES))
    parser.add_argument('--index-csv', default='', type=str)
    parser.add_argument('--traj-h5', default=None, type=str, required=True)
    parser.add_argument('--val-fold', default=dataset_splits.DEFAULT_VAL_FOLD, type=int)
    parser.add_argument('--test-fold', default=dataset_splits.DEFAULT_TEST_FOLD, type=int)
    parser.add_argument('--max-length', default=dataset_splits.MAX_LENGTH, type=int)
    parser.add_argument('--limit-proteins', default=0, type=int,
                        help='Use only the first N proteins of each split (0 = all)')

    # how the states come out of a trajectory
    parser.add_argument('--n-states', default=4, type=int,
                        help='Frames drawn per trajectory. The denoiser runs once per state per '
                             'flow step, so cost is linear in this')
    parser.add_argument('--state-sampling', default='tm', choices=parse_h5.SAMPLING_MODES,
                        help="How to draw them: 'uniform' evenly spaced, 'random' a fresh draw "
                             "per epoch, 'tm' the most dissimilar set by TM score "
                             "(DynamicMPNN's rule)")
    parser.add_argument('--tm-cache-dir', default='./tm_cache', type=str,
                        help="Where --state-sampling tm keeps its per-window TM matrices")

    # optimisation
    parser.add_argument('--epochs', default=200, type=int)
    parser.add_argument('--effective-batch-size', default=8, type=int,
                        help='Windows per optimizer step. ADFLIP takes one window at a time, so '
                             'this is reached by accumulating gradients')
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--early-stopping-patience', default=10, type=int,
                        help='Stop after this many epochs with no better val top-1; 0 disables it')
    parser.add_argument('--max-hours', default=None, type=float,
                        help='Wall-clock budget from process start; test is still scored')
    parser.add_argument('--seed', default=dataset_splits.SEED, type=int)
    parser.add_argument('--train-mask-all', action='store_true',
                        help='Score the loss at every position instead of only the masked ones')

    # sampler, used for val and test -- test/design.py's defaults
    parser.add_argument('--num-step', default=8, type=int)
    parser.add_argument('--threshold', default=0.9, type=float)
    parser.add_argument('--temp', default=0.1, type=float)
    parser.add_argument('--noise', default=1.0, type=float)
    parser.add_argument('--no-argmax-final', dest='argmax_final', action='store_false')
    parser.add_argument('--verbose-sampling', action='store_true')
    parser.add_argument('--val-every', default=5, type=int,
                        help='Score val every N epochs. Sampling a window costs '
                             'num_step * n_states forward passes plus side-chain repacking')

    parser.add_argument('--wandb', default=1, type=int, help='Log to W&B (0 disables)')
    parser.add_argument('--wandb-key-file', default='./wandb_api.txt')
    parser.add_argument('--wandb-entity', default='jenslundsgaard7-uw-madison')
    parser.add_argument('--wandb-project', default='SheafProtein')
    parser.add_argument('--wandb-run-name', default='', type=str)
    return parser.parse_args()


def window_seed(seed, name):
    """A per-window seed that does not depend on split order, batch layout or worker.

    Mirrors comparisons/DynamicMPNN/train.py's `_protein_seed`, so the same idea names the same
    thing in both files.
    """
    return (int(seed) * 1_000_003 + zlib.crc32(name.encode())) % (2 ** 31)


def flow_training_loss(flow, pdb_paths, t, mask_all=False):
    """One training step's loss for a single window. Returns ``(loss, num_scored)``.

    NOT COPIED FROM UPSTREAM. Reconstructed from the two calls the sampler makes, so the
    training distribution matches what `multi_state.adaptive_sample_multi_state` sees at
    inference:

    1. Pick a time ``t`` in [0, 1]. Keep each native residue with probability ``t`` and replace
       the rest with ``<MASK>``. That is the masked discrete flow's forward corruption: at
       ``t = 0`` the whole sequence is masked, at ``t = 1`` none of it is.
    2. For every state, `flow.corrupt_data_by_sample` writes that partly-masked sequence into
       the state's structure (it also strips the side chains of the masked positions), and
       `flow.model` predicts a distribution over residue types.
    3. Average the per-state probabilities, exactly as Algorithm 1 does at sampling time, and
       take the negative log likelihood of the native residue at the masked positions.

    ``mask_all`` scores every position instead, which trains the model on positions whose answer
    it was already given.

    Side-chain repacking (`flow.sc_packing`) is not run here. The sampler repacks after every
    flow step, so a trained model still meets repacked side chains at inference that it never
    saw in training. Fixing that means running PIPPack inside the training loop, which costs one
    repack per state per step.
    """
    states, true_tokens, device = multi_state.prepare_states(flow, pdb_paths)
    num_residues = true_tokens.shape[0]

    keep = torch.rand(num_residues, device=device) < t
    corrupted = true_tokens.clone()
    corrupted[~keep] = MASK_TOKEN
    corrupted = corrupted.unsqueeze(0)

    probs = None
    for state in states:
        state['data'], noisy = flow.corrupt_data_by_sample(state['data'], t, corrupted)
        logits, _ = flow.model(noisy, torch.tensor([[t]], device=device))
        step = F.softmax(logits.view(1, num_residues, -1), dim=-1)
        probs = step if probs is None else probs + step
    probs = probs / len(states)

    scored = torch.ones_like(keep) if mask_all else ~keep
    if not bool(scored.any()):
        # Every position was kept, so there is nothing to predict. Caller skips the window.
        return None, 0

    log_probs = probs.view(num_residues, -1).clamp_min(torch.finfo(probs.dtype).tiny).log()
    loss = F.nll_loss(log_probs[scored], true_tokens[scored])
    return loss, int(scored.sum())


class EarlyStopping:
    """Early stopping on val top-1 recovery, with the best epoch's weights kept for test.

    Same protocol as DynamicMPNN, MapDiff and PiFold. ``patience`` 0 still selects the best
    epoch.
    """

    def __init__(self, patience=10):
        self.patience = patience
        self.best_top1, self.best_epoch, self.best_state = -float('inf'), None, None

    def update(self, model, top1, epoch):
        if not top1 > self.best_top1:  # also rejects NaN
            return False
        self.best_top1, self.best_epoch = top1, epoch
        self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print('>>> new best val top-1 recovery {:.4f} at epoch {}'.format(top1, epoch))
        return True

    def should_stop(self, epoch):
        if self.patience <= 0 or self.best_epoch is None:
            return False
        since_best = epoch - self.best_epoch
        if since_best < self.patience:
            return False
        print('>>> early stopping at epoch {}: val top-1 recovery has not improved in {} epochs '
              '(best {:.4f} at epoch {})'.format(epoch, since_best, self.best_top1,
                                                 self.best_epoch))
        return True

    def restore(self, model):
        if self.best_state is None:
            print('>>> no finite val top-1 recovery was recorded; testing the final weights')
            return
        model.load_state_dict(self.best_state)
        print('>>> restored the best val epoch ({}, top-1 {:.4f})'.format(
            self.best_epoch, self.best_top1))


def save_weights(flow, optimizer, config, save_path, epoch, step, args):
    """Write a checkpoint shaped like the released one (``config`` plus ``model``).

    Whether `test/design.py:load_flow_model` reads exactly these keys is unconfirmed here, so
    the full flow state dict is written under ``flow`` as well.
    """
    checkpoint = {
        'config': config,
        'model': flow.model.state_dict(),
        'flow': flow.state_dict(),
        'optimizer': optimizer.state_dict(),
        'epoch': epoch,
        'step': step,
        'args': vars(args),
    }
    torch.save(checkpoint, str(save_path) + '.tmp')
    os.replace(str(save_path) + '.tmp', save_path)


def draw_states(window_set, item, args, work_dir, rng=None):
    """``(window name, pdb paths)`` for one ``(protein id, window key)``."""
    protein_id, window_key = item
    paths, _positions = window_set.state_paths(
        protein_id, window_key, work_dir, args.n_states, mode=args.state_sampling,
        rng=rng, tm_cache_dir=args.tm_cache_dir)
    return parse_h5.window_id(protein_id, window_key), paths


def run_validation(flow, window_set, items, args, work_dir, epoch, run, num_params=0,
                   split_name='val'):
    """Score one held-out split and log the same metric keys as DynamicMPNN and the sheaf model.

    Every window is sampled with `eval_pretrained.score_protein`, so this is the same
    measurement eval_pretrained.py makes. The state draw is fixed by a per-window seed, so the
    input does not move between epochs.
    """
    flow.model.eval()
    metrics = stats_utils.ResidueMetrics(
        stats_utils.three_letter_codes(ALPHABET), val_name=split_name)
    per_protein, failures = [], {}

    for item in tqdm(items, desc='{} eval'.format(split_name)):
        name, paths = draw_states(
            window_set, item, args, work_dir,
            rng=np.random.default_rng(window_seed(args.seed, parse_h5.window_id(*item))))
        try:
            log_probs, targets, design = eval_pretrained.score_protein(flow, paths, args)
        except Exception as exc:  # noqa: BLE001 -- one bad window should not lose the epoch
            failures[name] = '{}: {}'.format(type(exc).__name__, exc)
            print('>>> {} failed: {}'.format(name, failures[name]), file=sys.stderr)
            continue

        nll = F.cross_entropy(log_probs, targets).item()
        sampled = torch.tensor([ALPHABET.index(c) if c in ALPHABET else -1 for c in design])
        metrics.add_protein(log_probs, targets, pdb_id=name, nll=nll, sequence=design)
        per_protein.append({
            'title': name,
            'length': int(targets.shape[0]),
            'n_states': len(paths),
            'perplexity': stats_utils.perplexity_from_nll(torch.tensor(nll)),
            'recovery_sampled': (sampled == targets).float().mean().item(),
            'recovery_top1': stats_utils.top_k_acc(log_probs, targets, 1),
            'recovery_top5': stats_utils.top_k_acc(log_probs, targets, 5),
            'recovery_top10': stats_utils.top_k_acc(log_probs, targets, 10),
            'design': design,
        })

    if not per_protein:
        raise RuntimeError('every {} window failed: {}'.format(split_name, failures))

    log_dict = metrics.to_log_dict(
        cm_title='{} Amino Acid Confusion Matrix'.format(split_name.capitalize()), epoch=epoch)
    if run:
        run.log(log_dict)
    print(metrics.summary_line(num_params))
    return log_dict, per_protein, failures


def resolve_paths(args, ds_name, origin):
    """Make every path argument absolute against the directory the user launched from.

    `main` chdirs into the checkout before sampling, because upstream reads
    ``PIPPack/model_weights/...`` and writes ``results/new_samples/`` relative to cwd.
    """
    for name in ('ckpt', 'traj_h5', 'index_csv', 'res_dir', 'save_dir', 'keep_pdbs',
                 'tm_cache_dir', 'wandb_key_file'):
        value = getattr(args, name)
        if value:
            setattr(args, name, osp.abspath(osp.join(origin, value)))
    if not args.index_csv:
        args.index_csv = osp.abspath(osp.join(origin, dataset_splits.default_index_csv(ds_name)))
    return args


def main():
    start_time = time.monotonic()
    args = create_parser()
    device = torch.device(args.device)
    ds_name = DATA_NAMES[args.data_name]

    origin = os.getcwd()
    args = resolve_paths(args, ds_name, origin)
    os.chdir(ADFLIP_ROOT)
    print('>>> working directory: {} (upstream resolves PIPPack weights relative to it)'.format(
        ADFLIP_ROOT))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ema_flow, config = eval_pretrained.load_flow_model(args.ckpt, device)
    flow = ema_flow.ema_model
    num_params = sum(p.numel() for p in flow.parameters() if p.requires_grad)
    print('>>> ADFLIP loaded: {} trainable parameters, sidechain packing {}'.format(
        num_params, 'on' if hasattr(flow, 'sc') else 'OFF'))
    if not hasattr(flow, 'sc'):
        raise RuntimeError(
            'the flow model was built without side-chain packing; the adaptive sampler needs it '
            'to build context for residues it has already chosen')

    train_ids, val_ids, test_ids = dataset_splits.get_splits(
        ds_name, index_csv=args.index_csv or None,
        val_fold=args.val_fold, test_fold=args.test_fold)
    if args.limit_proteins:
        train_ids = train_ids[:args.limit_proteins]
        val_ids = val_ids[:args.limit_proteins]
        test_ids = test_ids[:args.limit_proteins]

    window_set = parse_h5.WindowSet(
        args.traj_h5, ds_name, train_ids + val_ids + test_ids,
        max_length=args.max_length or None, limit_windows=args.limit_windows)
    train_items = window_set.windows_of(train_ids)
    val_items = window_set.windows_of(val_ids)
    test_items = window_set.windows_of(test_ids)
    print('>>> {}: {} train / {} val / {} test proteins, {} / {} / {} windows'.format(
        ds_name, len(train_ids), len(val_ids), len(test_ids),
        len(train_items), len(val_items), len(test_items)))
    if window_set.failures:
        print('>>> {} protein(s) have no usable trajectory: {}'.format(
            len(window_set.failures), window_set.failures))
    if not train_items:
        raise RuntimeError('no training window survived indexing')

    run = None
    if args.wandb:
        run = stats_utils.init_wandb(
            args.wandb_key_file, args.wandb_entity, args.wandb_project,
            args.wandb_run_name or 'Train_ADFLIP_{}_{}states_{}'.format(
                dataset_splits.dataset_tag(ds_name, args.traj_h5), args.n_states,
                args.state_sampling),
            config=dict(vars(args), params=num_params))
        run.summary['split_counts'] = {'train': len(train_items), 'val': len(val_items),
                                       'test': len(test_items)}
        run.summary['val_split_ids'] = [parse_h5.window_id(*i) for i in val_items]
        run.summary['test_split_ids'] = [parse_h5.window_id(*i) for i in test_items]
        run.log({'params': num_params})

    work_dir = args.keep_pdbs or tempfile.mkdtemp(prefix='adflip_train_')
    os.makedirs(work_dir, exist_ok=True)
    # Upstream writes its per-step repacked side chains under `results/new_samples/`; keep them
    # in the work dir so they are cleaned up with it.
    flow.sample_save_path = osp.join(work_dir, 'samples')
    os.makedirs(flow.sample_save_path, exist_ok=True)

    optimizer = torch.optim.Adam(flow.model.parameters(), lr=args.lr)
    stopper = EarlyStopping(args.early_stopping_patience)
    os.makedirs(args.save_dir, exist_ok=True)
    run_tag = run.id if run else 'local'
    save_path = osp.join(args.save_dir, 'adflip_{}.pt'.format(run_tag))
    best_path = osp.join(args.save_dir, 'adflip_{}_best.pt'.format(run_tag))

    accum = max(1, args.effective_batch_size)
    steps_per_epoch = -(-len(train_items) // accum)
    print('>>> {} windows per epoch, accumulated {} at a time -> {} optimizer steps'.format(
        len(train_items), accum, steps_per_epoch))
    if run:
        run.summary['steps_per_epoch'] = steps_per_epoch

    stopped_epoch = args.epochs - 1
    step = 0
    epoch_times = []
    deadline = start_time + args.max_hours * 3600 if args.max_hours else None
    metrics = None

    try:
        for epoch in range(args.epochs):
            epoch_start = time.monotonic()
            flow.model.train()
            rng = np.random.default_rng([args.seed, epoch])
            order = rng.permutation(len(train_items))

            total_loss, window_loss, scored_windows = 0.0, 0.0, 0
            optimizer.zero_grad()
            for position, index in enumerate(tqdm(order, desc='epoch {} train'.format(epoch))):
                item = train_items[int(index)]
                group_start = position - position % accum
                group_size = min(accum, len(order) - group_start)

                name, paths = draw_states(window_set, item, args, work_dir, rng=rng)
                t = float(rng.uniform())
                try:
                    loss, num_scored = flow_training_loss(
                        flow, paths, t, mask_all=args.train_mask_all)
                except Exception as exc:  # noqa: BLE001 -- skip the window, keep the epoch
                    print('>>> {} failed in training: {}: {}'.format(
                        name, type(exc).__name__, exc), file=sys.stderr)
                    loss, num_scored = None, 0
                if loss is not None:
                    (loss / group_size).backward()
                    total_loss += loss.item()
                    window_loss += loss.item() / group_size
                    scored_windows += 1

                if position - group_start + 1 == group_size:
                    optimizer.step()
                    optimizer.zero_grad()
                    step += 1
                    if run:
                        run.log({'train_loss': window_loss, 'epoch': epoch, 'step': step})
                    window_loss = 0.0

            if scored_windows:
                print('>>> epoch {}: train loss {:.4f} over {} windows'.format(
                    epoch, total_loss / scored_windows, scored_windows))

            metrics = None  # only this epoch's val result may move the early stopper
            if val_items and (epoch % args.val_every == 0 or epoch == args.epochs - 1):
                metrics, _rows, _failed = run_validation(
                    flow, window_set, val_items, args, work_dir, epoch, run,
                    num_params=num_params)
                print('Val Perplexity: {:.4f} \\pm {:.4f}'.format(
                    metrics['val_perp_mean'], metrics['val_perp_std']))
                print('Top-1 Recovery: {:.4f} \\pm {:.4f}'.format(
                    metrics['val_top1_acc_mean'], metrics['val_top1_acc_std']))
                print('Top-5 Recovery: {:.4f} \\pm {:.4f}'.format(
                    metrics['val_top5_acc_mean'], metrics['val_top5_acc_std']))
                print('Top-10 Recovery: {:.4f} \\pm {:.4f}'.format(
                    metrics['val_top10_acc_mean'], metrics['val_top10_acc_std']))

            epoch_times.append(time.monotonic() - epoch_start)
            if run:
                run.log({'epoch_time_s': epoch_times[-1], 'epoch': epoch})

            # Overwrite every epoch, so an evicted job still brings home its latest weights.
            save_weights(flow, optimizer, config, save_path, epoch, step, args)
            if metrics is not None and stopper.update(flow.model,
                                                      metrics['val_top1_acc_mean'], epoch):
                save_weights(flow, optimizer, config, best_path, epoch, step, args)
                if run:
                    run.log({'best_val_top1_acc_mean': stopper.best_top1,
                             'best_val_epoch': stopper.best_epoch, 'epoch': epoch})
            if stopper.should_stop(epoch):
                if run:
                    run.log({'early_stopped_epoch': epoch, 'epoch': epoch})
                stopped_epoch = epoch
                break
            if deadline is not None:
                now = time.monotonic()
                if now + (now - epoch_start) > deadline:
                    print('>>> stopping at epoch {}: another {:.1f}-min epoch would pass '
                          '--max-hours {}'.format(epoch, (now - epoch_start) / 60, args.max_hours))
                    if run:
                        run.log({'time_stopped_epoch': epoch, 'epoch': epoch})
                    stopped_epoch = epoch
                    break

        if run:
            run.summary.update({
                'best_val_top1_acc_mean': stopper.best_top1,
                'best_val_epoch': stopper.best_epoch,
                'stopped_epoch': stopped_epoch,
                'epoch_time_mean_s': float(np.mean(epoch_times)) if epoch_times else 0.0,
                'epoch_time_std_s': (float(np.std(epoch_times, ddof=1))
                                     if len(epoch_times) > 1 else 0.0)})

        # Score the test split once, with the best val epoch's weights.
        stopper.restore(flow.model)
        print('>>> scoring the held-out test split ({} windows)'.format(len(test_items)))
        test_metrics, test_rows, test_failures = run_validation(
            flow, window_set, test_items, args, work_dir, stopper.best_epoch, run,
            num_params=num_params, split_name='test')
        print('Test Perplexity: {:.4f} \\pm {:.4f}'.format(
            test_metrics['test_perp_mean'], test_metrics['test_perp_std']))
        print('Test Top-1 Recovery: {:.4f} \\pm {:.4f}'.format(
            test_metrics['test_top1_acc_mean'], test_metrics['test_top1_acc_std']))
        print('Test Top-5 Recovery: {:.4f} \\pm {:.4f}'.format(
            test_metrics['test_top5_acc_mean'], test_metrics['test_top5_acc_std']))
        print('Test Top-10 Recovery: {:.4f} \\pm {:.4f}'.format(
            test_metrics['test_top10_acc_mean'], test_metrics['test_top10_acc_std']))
    finally:
        window_set.close()
        if not args.keep_pdbs:
            shutil.rmtree(work_dir, ignore_errors=True)

    metric_keys = stats_utils.METRIC_KEYS + ('recovery_sampled',)
    summary = stats_utils.summarize_per_protein(test_rows, metric_keys)
    summary['n_windows'] = len(test_rows)

    os.makedirs(args.res_dir, exist_ok=True)
    with open(osp.join(args.res_dir, 'summary.json'), 'w') as handle:
        json.dump({'args': vars(args), 'summary': summary,
                   'failed': test_failures}, handle, indent=2)
    with open(osp.join(args.res_dir, 'per_window.json'), 'w') as handle:
        json.dump(test_rows, handle, indent=2)
    print(json.dumps(summary, indent=2))

    if run:
        run.summary.update({k: v for k, v in test_metrics.items() if isinstance(v, (int, float))})
        run.summary['failed_windows'] = test_failures
        stats_utils.log_per_protein_table(test_rows, metric_keys)
        run.finish()


if __name__ == '__main__':
    main()
