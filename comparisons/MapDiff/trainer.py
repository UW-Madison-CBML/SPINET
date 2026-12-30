import copy
import datetime
import os
import random
import sys
import time

import numpy as np
import torch
from omegaconf import OmegaConf
from pathlib import Path
from prettytable import PrettyTable
from sklearn.metrics import f1_score
from tqdm import tqdm

from evaluator import Evaluator
from utils import inf_iterator, enable_dropout, cal_stats_metric

from dataloader.traj_dataset import average_frame_logits

try:
    from stats_utils import ResidueMetrics, three_letter_codes
except ImportError:
    import sys
    for _up in ('.', '..', '../..', '../../..'):
        _cand = os.path.join(os.path.dirname(os.path.abspath(__file__)), _up, 'lib')
        if os.path.isdir(_cand):
            sys.path.insert(0, os.path.abspath(_cand))
            break
    from stats_utils import ResidueMetrics, three_letter_codes

AMINO_ACIDS = ['A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I',
               'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V']

class MapDiffTrainer:
    def __init__(
            self,
            config,
            prior_model,
            prior_optimizer,
            mask_train_dataloader,
            diffusion_model,
            optimizer,
            train_dataloader,
            val_dataloader,
            test_dataloader,
            device,
            output_dir,
            wandb_run,
            prior_scheduler=None,
            scheduler=None,
            train_batch_size=512,
            train_num_steps=200000,
            save_and_sample_every=100,
            num_samples=25,
            ensemble_num=50,
            val_ensemble_num=None,
            ddim_steps=50,
            sample_method='ddim',
            early_stopping_patience_vals=None,
            early_stopping_min_delta=0.0,
    ):
        self.config = config
        self.device = device
        self.output_dir = output_dir
        self.wandb_run = wandb_run
        self.evaluator = Evaluator()

        Path(self.output_dir + '/model/').mkdir(parents=True, exist_ok=True)

        # mask-prior IPA diffusion
        self.prior_model = prior_model.to(self.device)
        self.prior_optimizer = prior_optimizer
        self.prior_scheduler = prior_scheduler
        self.mask_train_dataloader = mask_train_dataloader
        self.prior_epoch = 0
        self.prior_step = 0
        self.prior_train_table = PrettyTable(["# Epoch", "# Step", "Train_loss"])

        # denoising diffusion training
        self.model = diffusion_model.to(self.device)
        self.num_samples = num_samples
        self.ensemble_num = ensemble_num
        # Validation only ranks checkpoints, so it can average far fewer MC-dropout samples than
        # the final test pass: `_eval_batches` already averages each window's 128 frames
        # (`average_frame_logits`), which supplies most of the variance reduction on its own.
        # None keeps the test-time `ensemble_num` for validation too (upstream's behaviour).
        self.val_ensemble_num = val_ensemble_num or ensemble_num
        self.ddim_steps = ddim_steps
        self.save_and_sample_every = save_and_sample_every
        self.batch_size = train_batch_size
        self.train_num_steps = train_num_steps
        self.sample_method = sample_method

        self.train_dataloader = train_dataloader
        self.iter_one_epoch = len(train_dataloader)
        self.train_iterator = inf_iterator(train_dataloader)
        self.val_dataloader = val_dataloader
        self.test_dataloader = test_dataloader

        self.optimizer = optimizer
        self.scheduler = scheduler
        self.best_val_step = 0
        self.best_val_epoch = 0
        self.step = 0
        self.epoch = 0
        # `best_val_top1` selects; `best_val_recovery` and `best_val_perplexity` just record
        # the median recovery and mean perplexity at that epoch.
        self.best_val_recovery, self.best_val_perplexity = 0, float('inf')
        self.best_val_top1 = 0.0
        self.best_model = None
        # Patience is counted in *validations*, not epochs: validation only runs every
        # `save_and_sample_every` epochs, so an epoch-based patience below that cadence could
        # never fire, and one just above it fired after an unpredictable number of actual
        # measurements. 1 stops at the first validation that does not improve on the best.
        # `None` disables it; the best val epoch is still what test scores.
        # A higher top-1 is better, so `early_stopping_min_delta` is the increase a new best needs.
        self.early_stopping_patience_vals = early_stopping_patience_vals
        self.early_stopping_min_delta = early_stopping_min_delta
        # Validations run since the last improvement; checkpointed so a resume does not forget
        # that the previous validation already failed to improve.
        self.vals_since_best = 0

        self.train_table = PrettyTable(["# Epoch", "# Step", "Train_loss"])
        self.val_table = PrettyTable(["# Epoch", "# Step", "Recovery", "Perplexity"])
        self.test_table = PrettyTable(["# Epoch", "# Step", "Recovery", "Perplexity"])

        # Only used to head the LaTeX summary row `ResidueMetrics.summary_line` prints, the
        # same one scripts/train_residue_classifier.py's `run_val` ends with.
        self.num_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        # self-checkpoint for htcondor
        self.checkpoint_dir = os.environ.get('MAPDIFF_CKPT_DIR', './outputs/checkpoint')
        self.checkpoint_path = os.path.join(self.checkpoint_dir, 'resume.pt')
        self.checkpoint_every_epochs = int(os.environ.get('MAPDIFF_CKPT_EVERY_EPOCHS', '1'))
        _budget = os.environ.get('MAPDIFF_WALL_BUDGET_S', '').strip()
        self.wall_budget_s = float(_budget) if _budget else None
        self.checkpoint_exit_code = int(os.environ.get('MAPDIFF_CKPT_EXIT_CODE', '85'))
        self._wall_start = time.monotonic()
        Path(self.checkpoint_dir).mkdir(parents=True, exist_ok=True)

        self.resumed_stage = self.load_checkpoint()

    @staticmethod
    def _batch_names(g_batch):
        """Per-graph protein ids for a collated `Batch`, in graph order.

        `dataloader.large_dataset.Cath` attaches `name` to every graph, so
        `Batch.from_data_list` hands it back as a list -- but a batch of one collapses to a
        bare string, and graphs featurized before `name` existed have none at all. Normalise
        both here so the `pred_seqs` table always has a label per design.
        """
        names = getattr(g_batch, 'name', None)
        num_graphs = int(g_batch.batch.max().item()) + 1
        if names is None:
            return ['unknown'] * num_graphs
        if isinstance(names, str):
            names = [names]
        return list(names)

    def _mc_logits(self, model, g_batch, ipa_batch, ensemble_num=None):
        """Mean over `ensemble_num` MC-dropout DDIM samples, on CPU (node-major rows).

        `ensemble_num` defaults to the test-time `self.ensemble_num`; `_run_validation` passes
        the cheaper `self.val_ensemble_num`.
        """
        ensemble_num = self.ensemble_num if ensemble_num is None else ensemble_num
        g_batch = g_batch.to(self.device)
        ipa_batch = ipa_batch.to(self.device) if ipa_batch is not None else None
        ens_logits = []
        if self.sample_method == 'ddim':
            for _ in range(ensemble_num):
                logits, _ = model.mc_ddim_sample(g_batch, ipa_batch, diverse=True, step=self.ddim_steps)
                ens_logits.append(logits)
        return torch.stack(ens_logits).mean(dim=0).cpu()

    def _eval_batches(self, loader, model, desc, ensemble_num=None, on_batch=None):
        """Yield ``(logits, seq_onehot, batch_idx, names)`` per eval batch, all on CPU.

        A plain loader yields ``(g_batch, ipa_batch)`` (one structure per protein). A
        frame-ensemble loader (dataloader/traj_dataset.TrajEnsembles + EnsembleCollator, used
        when ``dataset.all_frames``) yields one protein's frames per step; its logits are the
        MC-sample mean on every frame, then averaged across frames -- so the metrics below
        score one frame-averaged prediction per protein either way.
        """
        for batch in tqdm(loader, desc=desc, leave=False):
            if on_batch is not None:
                on_batch()
            if isinstance(batch, dict):
                # Consume every chunk before reading num_frames/target: OnlineTrajEnsembles fills
                # them in as its frames are featurized.
                frame_logits = [self._mc_logits(model, g, ipa, ensemble_num)
                                for g, ipa in batch['chunks']]
                if not frame_logits:
                    print(f"{batch['name']}: no frame could be featurized, skipping")
                    continue
                logits = average_frame_logits(torch.cat(frame_logits), batch['num_frames'])
                seq = torch.nn.functional.one_hot(batch['target'], num_classes=logits.shape[1]).float()
                yield logits, seq, np.zeros(seq.shape[0], dtype=np.int64), [batch['name']]
            else:
                g_batch, ipa_batch = batch
                logits = self._mc_logits(model, g_batch, ipa_batch, ensemble_num)
                yield logits, g_batch.x.cpu(), g_batch.batch.cpu().numpy(), self._batch_names(g_batch)

    def _prior_train_epoch(self):
        self.prior_model.train()
        self.prior_epoch += 1
        all_logits, all_labels, all_index = [], [], []
        loss_fn = torch.nn.CrossEntropyLoss(reduction='none')

        for idx, data in enumerate(tqdm(self.mask_train_dataloader, desc=f"[Pretrain] Epoch {self.prior_epoch}")):
            x, x_pos, x_pad, x_mask, aa_label = (t.to(self.device) for t in data)
            logits = self.prior_model(x, x_pos, x_mask, x_pad)
            loss = loss_fn(logits[x_mask >= 1], aa_label[x_mask >= 1]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.prior_model.parameters(), self.config.mask_train.clip_grad_norm)

            self.prior_optimizer.step()
            if self.prior_scheduler:
                self.prior_scheduler.step()
            self.prior_optimizer.zero_grad()
            self.prior_step += 1

            all_logits.append(logits.view(-1, 20).detach().cpu())
            all_labels.append(aa_label.view(-1).detach().cpu())
            all_index.append(x_mask.view(-1).detach().cpu())

            if self.wandb_run and idx % 10 == 0:
                self.wandb_run.log({'pretrain_loss': loss.item(), 'pretrain_step': self.prior_step,
                                     'pretrain_epoch': self.prior_epoch})

        all_logits = torch.cat(all_logits, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        all_index = torch.cat(all_index, dim=0)
        return self._prior_log_metrics(all_labels, all_logits, all_index, loss_fn)

    def _prior_log_metrics(self, sl_labels, sl_predictions, sl_index, loss_fn):
        all_loss = loss_fn(sl_predictions[sl_index >= 1], sl_labels[sl_index >= 1]).mean()
        mask_loss = loss_fn(sl_predictions[sl_index == 1], sl_labels[sl_index == 1]).mean()
        replace_loss = loss_fn(sl_predictions[sl_index == 2], sl_labels[sl_index == 2]).mean()
        keep_loss = loss_fn(sl_predictions[sl_index == 3], sl_labels[sl_index == 3]).mean()

        pred_labels = np.argmax(sl_predictions.numpy(), axis=-1)
        labels = sl_labels.numpy()
        index = sl_index.numpy()

        metrics = {}
        for name, mask_val in (('mask', 1), ('replace', 2), ('keep', 3)):
            metrics[f'macro_{name}_f1'] = f1_score(labels[index == mask_val], pred_labels[index == mask_val],
                                                    average='macro')
            metrics[f'micro_{name}_f1'] = f1_score(labels[index == mask_val], pred_labels[index == mask_val],
                                                    average='micro')

        print(f"[Pretrain] Epoch {self.prior_epoch}: all_loss={all_loss.item():.4f} mask_loss={mask_loss.item():.4f} "
              f"replace_loss={replace_loss.item():.4f} keep_loss={keep_loss.item():.4f}")
        return all_loss, metrics

    # ---- self-checkpoint / resume ------------------------------------------------------

    def _checkpoint_state(self, stage):
        """Everything needed to carry on from the top of the next epoch.

        The dataloader iterator position is deliberately not saved -- `inf_iterator` reshuffles
        anyway, and for `dataset.all_frames=true` each epoch draws a fresh set of frames, so
        resuming mid-epoch would buy nothing.
        """
        return {
            'stage': stage,
            'prior_epoch': self.prior_epoch,
            'prior_step': self.prior_step,
            'prior_model': self.prior_model.state_dict(),
            'prior_opt': self.prior_optimizer.state_dict(),
            'prior_sched': self.prior_scheduler.state_dict() if self.prior_scheduler else None,
            'epoch': self.epoch,
            'step': self.step,
            'model': self.model.state_dict(),
            'opt': self.optimizer.state_dict(),
            'sched': self.scheduler.state_dict() if self.scheduler else None,
            'best_model': self.best_model.state_dict() if self.best_model is not None else None,
            'best_val_step': self.best_val_step,
            'best_val_epoch': self.best_val_epoch,
            'best_val_recovery': self.best_val_recovery,
            'best_val_perplexity': self.best_val_perplexity,
            'vals_since_best': self.vals_since_best,
            'best_val_top1': self.best_val_top1,
            'rng': {
                'python': random.getstate(),
                'numpy': np.random.get_state(),
                'torch': torch.get_rng_state(),
                'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        }

    def _save_checkpoint(self, stage):
        """Write the resume checkpoint atomically: an eviction part-way through the write must
        not leave a truncated file that the next attempt would then refuse to load."""
        tmp = self.checkpoint_path + '.tmp'
        torch.save(self._checkpoint_state(stage), tmp)
        os.replace(tmp, self.checkpoint_path)
        print(f'>>> checkpoint written (stage={stage} prior_epoch={self.prior_epoch} '
              f'epoch={self.epoch} step={self.step})', flush=True)

    def _resume_candidates(self):
        """Every place a checkpoint from an earlier attempt might have landed.

        The ordinary `checkpoint_exit_code` restart reuses the same sandbox on the same machine,
        so the checkpoint is still exactly where we wrote it. An *eviction* is different: Condor
        copies the former output sandbox into a fresh scratch dir, and it names transferred
        directories "using only the base name" -- so `MapDiff/outputs` can come back as
        `outputs/`, one level above the `MapDiff/` that train.sh cd's into. The HTCondor manual
        does not state the restore layout for the checkpoint path either way, so probe the
        plausible spots instead of silently restarting training from zero.
        """
        cands = [self.checkpoint_path, os.path.join('..', 'outputs', 'checkpoint', 'resume.pt')]
        scratch = os.environ.get('_CONDOR_SCRATCH_DIR', '')
        if scratch:
            cands += [os.path.join(scratch, 'outputs', 'checkpoint', 'resume.pt'),
                      os.path.join(scratch, 'MapDiff', 'outputs', 'checkpoint', 'resume.pt')]
        # Preserve order, drop duplicates.
        seen, out = set(), []
        for c in cands:
            key = os.path.normpath(os.path.abspath(c))
            if key not in seen:
                seen.add(key)
                out.append(c)
        return out

    def load_checkpoint(self):
        """Restore the checkpoint left by an earlier attempt, if there is one.

        Returns the stage it stopped in ('prior' or 'diffusion'), else None.
        """
        found = next((c for c in self._resume_candidates() if os.path.exists(c)), None)
        if found is None:
            print('>>> no resume checkpoint found in '
                  f'{self._resume_candidates()}; starting from scratch', flush=True)
            return None
        # Read from wherever it was found, but leave `self.checkpoint_path` alone: later writes
        # must go to the canonical location inside the tree train.sub transfers, even when we
        # resumed from a flattened copy somewhere else.
        # map_location='cpu' keeps the RNG tensors on CPU, where `set_rng_state` wants them;
        # `load_state_dict` copies into the already-placed module params regardless.
        ckpt = torch.load(found, map_location='cpu', weights_only=False)

        self.prior_epoch = ckpt['prior_epoch']
        self.prior_step = ckpt['prior_step']
        self.prior_model.load_state_dict(ckpt['prior_model'])
        self.prior_optimizer.load_state_dict(ckpt['prior_opt'])
        if self.prior_scheduler and ckpt.get('prior_sched'):
            self.prior_scheduler.load_state_dict(ckpt['prior_sched'])

        self.epoch = ckpt['epoch']
        self.step = ckpt['step']
        self.model.load_state_dict(ckpt['model'])
        self.optimizer.load_state_dict(ckpt['opt'])
        if self.scheduler and ckpt.get('sched'):
            self.scheduler.load_state_dict(ckpt['sched'])

        if ckpt.get('best_model') is not None:
            self.best_model = copy.deepcopy(self.model)
            self.best_model.load_state_dict(ckpt['best_model'])
        self.best_val_step = ckpt['best_val_step']
        self.best_val_epoch = ckpt['best_val_epoch']
        self.best_val_recovery = ckpt['best_val_recovery']
        self.best_val_perplexity = ckpt['best_val_perplexity']
        self.best_val_top1 = ckpt['best_val_top1']
        # Absent in checkpoints written before per-validation early stopping existed.
        self.vals_since_best = ckpt.get('vals_since_best', 0)

        rng = ckpt.get('rng') or {}
        if rng.get('python') is not None:
            random.setstate(rng['python'])
        if rng.get('numpy') is not None:
            np.random.set_state(rng['numpy'])
        if rng.get('torch') is not None:
            torch.set_rng_state(rng['torch'])
        if rng.get('cuda') is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng['cuda'])

        print(f'>>> resuming from {found} (stage={ckpt["stage"]} '
              f'prior_epoch={self.prior_epoch} epoch={self.epoch} step={self.step})', flush=True)
        return ckpt['stage']

    def _maybe_checkpoint_and_exit(self, stage):
        """Give the slot back before it takes it: once the wall budget is spent, checkpoint and
        exit with `checkpoint_exit_code` so Condor transfers the checkpoint and requeues the
        job, rather than letting the hard limit evict it with nothing to show for the run."""
        if self.wall_budget_s is None:
            return
        elapsed = time.monotonic() - self._wall_start
        if elapsed < self.wall_budget_s:
            return
        self._save_checkpoint(stage)
        print(f'>>> wall budget spent ({elapsed:.0f}s >= {self.wall_budget_s:.0f}s); exiting '
              f'{self.checkpoint_exit_code} to checkpoint and requeue', flush=True)
        if self.wandb_run:
            self.wandb_run.finish(exit_code=0)
        sys.exit(self.checkpoint_exit_code)

    def _save_prior(self, mode='last'):
        config_dict = OmegaConf.to_container(self.config, resolve=True)
        data = {
            'config': config_dict,
            'epoch': self.prior_epoch,
            'model': self.prior_model.state_dict(),
            'opt': self.prior_optimizer.state_dict(),
        }
        save_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        path = os.path.join(self.output_dir, 'model',
                             f'{self.config.experiment.name}_prior_{mode}_{self.prior_epoch}_epochs_{save_time}.pt')
        torch.save(data, path)
        return path

    def fit_prior(self):
        """Stage 1: mask-prior IPA pretraining. Trains `self.prior_model` in
        place -- since `self.model` (the diffusion model) already holds a
        reference to the same module, stage 2 automatically sees these
        trained weights with no checkpoint round-trip needed."""
        epochs = self.config.mask_train.train_epochs
        save_epochs = self.config.mask_train.save_epochs
        epoch_times = []
        while self.prior_epoch < epochs:
            epoch_start = time.monotonic()
            train_loss, metrics = self._prior_train_epoch()
            self.prior_train_table.add_row([self.prior_epoch, self.prior_step, train_loss.item()])
            epoch_dt = time.monotonic() - epoch_start
            epoch_times.append(epoch_dt)
            if self.wandb_run:
                self.wandb_run.log({f'pretrain_{k}': v for k, v in metrics.items()}
                                   | {'pretrain_epoch': self.prior_epoch,
                                      'pretrain_epoch_time_s': epoch_dt, 'epoch': self.prior_epoch})
            if self.prior_epoch % save_epochs == 0 and self.prior_epoch > 10:
                self._save_prior(mode='curr')
            torch.cuda.empty_cache()
            if self.prior_epoch % self.checkpoint_every_epochs == 0:
                self._save_checkpoint('prior')
            self._maybe_checkpoint_and_exit('prior')
        if self.wandb_run and epoch_times:
            self.wandb_run.summary['pretrain_epoch_time_mean_s'] = float(np.mean(epoch_times))
            self.wandb_run.summary['pretrain_epoch_time_std_s'] = (
                float(np.std(epoch_times, ddof=1)) if len(epoch_times) > 1 else 0.0)
        self._save_prior(mode='last')
        print("Stage 1 (mask-prior IPA pretraining) complete")


    def save(self, save_epochs, save_steps, mode='best'):
        config_dict = OmegaConf.to_container(self.config, resolve=True)
        state = self.best_model.state_dict() if mode == 'best' else self.model.state_dict()
        data = {
            'config': config_dict,
            'step': save_steps,
            'epoch': save_epochs,
            'model': state,
            'opt': self.optimizer.state_dict(),
        }
        save_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        torch.save(data, os.path.join(self.output_dir, 'model',
                                      f'{self.config.experiment.name}_{mode}_{save_epochs}_epochs_{save_steps}_steps_{save_time}.pt'))

    def save_table_results(self):
        with open(os.path.join(self.output_dir, 'pretrain_markdowntable.txt'), 'w') as f:
            f.write(self.prior_train_table.get_string())
        with open(os.path.join(self.output_dir, 'train_markdowntable.txt'), 'w') as f:
            f.write(self.train_table.get_string())
        with open(os.path.join(self.output_dir, 'val_markdowntable.txt'), 'w') as f:
            f.write(self.val_table.get_string())
        with open(os.path.join(self.output_dir, 'test_markdowntable.txt'), 'w') as f:
            f.write(self.test_table.get_string())

    def _run_validation(self):
        self.model.eval()
        enable_dropout(self.model)
        with torch.no_grad():
            all_logits = torch.tensor([])
            all_seq = torch.tensor([])
            recovery = []
            metrics = ResidueMetrics(three_letter_codes(AMINO_ACIDS), val_name='val')

            # `on_batch` is the backstop that was missing when one validation pass ran for 43 h
            # and the 72 h eviction took the run with it: the wall budget is checked between
            # windows, so a slow validation checkpoints and requeues instead of being killed.
            for batch_logits, batch_seq, batch_idx, batch_names in self._eval_batches(
                    self.val_dataloader, self.model, f"Epoch {self.epoch} [Val]",
                    ensemble_num=self.val_ensemble_num,
                    on_batch=lambda: self._maybe_checkpoint_and_exit('diffusion')):
                all_logits = torch.cat([all_logits, batch_logits])
                all_seq = torch.cat([all_seq, batch_seq])

                for i in range(batch_idx.max() + 1):
                    idx = np.where(batch_idx == i)
                    sample_logits = batch_logits[idx].argmax(dim=1)
                    sample_seq = batch_seq[idx].argmax(dim=1)
                    recovery.append(self.evaluator.cal_recovery(sample_logits, sample_seq))
                    metrics.add_protein(batch_logits[idx], sample_seq, pdb_id=batch_names[i],
                                        sequence=''.join(AMINO_ACIDS[j] for j in sample_logits.tolist()))

            mean_recovery, median_recovery = cal_stats_metric(recovery)
            full_recovery = ((all_logits.argmax(dim=1) == all_seq.argmax(dim=1)).sum() / all_seq.shape[0]).item()
            perplexity = self.evaluator.cal_perplexity(all_logits, all_seq)

            print(f'Val median recovery rate (step: {self.step}) is {median_recovery}')
            print(f'Val perplexity (step: {self.step}): {perplexity}')
            self.val_table.add_row([self.epoch, self.step, median_recovery, perplexity])

            print(metrics.summary_line(self.num_params))

            if self.wandb_run:
                self.wandb_run.log(metrics.to_log_dict(
                    cm_title='Validation Amino Acid Confusion Matrix', epoch=self.epoch) | {
                    'val_full_recovery': full_recovery, 'val_perplexity': perplexity,
                    'val_median_recovery': median_recovery, 'val_mean_recovery': mean_recovery,
                })

            # Selected on the per-protein mean top-1 recovery -- `val_top1_acc_mean` in the dict
            # logged above -- not on `full_recovery`, which pools every residue into one number.
            val_top1 = torch.tensor(metrics.acc_top_1).mean().item()
            val_perp_mean = torch.exp(torch.tensor(metrics.losses)).mean().item()
            if val_top1 > self.best_val_top1 + self.early_stopping_min_delta:
                self.best_model = copy.deepcopy(self.model)
                self.best_val_step = self.step
                self.best_val_epoch = self.epoch
                self.best_val_recovery = median_recovery
                self.best_val_perplexity = val_perp_mean
                self.best_val_top1 = val_top1
                self.vals_since_best = 0
            else:
                self.vals_since_best += 1
                print(f'Val top-1 {val_top1:.4f} did not beat the best {self.best_val_top1:.4f} '
                      f'by more than {self.early_stopping_min_delta} '
                      f'({self.vals_since_best} validation(s) since the last improvement)')
            if self.wandb_run:
                self.wandb_run.log({'vals_since_best': self.vals_since_best, 'epoch': self.epoch})

    def train(self):
        """Stage 2: denoising diffusion training, seeded by (and jointly
        fine-tuning) the mask-prior IPA model trained in `fit_prior()`."""
        epoch_total_loss = 0
        epoch_times = []
        epoch_start = time.monotonic()
        with tqdm(initial=self.step, total=self.train_num_steps, desc="[Diffusion]") as pbar:
            while self.step < self.train_num_steps:
                self.model.train()
                g_batch, ipa_batch = next(self.train_iterator)
                g_batch = g_batch.to(self.device)
                ipa_batch = ipa_batch.to(self.device) if ipa_batch is not None else None
                base_loss, mask_loss = self.model(g_batch, ipa_batch)
                loss = base_loss + mask_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

                self.optimizer.step()
                if self.scheduler:
                    self.scheduler.step()
                self.optimizer.zero_grad()

                self.step += 1
                epoch_total_loss += loss.item()

                if self.wandb_run:
                    self.wandb_run.log({'train_base_loss': base_loss.item(), 'train_mask_loss': mask_loss.item(),
                                         'train_loss': loss.item(), 'step': self.step, 'epoch': self.epoch})

                if self.step % self.iter_one_epoch == 0 and self.step != 0:
                    self.epoch += 1
                    self.train_table.add_row([self.epoch, self.step, epoch_total_loss / self.iter_one_epoch])
                    epoch_total_loss = 0
                    epoch_dt = time.monotonic() - epoch_start
                    epoch_times.append(epoch_dt)
                    if self.wandb_run:
                        self.wandb_run.log({'diffusion_epoch_time_s': epoch_dt, 'epoch': self.epoch})
                    torch.cuda.empty_cache()
                    # Before `epoch_start` is reset, so checkpoint-write time is not billed to
                    # the next epoch's reported duration.
                    if self.epoch % self.checkpoint_every_epochs == 0:
                        self._save_checkpoint('diffusion')
                    self._maybe_checkpoint_and_exit('diffusion')
                    epoch_start = time.monotonic()

                pbar.update(1)
                if self.step != 0 and self.step % (self.save_and_sample_every * self.iter_one_epoch) == 0:
                    # Decide before starting, so a validation either runs to completion or is
                    # not begun; `_run_validation`'s per-window check covers a pass that turns
                    # out to be slower than the budget left.
                    self._maybe_checkpoint_and_exit('diffusion')
                    self._run_validation()
                    if self._should_stop_early():
                        break

        print('Stage 2 (diffusion) training complete')
        if self.wandb_run:
            self.wandb_run.log({'best_val_median_recovery': self.best_val_recovery,
                                 'best_val_perp_mean': self.best_val_perplexity,
                                 'best_val_top1_acc_mean': self.best_val_top1,
                                 'best_val_epoch': self.best_val_epoch})
            if epoch_times:
                self.wandb_run.summary['diffusion_epoch_time_mean_s'] = float(np.mean(epoch_times))
                self.wandb_run.summary['diffusion_epoch_time_std_s'] = (
                    float(np.std(epoch_times, ddof=1)) if len(epoch_times) > 1 else 0.0)
        self.save(self.best_val_epoch, self.best_val_step, mode='best')
        self.save(self.epoch, self.step, mode='last')

    def _should_stop_early(self):
        """Stop once `early_stopping_patience_vals` consecutive validations have failed to beat
        the best val top-1. Patience counts validations, not epochs, because validation only
        runs every `save_and_sample_every` epochs -- 1 means the first validation that does not
        improve ends training."""
        if self.early_stopping_patience_vals is None:
            return False
        if self.vals_since_best < self.early_stopping_patience_vals:
            return False
        print(f'Early stopping at epoch {self.epoch}: val top-1 recovery has not improved by more '
              f'than {self.early_stopping_min_delta} in {self.vals_since_best} validation(s), '
              f'{self.epoch - self.best_val_epoch} epochs '
              f'(best {self.best_val_top1:.4f} at epoch {self.best_val_epoch})')
        if self.wandb_run:
            self.wandb_run.log({'early_stopped_epoch': self.epoch,
                                'early_stopped_vals_since_best': self.vals_since_best,
                                'epoch': self.epoch})
        return True

    def test(self):
        model = self.best_model if self.best_model is not None else self.model
        model.eval()
        enable_dropout(model)
        with torch.no_grad():
            print('Testing best model')
            all_logits = torch.tensor([])
            all_seq = torch.tensor([])
            recovery = []
            nssr42, nssr62, nssr80, nssr90 = [], [], [], []
            metrics = ResidueMetrics(three_letter_codes(AMINO_ACIDS), val_name='test')

            for batch_logits, batch_seq, batch_idx, batch_names in self._eval_batches(
                    self.test_dataloader, model, "[Test]"):
                all_logits = torch.cat([all_logits, batch_logits])
                all_seq = torch.cat([all_seq, batch_seq])

                for i in range(batch_idx.max() + 1):
                    idx = np.where(batch_idx == i)
                    sample_logits = batch_logits[idx].argmax(dim=1)
                    sample_seq = batch_seq[idx].argmax(dim=1)
                    sample_nssr42, sample_nssr62, sample_nssr80, sample_nssr90 = self.evaluator.cal_all_blosum_nssr(
                        sample_logits, sample_seq)
                    nssr42.append(sample_nssr42)
                    nssr62.append(sample_nssr62)
                    nssr80.append(sample_nssr80)
                    nssr90.append(sample_nssr90)
                    recovery.append(self.evaluator.cal_recovery(sample_logits, sample_seq))
                    metrics.add_protein(batch_logits[idx], sample_seq, pdb_id=batch_names[i],
                                        sequence=''.join(AMINO_ACIDS[j] for j in sample_logits.tolist()))

            test_mean_recovery, test_median_recovery = cal_stats_metric(recovery)
            test_mean_nssr42, test_median_nssr42 = cal_stats_metric(nssr42)
            test_mean_nssr62, test_median_nssr62 = cal_stats_metric(nssr62)
            test_mean_nssr80, test_median_nssr80 = cal_stats_metric(nssr80)
            test_mean_nssr90, test_median_nssr90 = cal_stats_metric(nssr90)

            test_recovery = ((all_logits.argmax(dim=1) == all_seq.argmax(dim=1)).sum() / all_seq.shape[0]).item()
            test_perplexity = self.evaluator.cal_perplexity(all_logits, all_seq)

            print(f'test median recovery rate with best model (step: {self.best_val_step}) is {test_median_recovery}')
            print(f'test perplexity with the best model (step: {self.best_val_step}) is: {test_perplexity}')
            self.test_table.add_row([self.best_val_epoch, self.best_val_step, test_median_recovery,
                                      test_perplexity])

            print(metrics.summary_line(self.num_params))

            if self.wandb_run:
                self.wandb_run.log(metrics.to_log_dict(
                    cm_title='Test Amino Acid Confusion Matrix', epoch=self.best_val_epoch) | {
                    'test_full_recovery_with_best_model': test_recovery,
                    'test_perplexity_with_best_model': test_perplexity,
                    'test_median_recovery_with_best_model': test_median_recovery,
                    'test_mean_recovery_with_best_model': test_mean_recovery,
                    'test_median_nssr42_with_best_model': test_median_nssr42,
                    'test_median_nssr62_with_best_model': test_median_nssr62,
                    'test_median_nssr80_with_best_model': test_median_nssr80,
                    'test_median_nssr90_with_best_model': test_median_nssr90,
                })
