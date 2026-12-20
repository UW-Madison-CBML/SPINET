"""Upstream PiFold's train/valid/test loop, plus Weights & Biases logging.
One run per dataset; `--structure_source traj` scores one 128-frame window at a time.
"""
import logging
import json
import sys
import time
import numpy as np
import torch
import os.path as osp

import warnings
warnings.filterwarnings('ignore')

from tqdm import tqdm

from methods import ProDesign
from methods.utils import cuda
from API import Recorder
from API.traj_dataset import EnsembleFeaturizer, average_frame_logits
from utils import *

try:
    from stats_utils import ResidueMetrics, three_letter_codes
except ImportError:
    for _up in ('.', '..', '../..', '../../..'):
        _cand = osp.join(osp.dirname(osp.abspath(__file__)), _up, 'lib')
        if osp.isdir(_cand):
            sys.path.insert(0, osp.abspath(_cand))
            break
    from stats_utils import ResidueMetrics, three_letter_codes
import dataset_splits  # noqa: E402 -- lib/ is on sys.path by now

# PiFold's fixed label order (API.featurizer.featurize_GTrans).
ALPHABET = 'ACDEFGHIKLMNPQRSTVWY'


class Exp:
    def __init__(self, args, show_params=True):
        self.args = args
        self.config = args.__dict__
        self.device = self._acquire_device()
        self.total_step = 0
        self.run = self._init_wandb()
        self._preparation()
        if show_params:
            print_log(output_namespace(self.args))

    def _acquire_device(self):
        if self.args.use_gpu:
            device = torch.device('cuda:0')
            print('Use GPU:', device)
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _init_wandb(self):
        if not self.args.wandb:
            return None
        import wandb
        with open(self.args.wandb_key_file) as f:
            wandb.login(key=f.read().strip())
        return wandb.init(
            entity=self.args.wandb_entity,
            project=self.args.wandb_project,
            name=self.args.wandb_run_name or 'PiFold_{}_{}'.format(
                dataset_splits.dataset_tag(self.args.data_name, self.args.traj_h5),
                self.args.structure_source),
            config=self.args.__dict__,
        )

    def _log(self, metrics):
        if self.run is not None:
            self.run.log(metrics)

    def _preparation(self):
        set_seed(self.args.seed)
        # log and checkpoint
        self.path = osp.join(self.args.res_dir, self.args.ex_name)
        check_dir(self.path)

        self.checkpoints_path = osp.join(self.path, 'checkpoints')
        check_dir(self.checkpoints_path)

        sv_param = osp.join(self.path, 'model_param.json')
        with open(sv_param, 'w') as file_obj:
            json.dump(self.args.__dict__, file_obj)

        for handler in logging.root.handlers[:]:
            logging.root.removeHandler(handler)
        logging.basicConfig(level=logging.INFO, filename=osp.join(self.path, 'log.log'),
                            filemode='a', format='%(asctime)s - %(message)s')

        self._get_data()
        self._build_method()

        # `params` is the key the sheaf model logs its parameter count under; match it in W&B.
        self._log({'params': sum(p.numel() for p in self.method.model.parameters() if p.requires_grad)})


    def _build_method(self):
        # Upstream hardcodes 1000, which sizes OneCycleLR's total_steps; stepping past that raises.
        steps_per_epoch = max(1000, len(self.train_loader))
        if self.args.method == 'ProDesign':
            self.method = ProDesign(self.args, self.device, steps_per_epoch)

    def _get_data(self):
        self.train_loader, self.valid_loader, self.test_loader = get_dataset(self.config)
        self._log_split_manifest()

    def _log_split_manifest(self):
        """Record the protein ids in each split.
        Each model drops what it cannot featurize, so held-out sets can diverge silently.
        """
        datasets = {'train': self.train_loader.dataset, 'valid': self.valid_loader.dataset,
                    'test': self.test_loader.dataset}
        if not all(hasattr(ds, 'split_ids') for ds in datasets.values()):
            return  # CATH/TS use upstream's own splits

        manifest = {name: ds.split_ids(name) for name, ds in datasets.items()}
        for name, ids in manifest.items():
            print_log('{} split: {} proteins'.format(name, len(ids)))
        print_log('held-out (test) split ids: {}'.format(manifest['test']))

        if self.run is not None:
            self.run.summary['split_counts'] = {name: len(ids) for name, ids in manifest.items()}
            self.run.summary['test_split_ids'] = manifest['test']
            self.run.summary['dropped_proteins'] = getattr(datasets['test'], 'dropped', {})

    def train(self):
        # The recorder counts validations, not epochs; convert so `--patience` stays in epochs.
        recorder = Recorder(-(-self.args.patience // self.args.log_step), verbose=True)
        epoch_times = []
        try:
            for epoch in range(self.args.epoch):
                epoch_start = time.monotonic()
                stop = False
                train_loss, train_perplexity = self.method.train_one_epoch(self.train_loader)
                self._log({'train_loss': train_loss, 'train_perplexity': train_perplexity, 'epoch': epoch})

                if epoch % self.args.log_step == 0:
                    with torch.no_grad():
                        valid_loss, valid_perplexity = self.valid()
                        self._log({'valid_loss': valid_loss, 'valid_perplexity': valid_perplexity, 'epoch': epoch})
                        val_metrics = self.residue_metrics(*self._metric_source(self.valid_loader),
                                                           epoch=epoch, split_name='val')
                        self._log(val_metrics)

                    print_log('Epoch: {0}, Steps: {1} | Train Loss: {2:.4f} Train Perp: {3:.4f} Valid Loss: {4:.4f} Valid Perp: {5:.4f}\n'.format(epoch + 1, len(self.train_loader), train_loss, train_perplexity, valid_loss, valid_perplexity))

                    # Select on mean val top-1 recovery, like the other comparison models.
                    # Recorder minimises, so negate: a higher top-1 has to look like a lower loss.
                    recorder(-val_metrics['val_top1_acc_mean'], self.method.model, self.path)
                    if recorder.early_stop:
                        print("Early stopping")
                        logging.info("Early stopping")
                        stop = True

                epoch_times.append(time.monotonic() - epoch_start)
                self._log({'epoch_time_s': epoch_times[-1], 'epoch': epoch})
                if stop:
                    break
        finally:
            if self.run is not None and epoch_times:
                self.run.summary['epoch_time_mean_s'] = float(np.mean(epoch_times))
                self.run.summary['epoch_time_std_s'] = (
                    float(np.std(epoch_times, ddof=1)) if len(epoch_times) > 1 else 0.0)

        best_model_path = osp.join(self.path, 'checkpoint.pth')
        self.method.model.load_state_dict(torch.load(best_model_path))

    def valid(self):
        valid_loss, valid_perplexity = self.method.valid_one_epoch(self.valid_loader)

        print_log('Valid Perp: {0:.4f}'.format(valid_perplexity))

        return valid_loss, valid_perplexity

    def test(self, epoch=None):
        """Held-out-split metrics for the final pass."""
        test_perplexity, test_recovery, test_subcat_recovery = self.method.test_one_epoch(self.test_loader)
        print_log('Test Perp: {0:.4f}, Test Rec: {1:.4f}\n'.format(test_perplexity, test_recovery))

        metrics = {'test_perplexity': test_perplexity, 'test_median_recovery': test_recovery,
                   'test_mean_recovery': float(self.method.mean_recovery),
                   'test_std_recovery': float(self.method.std_recovery)}
        if epoch is not None:
            metrics['epoch'] = epoch

        for cat in test_subcat_recovery.keys():
            print_log('Category {0} Rec: {1:.4f}\n'.format(cat, test_subcat_recovery[cat]))

        metrics.update(self.residue_metrics(*self._metric_source(self.test_loader), epoch=epoch))

        self._log(metrics)
        return test_perplexity, test_recovery

    @staticmethod
    def _metric_source(loader):
        """``(dataset, featurizer)`` the metrics run over: the loader's windows under
        ``--structure_source traj``, otherwise the loader's own dataset."""
        if getattr(loader, 'ensembles', None) is not None:
            return loader.ensembles, loader.ensemble_featurizer
        return loader.dataset, loader.featurizer

    @torch.no_grad()
    def residue_metrics(self, dataset, featurizer, epoch=None, split_name='test'):
        """One pass over a held-out split. It logs the same metric set as the sheaf model's
        `run_val`, so the W&B keys match.
        """
        self.method.model.eval()
        # PiFold's decoder emits log-probabilities, so score with NLL, not a cross-entropy.
        nll = torch.nn.NLLLoss()
        accumulator = ResidueMetrics(three_letter_codes(ALPHABET), val_name=split_name)

        if isinstance(featurizer, EnsembleFeaturizer):
            for index in tqdm(range(len(dataset)), desc='designing held-out split (frame-averaged)'):
                item = featurizer([dataset[index]])
                chunk_log_probs = []
                for chunk in item['chunks']:
                    X, S, score, mask, lengths = cuda(chunk, device=self.device)
                    X, S, score, h_V, h_E, E_idx, batch_id, _, _, _ = \
                        self.method.model._get_features(S, score, X=X, mask=mask)
                    chunk_log_probs.append(self.method.model(h_V, h_E, E_idx, batch_id).cpu())
                # Mean of the per-frame log-probs, renormalised so the NLL stays proper.
                log_probs = torch.log_softmax(
                    average_frame_logits(torch.cat(chunk_log_probs), item['num_frames']), dim=-1)
                target = item['target']
                design = ''.join(ALPHABET[i] for i in log_probs.argmax(dim=1).tolist())
                accumulator.add_protein(log_probs, target, pdb_id=item['name'],
                                         nll=nll(log_probs, target).item(), sequence=design)
            dataset = ()  # skip the single-structure loop below

        for entry in tqdm(dataset, desc='designing held-out split'):
            protein = featurizer([entry])
            X, S, score, mask, lengths = cuda(protein, device=self.device)
            X, S, score, h_V, h_E, E_idx, batch_id, mask_bw, mask_fw, decoding_order = \
                self.method.model._get_features(S, score, X=X, mask=mask)
            log_probs = self.method.model(h_V, h_E, E_idx, batch_id)
            pred = log_probs.argmax(dim=1).cpu()

            design = ''.join(ALPHABET[i] for i in pred.tolist())
            accumulator.add_protein(log_probs.cpu(), S.cpu(), pdb_id=entry['title'],
                                     nll=nll(log_probs, S).item(), sequence=design)

        num_params = sum(p.numel() for p in self.method.model.parameters() if p.requires_grad)
        print_log(accumulator.summary_line(num_params))
        return accumulator.to_log_dict(
            cm_title='{} Amino Acid Confusion Matrix'.format(split_name.capitalize()), epoch=epoch)


if __name__ == '__main__':
    from parser import create_parser
    args = create_parser()
    config = args.__dict__

    print(config)

    exp = Exp(args)

    print('>>>>>>>>>>>>>>>>>>>>>>>>>> training <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    exp.train()

    print('>>>>>>>>>>>>>>>>>>>>>>>>>> testing  <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    test_perp, test_rec = exp.test()

    if exp.run is not None:
        exp.run.finish()
