"""Shared trainer utilities that do not alter model or training semantics."""

import glob
import os
import re

import torch
from pyiqa.metrics.correlation_coefficient import (
    calculate_krcc,
    calculate_plcc,
    calculate_srcc,
)
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from .common import gt_score, iqa_score


class BaseTrainer:
    """Common infrastructure for the 2D, 3D, and hybrid trainers.

    Subclasses retain ownership of model construction, collation, forward passes,
    and their training/evaluation loops.  Keeping those paths in the subclasses
    protects the numerical behaviour of existing checkpoints.
    """

    @staticmethod
    def dataloader_kwargs(configs_dataset: dict) -> dict:
        """Return worker-related DataLoader arguments accepted by PyTorch.

        ``prefetch_factor`` is only valid when multiprocessing is enabled.
        """
        num_workers = configs_dataset['num_workers']
        kwargs = {
            'num_workers': num_workers,
            'pin_memory': True,
            'drop_last': False,
        }
        if num_workers > 0:
            kwargs['prefetch_factor'] = configs_dataset['prefetch_factor']
        return kwargs

    def synchronize_device(self) -> None:
        """Synchronize CUDA timing without breaking CPU-only execution."""
        if str(self.device).startswith('cuda') and torch.cuda.is_available():
            torch.cuda.synchronize()

    def init_optimizers(self) -> AdamW:
        lr_config_groups = self.configs['training']['optimizer']
        return AdamW(
            self.model.parameters(),
            lr=lr_config_groups['lr'],
            weight_decay=lr_config_groups['weight_decay'],
        )

    def init_lr_scheduler(self) -> CosineAnnealingLR:
        scheduler_config_groups = self.configs['training']['lr_scheduler']
        return CosineAnnealingLR(
            optimizer=self.optimizer,
            T_max=scheduler_config_groups['max_iterations'],
            eta_min=scheduler_config_groups['eta_min'],
        )

    def record(self, iteration: int, loss: torch.Tensor, loss_dict: dict) -> None:
        self.logger.add_scalar(tag='loss/total', scalar_value=loss, global_step=iteration)
        for loss_name in loss_dict:
            self.logger.add_scalar(
                tag=f'loss/{loss_name}',
                scalar_value=loss_dict[loss_name],
                global_step=iteration,
            )

    def record_validate(self, iteration: int, results: dict, mode: str = 'validate') -> None:
        self.logger.add_scalar(tag=f'{mode}/srcc', scalar_value=results['srcc'], global_step=iteration)
        self.logger.add_scalar(tag=f'{mode}/plcc', scalar_value=results['plcc'], global_step=iteration)

    @staticmethod
    def _model_state(checkpoint):
        """Accept legacy raw state_dict files and versioned checkpoint wrappers."""
        if isinstance(checkpoint, dict) and 'model' in checkpoint:
            return checkpoint['model']
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            return checkpoint['state_dict']
        return checkpoint

    def load_checkpoint(self) -> int:
        checkpoint_pattern = os.path.join(self.checkpoints_dir, 'checkpoint_*.pth')
        checkpoint_files = glob.glob(checkpoint_pattern)
        if not checkpoint_files:
            self.logger.info('No checkpoint found, starting from iteration 0')
            return 0

        iteration_pattern = re.compile(r'checkpoint_(\d+)\.pth$')
        iterations = []
        for checkpoint_file in checkpoint_files:
            match = iteration_pattern.search(checkpoint_file)
            if match:
                iterations.append((int(match.group(1)), checkpoint_file))
        if not iterations:
            self.logger.info('No valid checkpoint found, starting from iteration 0')
            return 0

        latest_iteration, latest_checkpoint = max(iterations, key=lambda item: item[0])
        try:
            checkpoint = torch.load(latest_checkpoint, map_location=self.device)
            self.model.load_state_dict(self._model_state(checkpoint))
            start_iteration = latest_iteration + 1
            self.logger.info(
                f'Loaded checkpoint from {latest_checkpoint}, resuming from iteration {start_iteration}'
            )
            return start_iteration
        except Exception as error:
            self.logger.warning(f'Failed to load checkpoint: {error}')
            return 0

    def load_best_checkpoint(self) -> int:
        """Load ``best_model.pth`` and report success as 1 or failure as 0."""
        best_model_path = os.path.join(self.checkpoints_dir, 'best_model.pth')
        if not os.path.exists(best_model_path):
            self.logger.info('No best checkpoint found')
            return 0
        try:
            checkpoint = torch.load(best_model_path, map_location=self.device)
            self.model.load_state_dict(self._model_state(checkpoint))
            self.logger.info(f'Loaded best checkpoint from {best_model_path}')
            return 1
        except Exception as error:
            self.logger.warning(f'Failed to load best checkpoint: {error}')
            return 0

    def save_checkpoint(self, iteration: int, is_best: bool = False) -> None:
        if is_best:
            checkpoint_path = os.path.join(self.checkpoints_dir, 'best_model.pth')
        else:
            checkpoint_path = os.path.join(self.checkpoints_dir, f'checkpoint_{iteration}.pth')
        # Continue writing raw state_dict files for full legacy compatibility.
        torch.save(self.model.state_dict(), checkpoint_path)
        if not is_best:
            self.logger.info(f'Save checkpoint to {checkpoint_path}...')

    def compute_correlation(self, scores: list, gt_scores: list, lower_better: bool = False) -> dict:
        if lower_better:
            scores = [-score for score in scores]
        plcc = abs(round(calculate_plcc(scores, gt_scores), 4))
        srcc = abs(round(calculate_srcc(scores, gt_scores), 4))
        krcc = abs(round(calculate_krcc(scores, gt_scores), 4))
        return {'plcc': float(plcc), 'srcc': float(srcc), 'krcc': float(krcc)}

    def get_iqa_score(self, seed: int, configs_dataset: dict) -> list:
        json_path = self._split_path(seed, configs_dataset)
        return iqa_score(
            json_path=json_path,
            iqa_folder=os.path.join(configs_dataset['root'], configs_dataset['iqa_folder']),
            mode='test',
        )

    def get_iqa_correlation(self, gt_scores_dict: dict, seed: int, configs_dataset: dict) -> dict:
        json_path = self._split_path(seed, configs_dataset)
        iqa_scores = self.get_iqa_score(seed, configs_dataset)
        gt_scores = gt_score(
            json_path=json_path,
            gt_scores=gt_scores_dict,
            mode='test',
        )
        return self.compute_correlation(scores=iqa_scores, gt_scores=gt_scores, lower_better=True)

    @staticmethod
    def _split_path(seed: int, configs_dataset: dict) -> str:
        configured_path = configs_dataset.get('split_file')
        if configured_path:
            configured_path = os.path.expanduser(configured_path)
            if not os.path.isabs(configured_path):
                configured_path = os.path.join(configs_dataset['root'], configured_path)
            return configured_path
        json_file = f'seed_{seed}_images_{configs_dataset["num_images"]}.json'
        return os.path.join(configs_dataset['root'], 'data_split', json_file)
