from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .common import BaseDataset

if TYPE_CHECKING:
    from .trainer_2d import Trainer2D
    from .trainer_3d import Trainer3D
    from .trainer_hybrid import TrainerHybrid


class Tester:
    def __init__(self, trainer: Trainer2D | Trainer3D | TrainerHybrid = None, experiment_root: str = None,
                 device: str = None, dataset: BaseDataset = None, **kwargs) -> None:
        """
        :param trainer: Trainer object
        :param experiment_root: root directory of the experiment
        :param device: device to load data
        :param dataset: dataset object
        """
        if trainer is not None:  # inherit configurations from trainer
            self.device = trainer.device
            self.experiment_root = trainer.experiment_dir
            self.dataset = trainer.dataset
            self.trainer = trainer
            self.model= trainer.model
        else:  # use custom configurations
            self.device = device
            self.experiment_root = experiment_root
            self.dataset = dataset
        
    @torch.no_grad()
    def eval(self) -> dict[str, dict]:
        """
        Evaluate the model
        """
        self.logger = self.trainer.logger
        self.logger.info('Start testing')

        # Keep the legacy behavior: when no best checkpoint is available, the
        # trainer logs the failure and evaluation continues with its current
        # in-memory model. Public evaluation commands should provide the
        # expected best_model.pth file.
        self.trainer.load_best_checkpoint()
        
        result_dataset = self.trainer.eval(
            self.trainer.dataset,
            self.trainer.eval_dataloader,
            save_results=False,
            filename='best_results.json',
        )
        self.logger.info(f'result_dataset: {result_dataset}')
        return {'dataset': result_dataset}
