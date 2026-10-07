from __future__ import annotations

import json
import os
import time

import torch
from torch.cuda.amp import (
    GradScaler,
    autocast,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from .base_trainer import BaseTrainer
from .common import (
    BaseDataset,
    ImageDataset,
    ImageSample,
    init,
    print_parameters_status,
    setup_seed,
)
from .models import DualBranchQA


class Trainer2D(BaseTrainer):
    def __init__(self, config_path: str, override_cfgs: dict) -> None:
        """
        :param config_path: configuration yaml filepath
        :param override_cfgs: override configurations passed in command line
        """
        self.configs, self.logger, self.experiment_dir = init(config_path=config_path, override_cfgs=override_cfgs)
        self.logger.info(f'\nTrainer: {type(self).__name__}\n')

        configured_seed = self.configs['training'].get('seed')
        self.runtime_seed = (int(time.time() * 1000) % (2**31 - 1)
                             if configured_seed is None else int(configured_seed))
        setup_seed(seed=self.runtime_seed)

        self.checkpoints_dir = self.experiment_dir.joinpath("checkpoints/")
        self.checkpoints_dir.mkdir(exist_ok=True)

        self.device = 'cuda' if self.configs['training']['gpu'] else 'cpu'

        config_dataset = self.configs['dataset']
        self.dataset = ImageDataset(configs=config_dataset, seed=self.runtime_seed, logger=self.logger,
                                    device=self.device)

        num_points = config_dataset['num_key_points'] * config_dataset['num_neighbors'] \
            + config_dataset['global_num_points']
        self.model = DualBranchQA(type='image',
                                  num_points=num_points,
                                  image_model_path=self.configs['training']['image_model_path'],
                                  mos_loss=self.configs['training']['mos_loss'],
                                  metric_loss=self.configs['training'].get('metric_loss', None),
                                  feature_distillation=self.configs['training']['feature_distillation'],
                                  ).to(self.device)
        
        # init optimizer and lr scheduler
        self.optimizer = self.init_optimizers()
        self.lr_scheduler = self.init_lr_scheduler()

        # init mixed precision training
        self.scaler = GradScaler(enabled=self.configs['training']['mixed_precision'])

        # print model parameters
        print_parameters_status(self.model, self.logger)

        # init dataloader
        self.dataset.train()
        self.train_dataloader = DataLoader(self.dataset, shuffle=True,
                                           batch_size=config_dataset['batch_size'],
                                           **self.dataloader_kwargs(config_dataset),
                                           collate_fn=self.custom_collate)
        
        # eval
        self.dataset.eval()
        self.eval_dataloader = DataLoader(self.dataset, shuffle=False,
                                          batch_size=config_dataset.get('eval_batch_size', 1),
                                          **self.dataloader_kwargs(config_dataset),
                                          collate_fn=self.custom_collate)
        self.iqa_correlation = self.get_iqa_correlation(self.dataset.gt_scores_dict, self.runtime_seed,
                                                        configs_dataset=config_dataset)
        self.logger.info(f'IQA correlation: {self.iqa_correlation}')
    
    def train(self) -> None:
        """
        Train the model
        """
        self.logger.info('Start training...')

        self.dataset.train()

        max_iterations = self.configs['training']['max_iterations']

        if self.load_best_checkpoint() == 0:
            start_iteration = 0
        else:
            start_iteration = max_iterations
        current_iteration = start_iteration
        self.synchronize_device()
        start_time = time.perf_counter()

        best_metric = float('-inf')
        best_loss = float('inf')

        pbar = tqdm(total=max_iterations, initial=start_iteration, ncols=50)
        while current_iteration < max_iterations:
            for batch in self.train_dataloader:
                sample = ImageSample(
                    imgs=batch.imgs.to(self.device, non_blocking=True),
                    ref_imgs=batch.ref_imgs.to(self.device, non_blocking=True),
                    score=batch.score.to(self.device, non_blocking=True)
                )
                # forward pass
                with autocast(enabled=self.configs['training']['mixed_precision']):
                    loss_dict = self.model(sample)

                # Linear annealing
                alpha = self.get_alpha(current_iteration, max_iterations, 0.1, 0.9)
                loss = alpha * loss_dict['mos_student'] + (1 - alpha) * loss_dict['mos_reuse']

                # backward pass
                self.scaler.scale(loss).backward()
                
                # record
                self.record(iteration=current_iteration, loss=loss, loss_dict=loss_dict)
                
                torch.nn.utils.clip_grad.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

                # optimize
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

                # update lr
                self.lr_scheduler.step()

                # save checkpoints
                flag_eval_interval = current_iteration % self.configs['training']['eval_interval'] == 0
                flag_best_loss = loss < best_loss and \
                    current_iteration > self.configs['training']['max_iterations'] // 3 * 2
                
                if flag_eval_interval:
                    metric_results = self.eval(self.dataset, self.eval_dataloader, save_results=False)
                    self.save_checkpoint(iteration=current_iteration, is_best=False)
                    self.record_validate(iteration=current_iteration, results=metric_results)
                    
                    if metric_results['srcc'] > best_metric:
                        best_metric = metric_results['srcc']
                        self.save_checkpoint(iteration=current_iteration, is_best=True)
                        if flag_eval_interval:
                            self.logger.info(f'Best iteration: {current_iteration}, Best SRCC, loss: {loss:.4f}, SRCC: {metric_results["srcc"]:.4f}, PLCC: {metric_results["plcc"]:.4f}')
                    self.dataset.train()

                # update progress bar
                pbar.update(1)

                current_iteration += 1
                
                if current_iteration > max_iterations:
                    break
        
        pbar.close()
        self.synchronize_device()
        end_time = time.perf_counter()
        training_time = (end_time - start_time) / 60  # minutes

        self.save_checkpoint(iteration=current_iteration, is_best=False)

        # evaluate the model
        self.eval(self.dataset, self.eval_dataloader, save_results=True, filename='final_results.json')

        # evaluate the best model
        self.load_best_checkpoint()
        self.eval(self.dataset, self.eval_dataloader, save_results=True, filename='best_results.json')

        # save results
        self.logger.info(f'Training time: {training_time:.2f} min')

    @torch.no_grad()
    def eval(self, dataset: BaseDataset, dataloader: DataLoader, save_results: bool = True,
             filename: str = 'results.json') -> dict:
        """
        Evaluate the model
        """
        dataset.eval()

        save_dir = os.path.join(self.experiment_dir, 'eval_training')
        os.makedirs(save_dir, exist_ok=True)

        gt_scores, pred_scores = [], []
        for batch in tqdm(dataloader, ncols=50):
            sample = ImageSample(
                imgs=batch.imgs.to(self.device, non_blocking=True),
                ref_imgs=batch.ref_imgs.to(self.device, non_blocking=True),
                score=batch.score.to(self.device, non_blocking=True)
            )

            # forward pass
            views_predicted_score = self.model.predict(sample)
            predicted_score = torch.mean(views_predicted_score)

            gt_scores.append(sample.score.cpu().numpy().item())
            pred_scores.append(predicted_score.cpu().numpy().item())

        proposed_correlation = self.compute_correlation(scores=pred_scores, gt_scores=gt_scores, lower_better=True)

        if save_results:
            total_results = {
                'proposed': proposed_correlation,
                'dists': self.iqa_correlation,
            }

            # save evaluation results
            with open(os.path.join(save_dir, filename), 'w') as f:
                json.dump(total_results, f, indent=True)
        
        return proposed_correlation

    def record(self, iteration: int, loss: torch.Tensor, loss_dict: dict) -> None:
        """
        Record information for logging.
        :param iteration: current iteration.
        :param sample: training sample.
        :param loss_dict: loss dictionary.
        """
        self.logger.add_scalar(tag='loss/total', scalar_value=loss, global_step=iteration)
        for loss_name in loss_dict:
            self.logger.add_scalar(tag=f'loss/{loss_name}', scalar_value=loss_dict[loss_name], global_step=iteration)

        self.logger.add_scalar(tag='param/teacher_scale', scalar_value=self.model.image_model.teacher_score_scale, global_step=iteration)
        self.logger.add_scalar(tag='param/student_scale', scalar_value=self.model.image_model.student_score_scale, global_step=iteration)
        self.logger.add_scalar(tag='param/reused_scale', scalar_value=self.model.image_model.reused_score_scale, global_step=iteration)
        
    def custom_collate(self, batch: list[ImageSample]) -> ImageSample:
        """
        Custom collate function for DataLoader to handle ImageSample objects.
        """
        batch_imgs = torch.stack([sample.imgs for sample in batch], dim=0)
        batch_ref_imgs = torch.stack([sample.ref_imgs for sample in batch], dim=0)
        batch_scores = torch.stack([sample.score for sample in batch], dim=0)

        return ImageSample(imgs=batch_imgs, ref_imgs=batch_ref_imgs, score=batch_scores) 
    
    def get_alpha(self, epoch, total_epochs, start_alpha=0.1, end_alpha=0.9):
        # linearly increase from start_alpha to end_alpha
        return start_alpha + (end_alpha - start_alpha) * (epoch / total_epochs)
