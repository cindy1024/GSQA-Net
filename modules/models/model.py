from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ..common import GaussianSampleForward, HybridSampleForward, ImageSample
from .gaussian import GaussianQA
from .hybrid import HybridQA
from .image import ImageQA


class DualBranchQA(nn.Module):
    def __init__(self, type: str, num_points: int, image_model_path: str, mos_loss: str, metric_loss: Optional[str],
                 feature_distillation: bool) -> None:
        """
        Initialize the dual branch image quality assessment model.
        :param mos_loss: loss function for mean opinion score
        :param metric_loss: loss function for metric
        :param feature_distillation: whether to use feature distillation
        """
        super(DualBranchQA, self).__init__()

        if type == 'image':
            self.image_model = ImageQA(mos_loss, metric_loss, feature_distillation)
        elif type == 'gaussian':
            self.gaussian_model = GaussianQA(num_points, mos_loss, metric_loss, feature_distillation)
        elif type == 'hybrid':
            self.hybrid_model = HybridQA(num_points, image_model_path, mos_loss, metric_loss, feature_distillation)
        
    def forward(self, sample: ImageSample | GaussianSampleForward | HybridSampleForward) -> dict[str, torch.Tensor]:
        """
        Forward pass for dual-branch image quality assessment.
        :param sample: a sample containing images and Gaussian parameters
        :return: Quality scores for dual branches.
        """
        if isinstance(sample, GaussianSampleForward):
            return self.forward_3d(sample)
        elif isinstance(sample, ImageSample):
            return self.forward_2d(sample)
        elif isinstance(sample, HybridSampleForward):
            return self.forward_hybrid(sample)

    def forward_2d(self, sample: ImageSample) -> dict[str, torch.Tensor]:
        """
        Forward pass for  image quality assessment.
        :param sample: a sample containing images, reference images, and quality scores
        :return: Quality scores for image branch.
        """
        # Unpack the sample
        images = sample.imgs
        ref_images = sample.ref_imgs
        score = sample.score

        # Forward pass through the image model
        loss_dict = self.image_model(images, ref_images, score)
        return loss_dict
    
    def forward_3d(self, sample: GaussianSampleForward) -> dict[str, torch.Tensor]:
        """
        Forward pass for 3D Gaussian quality assessment.
        :param sample: a sample containing Gaussian means and features, and quality scores
        :return: Quality scores for Gaussian branch.
        """
        local_sparse_tensor = sample.local_sparse_tensor
        global_sparse_tensor = sample.global_sparse_tensor
        score = sample.score

        loss_dict = self.gaussian_model(local_sparse_tensor, global_sparse_tensor, score)
        return loss_dict

    def forward_hybrid(self, sample: HybridSampleForward) -> dict[str, torch.Tensor]:
        images = sample.imgs
        ref_images = sample.ref_imgs
        local_sparse_tensor = sample.local_sparse_tensor
        global_sparse_tensor = sample.global_sparse_tensor
        score = sample.score

        loss_dict = self.hybrid_model(images, ref_images, local_sparse_tensor, global_sparse_tensor, score)
        return loss_dict

    def predict(self, sample: ImageSample | GaussianSampleForward | HybridSampleForward) -> torch.Tensor:
        """
        Predict quality scores without changing the module's train/eval mode.

        This deliberately preserves the legacy inference behavior: callers that do
        not first call ``model.eval()`` continue to run batch-normalization layers
        in training mode.  Use the standard ``nn.Module.eval()`` explicitly when
        evaluation-mode batch-normalization behavior is desired.

        :param sample: a sample containing 3D Gaussian and images
        :return: Quality scores for both branches
        """
        if isinstance(sample, GaussianSampleForward):
            local_sparse_tensor = sample.local_sparse_tensor
            global_sparse_tensor = sample.global_sparse_tensor
            score_3d = self.gaussian_model.predict(local_sparse_tensor, global_sparse_tensor)
            return score_3d
        elif isinstance(sample, ImageSample):
            images = sample.imgs
            ref_images = sample.ref_imgs
            score_2d = self.image_model.predict(images, ref_images)
            return score_2d
        elif isinstance(sample, HybridSampleForward):
            local_sparse_tensor = sample.local_sparse_tensor
            global_sparse_tensor = sample.global_sparse_tensor
            images = sample.imgs
            ref_images = sample.ref_imgs
            score = self.hybrid_model.predict(images, ref_images, local_sparse_tensor, global_sparse_tensor)
            return score

        raise TypeError(f"Unsupported sample type: {type(sample).__name__}")

    def legacy_predict(self, sample: ImageSample | GaussianSampleForward | HybridSampleForward) -> torch.Tensor:
        """Compatibility alias documenting the mode-preserving inference path."""
        return self.predict(sample)
