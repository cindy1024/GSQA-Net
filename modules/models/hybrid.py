from __future__ import annotations

from collections import OrderedDict
from typing import Optional

import MinkowskiEngine as ME
import torch
import torch.nn as nn

from ..common import freeze_model
from .basic_2d import ScoreOffsetNet
from .basic_3d import MLPMixer, ResidualMlp
from .gaussian import GaussianQA
from .image import Student


class HybridQA(GaussianQA):
    """
    Hybrid quality assessment model that combines image and Gaussian quality assessment.
    """
    def __init__(self, num_points: int, image_model_path: str, mos_loss: str, metric_loss: Optional[str],
                 feature_distillation: bool = False) -> None:
        """
        Initialize the hybrid quality assessment model.
        :param mos_loss: Type of loss function for Mean Opinion Score (MOS) training.
        :param metric_loss: Type of loss function for metric training.
        :param feature_distillation: Whether to use feature distillation.
        """
        super(HybridQA, self).__init__(num_points, mos_loss, metric_loss, feature_distillation)
        self.fusion_local_global_mlp = MLPMixer(patch_size=num_points, channels=self.backbone_channels, point_size=1,
                                                dim=2 * self.backbone_channels, depth=2)
        
        ckpt = torch.load(image_model_path)
        updated_ckpt = self.extract_from_checkpoint(ckpt, 'image_model.student.')

        self.score_2d_scale = ckpt['image_model.student_score_scale']
        self.image_model = Student(reused_index=3, channel_list=[3, 64, 128, 256, 512, 512])
        self.image_model.load_state_dict(updated_ckpt)
        freeze_model(self.image_model)
        self.score_2d_scale.requires_grad = False
        
        self.spatial_pool_2d = nn.AdaptiveAvgPool2d(1)
        self.multiscale_2d_mlp = ResidualMlp(in_dim=64 + 128 + 256 + 512 + 512, hidden_dim=512,
                                             out_dim=256, num_more_layer=1)
        
        self.fusion_3d_2d_mlp = MLPMixer(patch_size=2, channels=2 * self.backbone_channels, point_size=1,
                                         dim=4 * self.backbone_channels, depth=2)
        self.score_offset_net = ScoreOffsetNet(in_chn=4 * self.backbone_channels, mid_chn=2 * self.backbone_channels)

    def forward(self, batch_x: torch.Tensor, batch_y: torch.Tensor, local_sparse_tensor: ME.SparseTensor,
                global_sparse_tensor: ME.SparseTensor, score: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Forward pass for hybrid quality assessment.
        :param batch_x: Input images.
        :param batch_y: Reference images.
        :param local_sparse_tensor: Local sparse tensor.
        :param global_sparse_tensor: Global sparse tensor.
        :param score: Quality score.
        :return: Quality scores for hybrid branch.
        """
        # Forward pass through the image model
        assert len(batch_x.shape) == len(batch_y.shape) == 5, "Batched input tensors should be 5D."
        features_2d = torch.zeros((batch_x.shape[0], 2 * self.backbone_channels), device=batch_x.device)  # [B, 2 * C]
        score_2d = torch.zeros((batch_x.shape[0]), device=batch_x.device)  # [B]
        for i in range(len(batch_x)):
            outputs_2d_x, outputs_2d_y = self.image_model.forward(batch_x[i], batch_y[i])
            features_2d_x, _ = outputs_2d_x
            features_2d_y, _ = outputs_2d_y

            multiscale_features_x = []
            for j in range(1, len(features_2d_x)):
                # [N, C1, H, W] -> [N, C1, 1, 1] -> [N, C1]
                multiscale_features_x.append(self.spatial_pool_2d(features_2d_x[j]).squeeze(-1).squeeze(-1))

            features_x = torch.cat(multiscale_features_x, dim=1)  # [N, C1+C2+...]
            features_x = self.multiscale_2d_mlp(features_x)  # [N, 2 * C]
            features_2d[i] = torch.mean(features_x, dim=0, keepdim=True)  # [1, 2 * C]

            views_score_2d = self.image_model.similarity(features_2d_x, features_2d_y)  # [6, 1]
            score_2d[i] = self.score_2d_scale * torch.mean(views_score_2d, dim=0, keepdim=True).squeeze(1)  # [1, 1] -> [1]

        # Forward pass through the Gaussian model
        local_features = self.gs_extractor(local_sparse_tensor)
        global_features = self.gs_extractor(global_sparse_tensor)

        # [N, C] -> [B, N, C]
        batch_local_features = self.extract_batch_features(local_sparse_tensor.C, local_features)
        batch_global_features = self.extract_batch_features(global_sparse_tensor.C, global_features)
        concat_features = torch.cat((batch_local_features, batch_global_features), dim=1)  # the N dim, [B, points of local and global, C]
        features_3d = self.fusion_local_global_mlp(concat_features)  # [B, 2*C]

        features = torch.cat((features_3d, features_2d), dim=1).view(batch_x.shape[0], 2, -1)  # [B, 2, 2*C]
        fused_features = self.fusion_3d_2d_mlp(features)  # [B, 4*C]

        score_offset = self.score_offset_net(fused_features).squeeze(1)  # [B, 1] -> [B]
        final_score = score_2d + score_offset  # [B]
        final_score = torch.clamp(final_score, min=0.0, max=1.0)  # clip to [0, 1]
        
        assert final_score.shape == score.shape, f"global_score shape {final_score.shape} does not match score shape {score.shape}"

        # Compute loss
        loss = OrderedDict()
        loss['mos_loss'] = self.mos_loss(final_score, score)
        if hasattr(self, 'metric_loss'):
            loss['metric_loss'] = self.metric_loss(final_score, score)

        return loss

    def predict(self, batch_x: torch.Tensor, batch_y: torch.Tensor, local_sparse_tensor: ME.SparseTensor,
                global_sparse_tensor: ME.SparseTensor) -> torch.Tensor:
        """
        Predict hybrid quality scores without changing the module's mode.

        This retains the legacy batch-normalization behavior unless the caller
        explicitly invokes the standard ``nn.Module.eval()`` first.

        :return: Quality scores for Gaussian branch.
        """
        # Forward pass through the image model
        assert len(batch_x.shape) == len(batch_y.shape) == 5, "Batched input tensors should be 5D."
        features_2d = torch.zeros((batch_x.shape[0], 2 * self.backbone_channels), device=batch_x.device)  # [B, 2 * C]
        score_2d = torch.zeros((batch_x.shape[0]), device=batch_x.device)  # [B]
        for i in range(len(batch_x)):
            outputs_2d_x, outputs_2d_y = self.image_model.forward(batch_x[i], batch_y[i])
            features_2d_x, _ = outputs_2d_x
            features_2d_y, _ = outputs_2d_y

            multiscale_features_x = []
            for j in range(1, len(features_2d_x)):
                # [N, C1, H, W] -> [N, C1, 1, 1] -> [N, C1]
                multiscale_features_x.append(self.spatial_pool_2d(features_2d_x[j]).squeeze(-1).squeeze(-1))

            features_x = torch.cat(multiscale_features_x, dim=1)  # [N, C1+C2+...]
            features_x = self.multiscale_2d_mlp(features_x)  # [N, 2 * C]
            features_2d[i] = torch.mean(features_x, dim=0, keepdim=True)  # [1, 2 * C]

            views_score_2d = self.image_model.similarity(features_2d_x, features_2d_y)  # [6, 1]
            score_2d[i] = self.score_2d_scale * torch.mean(views_score_2d, dim=0, keepdim=True).squeeze(1)  # [1, 1] -> [1]

        # Forward pass through the Gaussian model
        local_features = self.gs_extractor(local_sparse_tensor)
        global_features = self.gs_extractor(global_sparse_tensor)

        # [N, C] -> [B, N, C]
        batch_local_features = self.extract_batch_features(local_sparse_tensor.C, local_features)
        batch_global_features = self.extract_batch_features(global_sparse_tensor.C, global_features)
        concat_features = torch.cat((batch_local_features, batch_global_features), dim=1)  # the N dim, [B, points of local and global, C]
        features_3d = self.fusion_local_global_mlp(concat_features)  # [B, 2*C]

        features = torch.cat((features_3d, features_2d), dim=1).view(batch_x.shape[0], 2, -1)  # [B, 2, 2*C]
        fused_features = self.fusion_3d_2d_mlp(features)  # [B, 4*C]

        score_offset = self.score_offset_net(fused_features).squeeze(1)  # [B, 1] -> [B]
        final_score = score_2d + score_offset  # [B]
        final_score = torch.clamp(final_score, min=0.0, max=1.0)  # clip to [0, 1]

        assert not torch.isnan(final_score).any(), "Final score contains NaN values."
        assert not torch.isinf(score_offset).any(), "Offset score contains Inf values."

        return final_score

    def legacy_predict(self, batch_x: torch.Tensor, batch_y: torch.Tensor,
                       local_sparse_tensor: ME.SparseTensor,
                       global_sparse_tensor: ME.SparseTensor) -> torch.Tensor:
        """Compatibility alias for the legacy mode-preserving inference path."""
        return self.predict(batch_x, batch_y, local_sparse_tensor, global_sparse_tensor)
    
    def extract_from_checkpoint(self, checkpoint: dict, prefix: str) -> dict:
        """
        Extract the model from the checkpoint.
        :param checkpoint_path: Path to the checkpoint file.
        :param prefix: Prefix for the keys in the checkpoint.
        """
        state_dict = {}
        
        for key, value in checkpoint.items():
            if key.startswith(prefix):
                # remove the prefix from the key
                updated_key = key[len(prefix):]
                state_dict[updated_key] = value
        return state_dict
