from __future__ import annotations

from collections import OrderedDict
from typing import Optional

import MinkowskiEngine as ME
import torch
import torch.nn as nn
from pyiqa.losses import MSELoss, NiNLoss, PLCCLoss

from .basic_2d import GlobalScore, PKDLoss
from .basic_3d import MLPMixer, ResidualMlp, initialize_weights, mink_unet


class GaussianQA(nn.Module):
    def __init__(self, num_points: int, mos_loss: str, metric_loss: Optional[str], feature_distillation: bool = False) -> None:
        """
        Initialize the Gaussian quality assessment model.
        """
        super(GaussianQA, self).__init__()
        
        self.backbone_channels = 128
        self.gs_extractor = GaussianExtractor(out_channels=self.backbone_channels)
        self.fusion_local_global_mlp = MLPMixer(patch_size=num_points, channels=self.backbone_channels, point_size=1,
                                                dim=4 * self.backbone_channels, depth=2)
        self.global_score = GlobalScore(in_chn=4 * self.backbone_channels, mid_chn=2 * self.backbone_channels)

        self.mos_loss = MSELoss() if mos_loss == 'MSE' else MSELoss()
        if metric_loss is not None:
            self.metric_loss = NiNLoss() if metric_loss == 'NiN' else PLCCLoss()
        if feature_distillation:
            self.pkd_loss = PKDLoss()
    
    def forward(self, local_sparse_tensor: ME.SparseTensor, global_sparse_tensor: ME.SparseTensor, score: torch.Tensor
                ) -> dict[str, torch.Tensor]:
        """
        Forward pass for Gaussian quality assessment.
        :param sample: a sample containing Gaussian parameters and quality scores
        :return: Quality scores for Gaussian branch.
        """
        score_3d = self._predict_scores(local_sparse_tensor, global_sparse_tensor)

        assert score_3d.shape == score.shape, f"global_score shape {score_3d.shape} does not match score shape {score.shape}"

        # Compute loss
        loss = OrderedDict()
        loss['mos_loss'] = self.mos_loss(score_3d, score)
        if hasattr(self, 'metric_loss'):
            loss['metric_loss'] = self.metric_loss(score_3d, score)

        return loss

    def predict(self, local_sparse_tensor: ME.SparseTensor, global_sparse_tensor: ME.SparseTensor) -> torch.Tensor:
        """
        Predict scores without changing the module's train/eval mode.

        Keeping mode management at the call site preserves the behavior of legacy
        checkpoints, whose evaluation path left Minkowski batch normalization in
        its current mode.

        :return: Quality scores for Gaussian branch.
        """
        return self._predict_scores(local_sparse_tensor, global_sparse_tensor)

    def legacy_predict(self, local_sparse_tensor: ME.SparseTensor,
                       global_sparse_tensor: ME.SparseTensor) -> torch.Tensor:
        """Compatibility alias for the legacy mode-preserving inference path."""
        return self.predict(local_sparse_tensor, global_sparse_tensor)

    def _predict_scores(self, local_sparse_tensor: ME.SparseTensor,
                        global_sparse_tensor: ME.SparseTensor) -> torch.Tensor:
        local_features = self.gs_extractor(local_sparse_tensor)
        global_features = self.gs_extractor(global_sparse_tensor)

        # [N, C] -> [B, N, C]
        batch_local_features = self.extract_batch_features(local_sparse_tensor.C, local_features)
        batch_global_features = self.extract_batch_features(global_sparse_tensor.C, global_features)
        concat_features = torch.cat((batch_local_features, batch_global_features), dim=1)  # the N dim
        features_3d = self.fusion_local_global_mlp(concat_features)  # [B, C]
        score_3d = self.global_score(features_3d).squeeze(1)  # [B, 1] -> [B]
        
        return score_3d

    @staticmethod
    def extract_batch_features(coordinates: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """
        Extract features from a SparseTensor for each batch and combine them into a single tensor.
        
        :param coordinates: Coordinates of the points in the SparseTensor. 
                            Shape: (num_points, 4), where the first column is the batch index
        :param features: Features of the points in the SparseTensor. Shape: (num_points, feature_dim)
        :return: Combined tensor of features for all batches. Shape: (num_batches, num_points, feature_dim)
        """
        batch_indices = coordinates[:, 0].unique(sorted=True)
        per_batch = [features[coordinates[:, 0] == batch_idx] for batch_idx in batch_indices]
        point_counts = {batch.shape[0] for batch in per_batch}
        if len(point_counts) != 1:
            raise ValueError(
                "All sparse-tensor samples must contain the same number of points; "
                f"got {sorted(point_counts)}"
            )
        # Deliberately retain the legacy float32 staging buffer. This keeps the
        # batch-size-one numerical path unchanged even when autocast is enabled.
        points_per_batch = point_counts.pop()
        batch_features = torch.zeros(
            len(per_batch), points_per_batch, features.shape[1], device=features.device
        )
        for output_index, sample_features in enumerate(per_batch):
            batch_features[output_index] = sample_features
        return batch_features



class GaussianExtractor(nn.Module):
    def __init__(self, out_channels: int, expension_factor: int = 4) -> None:
        """
        Initialize the Gaussian feature extractor.
        """
        super(GaussianExtractor, self).__init__()
        
        mid_channels = 64
        self.sparse_conv_geo = mink_unet(in_channels=10, out_channels=mid_channels, D=3, arch='MinkUNet18A')
        self.sparse_conv_color = mink_unet(in_channels=48, out_channels=mid_channels, D=3, arch='MinkUNet18A')
        self.sparse_conv_opacity = mink_unet(in_channels=1, out_channels=mid_channels, D=3, arch='MinkUNet18A')

        self.geometry_mlp = ResidualMlp(in_dim=mid_channels, hidden_dim=2 * mid_channels,
                                        out_dim=mid_channels, num_more_layer=1)
        self.color_mlp = ResidualMlp(in_dim=mid_channels, hidden_dim=2 * mid_channels,
                                     out_dim=mid_channels, num_more_layer=1)
        self.opacity_mlp = ResidualMlp(in_dim=mid_channels, hidden_dim=2 * mid_channels,
                                       out_dim=mid_channels, num_more_layer=1)

        self.fusion_geo_color_mlp = ResidualMlp(in_dim=2 * mid_channels, hidden_dim=2 * mid_channels,
                                                out_dim=mid_channels, num_more_layer=1)
        self.opacity_to_gate = nn.Linear(mid_channels, mid_channels)
        self.gated_mlp = ResidualMlp(in_dim=mid_channels, hidden_dim=out_channels, out_dim=out_channels,
                                     num_more_layer=1)
        
        initialize_weights(self.opacity_to_gate, 0.1)
    
    def forward(self, sparse_tensor: ME.SparseTensor) -> torch.Tensor:
        """
        Forward pass for Gaussian feature extraction.
        :param sparse_tensor: MinkowskiEngine SparseTensor with batch indices in the first column of coordinates.
        :return: Extracted features for Gaussian branch.
        """
        # split features (N, 56) -> (N, 1) (N, 16*3) (N, 3) (N, 4)
        features = sparse_tensor.F
        opacities = features[:, 0:1]
        shs = features[:, 1:49]
        scales_rotations = features[:, 49:56]
        positions = sparse_tensor.C[:, 1:4].to(features.dtype)  # (N, 3)
        geometry = torch.cat((positions, scales_rotations), dim=1)  # (N, 10)

        geometry_sparse_tensor = ME.SparseTensor(coordinates=sparse_tensor.C, features=geometry,
                                                 tensor_stride=sparse_tensor.tensor_stride)
        color_sparse_tensor = ME.SparseTensor(coordinates=sparse_tensor.C, features=shs,
                                              tensor_stride=sparse_tensor.tensor_stride)
        opacities_sparse_tensor = ME.SparseTensor(coordinates=sparse_tensor.C, features=opacities,
                                                  tensor_stride=sparse_tensor.tensor_stride)
        color_sparse_tensor = self.sparse_conv_color(color_sparse_tensor)
        geometry_sparse_tensor = self.sparse_conv_geo(geometry_sparse_tensor)
        opacities_sparse_tensor = self.sparse_conv_opacity(opacities_sparse_tensor)
        
        geometry_features = self.geometry_mlp(geometry_sparse_tensor.F)
        color_features = self.color_mlp(color_sparse_tensor.F)
        opacities_features = self.opacity_mlp(opacities_sparse_tensor.F)

        geometry_color_features = torch.cat((geometry_features, color_features), dim=1)
        geometry_color_features = self.fusion_geo_color_mlp(geometry_color_features)

        gate = torch.sigmoid(self.opacity_to_gate(opacities_features))
        fused_features = self.gated_mlp(gate * geometry_color_features)

        return fused_features
