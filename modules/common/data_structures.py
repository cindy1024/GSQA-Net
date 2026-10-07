from __future__ import annotations

from dataclasses import dataclass

import MinkowskiEngine as ME
import numpy as np
import torch


@dataclass
class GaussianParameters:
    # means: torch.Tensor  # means, shape (N, 3)
    # scales: torch.Tensor  # scaling vectors, shape (N, 3)
    # rotations: torch.Tensor  # rotation quaternions, shape (N, 4)
    # opacities: torch.Tensor  # opacities, shape (N,)
    # shs: torch.Tensor  # spherical harmonics, shape (N, (degree + 1) ** 2, 3)
    means: np.ndarray  # means, shape (N, 3)
    scales: np.ndarray  # scaling vectors, shape (N, 3)
    rotations: np.ndarray  # rotation quaternions, shape (N, 4)
    opacities: np.ndarray  # opacities, shape (N,)
    shs: np.ndarray  # spherical harmonics, shape (N, (degree + 1) ** 2, 3)


@dataclass
class DatasetSample:
    gaussians_path: str  # path of the Gaussian

    img_paths: list[str]  # list of image paths
    ref_img_paths: list[str]  # list of reference image paths

    score: torch.Tensor  # quality score, shape (1,)
    normalized_score: torch.Tensor  # normalized quality score, shape (1,)


@dataclass
class Sample:
    # gaussians_name: str  # name of the Gaussian
    gaussians: GaussianParameters  # Gaussian parameters

    imgs: torch.Tensor  # images, shape (N, 3, H, W)
    ref_imgs: torch.Tensor  # reference images, shape (N, 3, H, W)

    score: torch.Tensor  # quality score, shape (1,)


@dataclass
class ImageSample:
    imgs: torch.Tensor  # images, shape (N, 3, H, W)
    ref_imgs: torch.Tensor  # reference images, shape (N, 3, H, W)
    score: torch.Tensor  # quality score, shape (1,)


@dataclass
class GaussianSample:
    local_positions: torch.Tensor  # means, shape (P, N, 3) or (N, 3)
    local_features: torch.Tensor  # features, shape (P, N, 3+4+1+16*3) or (N, 3+4+1+16*3)
    global_positions: torch.Tensor
    global_features: torch.Tensor
    score: torch.Tensor


@dataclass
class HybridSample:
    imgs: torch.Tensor  # images, shape (N, 3, H, W)
    ref_imgs: torch.Tensor  # reference images, shape (N, 3, H, W)
    local_positions: torch.Tensor  # means, shape (P, N, 3) or (N, 3)
    local_features: torch.Tensor  # features, shape (P, N, 3+4+1+16*3) or (N, 3+4+1+16*3)
    global_positions: torch.Tensor
    global_features: torch.Tensor
    score: torch.Tensor


@dataclass
class GaussianSampleForward:
    local_sparse_tensor: ME.SparseTensor
    global_sparse_tensor: ME.SparseTensor
    score: torch.Tensor


@dataclass
class ImageSampleForward:  # not used
    imgs: list[torch.Tensor]  # images, shape (N, 3, H, W)
    ref_imgs: list[torch.Tensor]  # reference images, shape (N, 3, H, W)
    score: list[torch.Tensor]  # quality score, shape (1,)


@dataclass
class HybridSampleForward:
    imgs: torch.Tensor
    ref_imgs: torch.Tensor
    local_sparse_tensor: ME.SparseTensor
    global_sparse_tensor: ME.SparseTensor
    score: torch.Tensor
