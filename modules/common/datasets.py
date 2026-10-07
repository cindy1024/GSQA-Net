from __future__ import annotations

import json
import os
import random
import time
from typing import Optional

import fpsample
import numpy as np
import open3d as o3d
import torch
import torchvision.transforms as transform
from PIL import Image
from plyfile import PlyData
from torch.utils.data import Dataset

from .data_structures import (
    DatasetSample,
    GaussianParameters,
    GaussianSample,
    HybridSample,
    ImageSample,
)
from .utils import CustomLogger


def iqa_score(json_path: str, iqa_folder: str, mode: str = 'test') -> list:
    """
    Obtain the iqa score from the json file.
    :param json_path: path to the json file.
    :param iqa_folder: path to the iqa result folder.
    :return: iqa score.
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    if mode == 'train':
        samples = data['train_samples']
    else:
        samples = data['test_samples']
    iqa_scores = []
    for sample in samples:
        filename = os.path.basename(sample['gaussians_path']).split('.')[0]
        seq_folder = os.path.basename(os.path.dirname(sample['gaussians_path']))

        iqa_file = os.path.join(iqa_folder, f'{seq_folder}_{filename}.json')
        assert os.path.exists(iqa_file), f'{iqa_file} does not exist'
        with open(iqa_file, 'r') as f:
            iqa_data = json.load(f)

        views_score = []
        for img in sample['img_paths']:
            img_name = os.path.basename(img).split('.')[0]
            views_score.append(iqa_data["scores"][img_name])

        iqa_scores.append(np.mean(views_score))
    return iqa_scores


def gt_score(json_path: str, gt_scores: dict, mode: str = 'test') -> list:
    """
    Obtain the gt score from the json file.
    :param json_path: path to the json file.
    :param gt_scores: path to the gt score file.
    :return: gt score.
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    if mode == 'train':
        samples = data['train_samples']
    else:
        samples = data['test_samples']
    
    gt_scores_list = []
    for sample in samples:
        filename = os.path.basename(sample['gaussians_path']).split('.')[0]
        seq_folder = os.path.basename(os.path.dirname(sample['gaussians_path']))

        gt_score = gt_scores[f'{seq_folder}_{filename}']
        gt_scores_list.append(gt_score)
    
    return gt_scores_list


class PairedRandomCrop:
    def __init__(self, size: tuple[int, int]) -> None:
        """
        Randomly crop two images to the same size.
        :param size: size of the cropped images.
        """
        self.size = size
    
    def __call__(self, img1: torch.Tensor, img2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Crop two images to the same size.
        :param img1: first image.
        :param img2: second image.
        :return: cropped images.
        """
        i, j, h, w = transform.RandomCrop.get_params(img1, self.size)
        return (transform.functional.crop(img1, i, j, h, w),
                transform.functional.crop(img2, i, j, h, w))


class BaseDataset(Dataset):
    def __init__(self, configs: dict, seed: int, logger: CustomLogger, device: str) -> None:
        """
        Dataset for loading images and 3D Gaussians.
        :param root: path to the root folder of the dataset.
        :param gaussian_folder_folder: folder that contains 3D Gaussians.
        :param image_folder: folder that contains images.
        :param score_file: path to the score file.
        :param num_images: number of images per sample to load.
        :param seed: random seed for reproducibility.
        :param crop_size: size of the cropped images.
        :param iqa_results_folder: folder that contains IQA results.
        :param logger: logger to record information.
        :param device: device to load data.
        """
        self.logger, self.device = logger, device
        self.root = configs['root']
        self.logger.info('\nLoading data from {}...'.format(self.root))

        self.max_sh_degree = 3  # maximum spherical harmonics degree
        self.num_images = configs['num_images']
        self.max_num_gs = 1000  # for debug
        self.crop_size = configs.get('crop_size', None)  # crop size of the images

        # load samples
        gs_folder = os.path.join(self.root, configs['gaussian_folder'])
        img_folder = os.path.join(self.root, configs['image_folder'])
        score_path = os.path.join(self.root, configs['score_file'])
        samples, normalized_gt_scores = self.load_samples(gs_folder, img_folder, score_path,
                                                          configs['rating_scale'], configs['lower_better'])
        samples = sorted(samples, key=lambda x: x.gaussians_path)

        # split samples into train and test sets
        configured_split_file = configs.get('split_file')
        if configured_split_file:
            self.data_split_file = os.path.expanduser(configured_split_file)
            if not os.path.isabs(self.data_split_file):
                self.data_split_file = os.path.join(self.root, self.data_split_file)
            split_folder = os.path.dirname(self.data_split_file)
        else:
            split_folder = os.path.join(self.root, 'data_split')
            self.data_split_file = os.path.join(
                split_folder, f'seed_{seed}_images_{self.num_images}.json'
            )
        os.makedirs(split_folder, exist_ok=True)
        self.train_samples, self.test_samples = self.split_samples(
            samples, normalized_gt_scores, save_path=self.data_split_file)

        self.gt_scores_dict = normalized_gt_scores

        self.iqa_results_folder = os.path.join(configs['root'], configs['iqa_folder'])

    def __len__(self) -> int:
        return len(self.train_samples) if self.training else len(self.test_samples)

    def eval(self) -> None:
        """
        Set the dataset to evaluation mode.
        """
        self.training = False

    def train(self) -> None:
        """
        Set the dataset to training mode.
        """
        self.training = True

    def active_sample(self, idx: int) -> DatasetSample:
        """Return a sample from the currently active split."""
        return self.train_samples[idx] if self.training else self.test_samples[idx]

    def load_image_tensors(self, dataset_sample: DatasetSample) -> tuple[torch.Tensor, torch.Tensor]:
        """Load and optionally crop the rendered/reference image pairs.

        The loop intentionally retains the legacy lookup and crop order so a
        fixed random seed produces the same crops as earlier releases.
        """
        images = []
        ref_images = []
        for img_path in dataset_sample.img_paths:
            image = self.read_image(img_path)
            ref_path_index = dataset_sample.img_paths.index(img_path)
            ref_image = self.read_image(dataset_sample.ref_img_paths[ref_path_index])

            if self.crop_size is not None and self.training:
                paired_cropper = PairedRandomCrop(self.crop_size)
                image, ref_image = paired_cropper(image, ref_image)

            images.append(image)
            ref_images.append(ref_image)

        return torch.stack(images, dim=0), torch.stack(ref_images, dim=0)

    def load_samples(self, gs_folder: str, img_folder: str, score_path: str, rating_scale: tuple[int, int],
                     lower_better: bool) -> tuple[list[DatasetSample], dict]:
        """
        Load 3D Gaussians and rendered images from the dataset.
        :param gs_folder: folder that contains 3D Gaussians.
        :param img_folder: folder that contains images.
        :param score_path: path to the score file.
        :param rating_scale: rating scale of the dataset.
        :param lower_better: whether lower score is better for the dataset.
        :return: list of DatasetSample objects.
        """
        # load paths of 3D Gaussians
        gaussians_paths = {}
        for seq_folder in os.listdir(gs_folder):
            seq_path = os.path.join(gs_folder, seq_folder)
            if not os.path.isdir(seq_path):
                continue
            for file in os.listdir(seq_path):
                if file.endswith('.ply'):
                    file_name = file.split('.')[0]
                    if file_name == 'point_cloud_raw':
                        continue
                    sample_name = f'{seq_folder}_{file_name}'
                    gaussians_paths[sample_name] = os.path.join(seq_path, file)
                    if len(gaussians_paths) >= self.max_num_gs:
                        break
            if len(gaussians_paths) >= self.max_num_gs:
                break

        # read paths of images
        ref_image_paths = {}
        image_paths = {}
        render_img_folder = os.path.join(img_folder, 'renders')
        gt_img_folder = os.path.join(img_folder, 'gt')
        for gaussian_name in gaussians_paths.keys():
            seq, level = gaussian_name.split('_', 1)
            img_folder_path = os.path.join(render_img_folder, seq, level)
            ref_img_folder_path = os.path.join(gt_img_folder, seq)

            images_names = [img for img in os.listdir(ref_img_folder_path)]
            # randomly select `num_images` images from each level
            if len(images_names) > self.num_images:
                images_names = random.sample(images_names, self.num_images)
            
            image_paths[gaussian_name] = [os.path.join(img_folder_path, img_name) for img_name in images_names]
            ref_image_paths[gaussian_name] = [os.path.join(ref_img_folder_path, img_name) for img_name in images_names]
                
        assert len(gaussians_paths) == len(image_paths) == len(ref_image_paths), \
            f'Number of Gaussians ({len(gaussians_paths)}) and images ({len(image_paths)}) do not match!'
        assert gaussians_paths.keys() == image_paths.keys() == ref_image_paths.keys(), \
            f'Gaussians ({gaussians_paths.keys()}) and images ({image_paths.keys()}) do not match!'

        # load score from the csv file
        gt_scores = {}
        with open(score_path, 'r') as f:
            lines = f.readlines()
            for line in lines[1:]:
                line = line.strip().split(',')
                file_name = line[1]
                gt_scores[file_name] = float(line[2])

        # normalize the scores to [0, 1] with lower better
        if lower_better:
            normalized_gt_scores = {name: (score - rating_scale[0]) / (rating_scale[1] - rating_scale[0])
                                    for name, score in gt_scores.items()}
        else:
            # if the mos of the dataset is higher, change the score to lower better
            normalized_gt_scores = {name: 1 - (score - rating_scale[0]) / (rating_scale[1] - rating_scale[0])
                                    for name, score in gt_scores.items()}

        multi_modal_info = [
            DatasetSample(gaussians_path=gaussians_paths[name], img_paths=image_paths[name],
                          ref_img_paths=ref_image_paths[name],
                          score=torch.tensor(gt_scores[name], dtype=torch.float),
                          normalized_score=torch.tensor(normalized_gt_scores[name], dtype=torch.float))
            for name in gaussians_paths.keys()
        ]

        return multi_modal_info, normalized_gt_scores

    def scene_id(self, gaussians_path: str) -> str:
        return os.path.basename(os.path.dirname(gaussians_path))

    def sample_name(self, gaussians_path: str) -> str:
        filename = os.path.basename(gaussians_path).split('.')[0]
        return f'{self.scene_id(gaussians_path)}_{filename}'

    def records_to_samples(self, records: list[dict], normalized_gt_scores: dict
                            ) -> list[DatasetSample]:
        samples = []
        for record in records:
            name = self.sample_name(record['gaussians_path'])
            samples.append(DatasetSample(
                gaussians_path=record['gaussians_path'],
                img_paths=record['img_paths'],
                ref_img_paths=record['ref_img_paths'],
                score=torch.tensor(record['score'], dtype=torch.float),
                normalized_score=torch.tensor(normalized_gt_scores[name], dtype=torch.float),
            ))
        return samples

    def dump_split(self, train_samples: list[DatasetSample], test_samples: list[DatasetSample],
                    save_path: str) -> None:
        with open(save_path, 'w') as f:
            json.dump({
                'train_samples': [{'gaussians_path': sample.gaussians_path,
                                   'img_paths': sample.img_paths,
                                   'ref_img_paths': sample.ref_img_paths,
                                   'score': sample.score.item()} for sample in train_samples],
                'test_samples': [{'gaussians_path': sample.gaussians_path,
                                  'img_paths': sample.img_paths,
                                  'ref_img_paths': sample.ref_img_paths,
                                  'score': sample.score.item()} for sample in test_samples]
            }, f, indent=4)

    def split_samples(self, samples: list[DatasetSample], normalized_gt_scores: dict,
                      save_path: Optional[str]
                      ) -> tuple[list[DatasetSample], list[DatasetSample]]:
        if save_path is not None and os.path.exists(save_path):
            with open(save_path, 'r') as f:
                data = json.load(f)
            train_samples = self.records_to_samples(data['train_samples'], normalized_gt_scores)
            test_samples = self.records_to_samples(data['test_samples'], normalized_gt_scores)
            self.logger.info(f'Loaded data split from {save_path}')
        else:
            samples_by_scene = {}
            for sample in samples:
                scene = self.scene_id(sample.gaussians_path)
                samples_by_scene.setdefault(scene, []).append(sample)

            scenes = list(samples_by_scene.keys())
            random.shuffle(scenes)
            split_idx = int(len(scenes) * 0.8)
            if split_idx == 0:
                train_scenes = scenes
                test_scenes = []
            else:
                train_scenes = scenes[:split_idx]
                test_scenes = scenes[split_idx:]

            train_samples = [sample for scene in train_scenes for sample in samples_by_scene[scene]]
            test_samples = [sample for scene in test_scenes for sample in samples_by_scene[scene]]

            if save_path is not None:
                self.dump_split(train_samples, test_samples, save_path)

        return train_samples, test_samples

    def read_image(self, img_path: str) -> torch.Tensor:
        """
        Read image from the dataset.
        :param img_path: path to the image.
        :return: image tensor.
        """
        return torch.tensor(np.array(Image.open(img_path)).transpose(2, 0, 1) / 255.,
                            dtype=torch.float).clamp_(min=0., max=1.)
    
    def read_Gaussian(self, gs_path: str) -> GaussianParameters:
        """
        Read 3D Gaussian from the dataset.
        :param gs_path: path to the 3D Gaussian.
        :return: 3D Gaussian tensor.
        """
        plydata = PlyData.read(gs_path)
        vertex_data = plydata.elements[0].data

        xyz = np.column_stack([vertex_data['x'], vertex_data['y'], vertex_data['z']])
        opacities = np.asarray(vertex_data["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(vertex_data["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(vertex_data["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(vertex_data["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key=lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names) == 3 * (self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(vertex_data[attr_name])
        # Reshape (N,3*SH_coeffs) to (N, 3, SH_coeffs except DC)
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        features = np.concatenate((features_dc, features_extra), axis=2)  # (N, (degree + 1) ** 2, 3)

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key=lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(vertex_data[attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key=lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(vertex_data[attr_name])

        return GaussianParameters(
            means=xyz,
            scales=scales,
            rotations=rots,
            opacities=opacities,
            shs=features.transpose(0, 2, 1)  # (N, 3, (degree + 1) ** 2) -> (N, (degree + 1) ** 2, 3)
        )
        

class ImageDataset(BaseDataset):
    def __init__(self, configs: dict, seed: int, logger: CustomLogger, device: str) -> None:
        super().__init__(configs, seed, logger, device)
        
        self.img_cache = {}
        self.max_num_imgs = 1000

    def __getitem__(self, idx: int) -> ImageSample:
        """
        Return images of a sample of 3D Gaussians
        :param idx: order of the data.
        :return sample: samples including rendered and gt images of a sample 3D Gaussians.
        """
        dataset_sample = self.active_sample(idx)
        img, ref_img = self.load_image_tensors(dataset_sample)
        score = dataset_sample.normalized_score

        return ImageSample(imgs=img, ref_imgs=ref_img, score=score)

    def read_image(self, img_path: str) -> torch.Tensor:
        """
        Read image from the dataset.
        :param img_path: path to the image.
        :return: image tensor.
        """
        if img_path in self.img_cache:
            return self.img_cache[img_path]
        
        img = BaseDataset.read_image(self, img_path)
        
        if len(self.img_cache) < self.max_num_imgs:  # cache the images
            self.img_cache[img_path] = img
        
        return img


class GaussianDataset(BaseDataset):
    def __init__(self, configs: dict, seed: int, logger: CustomLogger, device: str) -> None:
        super().__init__(configs, seed, logger, device)
        self.max_num_gs = 72
        self.gaussian_cache = {}

        self.voxel_size = configs['voxel_size']
        self.num_key_points = configs['num_key_points']
        self.num_neighbors = configs['num_neighbors']
        self.global_num_points = configs['global_num_points']

    def __getitem__(self, idx: int) -> GaussianSample:
        """
        Return 3D Gaussians and scores.
        :param idx: order of the data.
        :return sample: samples including 3D Gaussians and the gt score.
        """
        dataset_sample = self.active_sample(idx)

        if dataset_sample.gaussians_path in self.gaussian_cache:
            return self.gaussian_cache[dataset_sample.gaussians_path]
        else:
            gaussian = self.read_Gaussian(dataset_sample.gaussians_path)
            gaussian = self.voxelize(gaussian, self.voxel_size)
            shs = gaussian.shs.reshape(gaussian.shs.shape[0], -1)
            features = np.concatenate([gaussian.opacities, shs, gaussian.scales, gaussian.rotations],
                                      axis=-1)

            # 1) local patches
            neighbors = self.local_sampling(gaussian.means, self.num_key_points, self.num_neighbors)
            all_positions = gaussian.means[neighbors]
            all_features = features[neighbors]

            # 2) global gs
            indices = self.global_sampling(gaussian.means, self.global_num_points)
            global_positions = gaussian.means[indices]
            global_features = features[indices]

            score = dataset_sample.normalized_score

            sample = GaussianSample(local_positions=torch.from_numpy(all_positions).contiguous(),
                                    local_features=torch.from_numpy(all_features).contiguous(),
                                    global_positions=torch.from_numpy(global_positions).contiguous(),
                                    global_features=torch.from_numpy(global_features).contiguous(),
                                    score=score)
            
            if len(self.gaussian_cache) < self.max_num_gs:
                self.gaussian_cache[dataset_sample.gaussians_path] = sample
            
            return sample
    
    def read_Gaussian(self, gs_path: str) -> GaussianParameters:
        """
        Read 3D Gaussian from the dataset.
        :param gs_path: path to the 3D Gaussian.
        :return: 3D Gaussian tensor.
        """
        if gs_path in self.gaussian_cache:
            return self.gaussian_cache[gs_path]
        
        gaussian = BaseDataset.read_Gaussian(self, gs_path)
        return gaussian

    def voxelize(self, gs: GaussianParameters, voxel_size: int) -> GaussianParameters:
        """
        Voxelize the 3D Gaussians.
        :param gs: 3D Gaussians.
        :return: 3D Gaussians with voxelized means.
        """
        # move the center of the Gaussian to the origin
        coords = gs.means
        coords -= coords.min(0)
        
        # scale the coordinates to the voxel size
        scale = 1 / voxel_size
        coords *= scale
        quantized_coords = np.floor(coords)
        indices, inverse_indices, duplicate_indices = self.remove_duplicate(quantized_coords)

        # update Gaussian parameters
        gs.means = quantized_coords[indices]
        gs.opacities = gs.opacities[indices]
        gs.shs = gs.shs[indices]
        gs.scales = gs.scales[indices]
        gs.rotations = gs.rotations[indices]

        return gs

    def local_sampling(self, positions: np.ndarray, num_key_points: int, num_neighbors: int) -> np.ndarray:
        """
        Sample the positions of the 3D Gaussians.
        :param positions: 3D Gaussians positions.
        :param num_key_points: number of key points to sample.
        :param num_neighbors: number of neighbors to sample.
        :return: indices of neighbors of sampled key points.
        """
        if len(positions) < 80000:
            assert len(positions) >= num_key_points * num_neighbors, \
                f'Not enough points to sample {num_key_points * num_neighbors} points, ' \
                f'only {len(positions)} points available.'
            indices = fpsample.bucket_fps_kdline_sampling(positions, num_key_points * num_neighbors, h=7)
            return indices
        else:
            candidate_indices = fpsample.bucket_fps_kdline_sampling(positions, num_key_points * 3, h=7)
            
            assigned = np.zeros(len(positions), dtype=bool)
            valid_key_points = []
            neighbors_list = []

            kdtree = o3d.geometry.KDTreeFlann(positions.T)
            for i, point_idx in enumerate(candidate_indices):
                # break if find enough key points
                if len(valid_key_points) >= num_key_points:
                    break
                
                # continue if the point is already assigned
                if assigned[point_idx]:
                    continue

                [_, idx, _] = kdtree.search_knn_vector_3d(query=positions[point_idx], knn=int(num_neighbors * 1.5))

                neighbor_set = [point_idx]  # add the key point itself
                assigned[point_idx] = True  # assign the key point itself
                for j in idx:
                    if len(neighbor_set) >= num_neighbors:
                        break
                    if not assigned[j]:
                        neighbor_set.append(j)
                        assigned[j] = True

                # check if enough neighbors are found
                if len(neighbor_set) == num_neighbors:
                    valid_key_points.append(point_idx)
                    neighbors_list.append(np.array(neighbor_set, dtype=int))
                else:
                    # if not enough neighbors are found, remove the key point
                    for j in neighbor_set:
                        assigned[j] = False

            assert len(valid_key_points) == num_key_points, f'Cannot find enough key points, ' \
                f'only {len(valid_key_points)} key points found.'
        
            return np.concatenate(neighbors_list)

    def global_sampling(self, positions: np.ndarray, num_points: int) -> np.ndarray:
        """
        Sample the positions of the 3D Gaussians.
        :param positions: 3D Gaussians positions.
        :param num_points: number of points to sample.
        :return: indices of sampled points.
        """
        idx = fpsample.bucket_fps_kdline_sampling(positions, num_points, h=7)
        return idx

    def farthest_point_sample(self, xyz: np.ndarray, npoint: int) -> np.ndarray:
        """
        Farthest point sampling implementation in NumPy.
        :param xyz: pointcloud data, [B, N, 3]
        :param npoint: number of samples
        :return: sampled pointcloud index, [B, npoint]
        """
        N, C = xyz.shape
        centroids = np.zeros(npoint, dtype=np.int64)
        distance = np.ones(N) * 1e10
        farthest = np.random.randint(0, N)
        
        for i in range(npoint):
            centroids[i] = farthest
            centroid = xyz[farthest, :]
            dist = np.sum((xyz - centroid) ** 2, axis=-1)
            distance = np.minimum(distance, dist)
            farthest = np.argmax(distance)
        return centroids

    def remove_duplicate(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Remove duplicate points and return their indices and inverse indices.
        :param points: array of points.
        :return: indices of unique points and inverse indices for reconstruction.
        """
        key = self.ravel_hash_vec(points)
        _, indices, inverse_indices = np.unique(key, return_index=True, return_inverse=True)

        all_indices = np.arange(len(key))
        duplicate_indices = np.setdiff1d(all_indices, indices)
        return indices, inverse_indices, duplicate_indices

    def ravel_hash_vec(self, arr: np.ndarray) -> np.ndarray:
        """
        Ravel the coordinates after subtracting the min coordinates.
        """
        assert arr.ndim == 2
        arr = arr.copy()
        arr -= arr.min(0)
        arr = arr.astype(np.uint64, copy=False)
        arr_max = arr.max(0).astype(np.uint64) + 1

        keys = np.zeros(arr.shape[0], dtype=np.uint64)
        # Fortran style indexing
        for j in range(arr.shape[1] - 1):
            keys += arr[:, j]
            keys *= arr_max[j + 1]
        keys += arr[:, -1]
        return keys

                        
class HybridDataset(GaussianDataset):
    def __init__(self, configs: dict, seed: int, logger: CustomLogger, device: str) -> None:
        super().__init__(configs, seed, logger, device)
        self.img_cache = {}
        self.max_num_imgs = 1000

    def __getitem__(self, idx: int) -> HybridSample:
        """
        Return 3D Gaussians and scores.
        :param idx: order of the data.
        :return sample: samples including 3D Gaussians and the gt score.
        """
        dataset_sample = self.active_sample(idx)

        # load images
        img, ref_img = self.load_image_tensors(dataset_sample)
        score = dataset_sample.normalized_score

        if dataset_sample.gaussians_path in self.gaussian_cache:
            return self.gaussian_cache[dataset_sample.gaussians_path]
        else:
            gaussian = self.read_Gaussian(dataset_sample.gaussians_path)
            gaussian = self.voxelize(gaussian, self.voxel_size)
            shs = gaussian.shs.reshape(gaussian.shs.shape[0], -1)
            features = np.concatenate([gaussian.opacities, shs, gaussian.scales, gaussian.rotations],
                                      axis=-1)

            # 1) local patches
            neighbors = self.local_sampling(gaussian.means, self.num_key_points, self.num_neighbors)
            all_positions = gaussian.means[neighbors]
            all_features = features[neighbors]

            # 2) global gs
            indices = self.global_sampling(gaussian.means, self.global_num_points)
            global_positions = gaussian.means[indices]
            global_features = features[indices]

            sample = HybridSample(imgs=img, ref_imgs=ref_img,
                                  local_positions=torch.from_numpy(all_positions).contiguous(),
                                  local_features=torch.from_numpy(all_features).contiguous(),
                                  global_positions=torch.from_numpy(global_positions).contiguous(),
                                  global_features=torch.from_numpy(global_features).contiguous(),
                                  score=score)
            
            if len(self.gaussian_cache) < self.max_num_gs:
                self.gaussian_cache[dataset_sample.gaussians_path] = sample
            
            return sample
    
    def voxelize(self, gs: GaussianParameters, voxel_size: int) -> GaussianParameters:
        """
        Voxelize the 3D Gaussians.
        :param gs: 3D Gaussians.
        :return: 3D Gaussians with voxelized means.
        """
        # move the center of the Gaussian to the origin
        coords = gs.means
        coords -= coords.min(0)
        
        # scale the coordinates to the voxel size
        scale = 1 / voxel_size
        coords *= scale
        quantized_coords = np.floor(coords)
        indices, inverse_indices, duplicate_indices = self.remove_duplicate(quantized_coords)

        # update Gaussian parameters
        gs.means = gs.means[indices]
        gs.opacities = gs.opacities[indices]
        gs.shs = gs.shs[indices]
        gs.scales = gs.scales[indices]
        gs.rotations = gs.rotations[indices]

        return gs

    def read_image(self, img_path: str) -> torch.Tensor:
        """
        Read image from the dataset.
        :param img_path: path to the image.
        :return: image tensor.
        """
        if img_path in self.img_cache:
            return self.img_cache[img_path]
        
        img = BaseDataset.read_image(self, img_path)
        
        if len(self.img_cache) < self.max_num_imgs:  # cache the images
            self.img_cache[img_path] = img
        
        return img



        
        
        
        
        
