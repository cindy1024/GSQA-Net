from __future__ import annotations

from collections import OrderedDict
from typing import Optional

import torch
import torch.nn as nn
from pyiqa.archs.arch_util import get_url_from_name, load_pretrained_network
from pyiqa.losses import MSELoss, NiNLoss, PLCCLoss
from torchvision import models

from ..common import freeze_model

from .basic_2d import L2pooling, PKDLoss

default_model_urls = {'url': get_url_from_name('DISTS_weights-f5e65c96.pth')}


class BasicRole(nn.Module):
    def __init__(self, reused_index: int, channel_list: list[int]) -> None:
        """
        Initialize the model for teacher or student for image quality assessment.
        :param reused_index: index of the stage to be reused
        """
        super(BasicRole, self).__init__()

        assert 1 <= reused_index <= 4, f"reused_index should be between 1 and 5, but got {reused_index}"

        self.channel_list = channel_list

        stages = self.load_vgg(reused_index)
        # stage 0 to 3 as backbone, stage 4 to 5 as predictor
        self.backbone = nn.Sequential(*stages[:reused_index])
        self.mid_activation = nn.ReLU(inplace=False)
        self.mid_pooling = L2pooling(channels=self.channel_list[reused_index])
        self.predictor = nn.Sequential(*stages[reused_index:])

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, -1, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, -1, 1, 1))

        # mean and std from the ImageNet dataset
        self.register_parameter('alpha', nn.Parameter(torch.randn(1, sum(self.channel_list), 1, 1)))
        self.register_parameter('beta', nn.Parameter(torch.randn(1, sum(self.channel_list), 1, 1)))
        assert isinstance(self.alpha, nn.Parameter) and isinstance(self.beta, nn.Parameter)
        self.alpha.data.normal_(0.1, 0.01)
        self.beta.data.normal_(0.1, 0.01)

        # load alpha and beta
        load_pretrained_network(self, default_model_urls['url'], False)

    def forward(self, x: torch.Tensor, y: torch.Tensor, mid_output: bool = False
                ) -> tuple[tuple, tuple]:
        """
        Forward pass for the teacher model.
        :param x: input image tensor.
        :param y: reference image tensor.
        :param mid_output: whether to output the mid feature maps.
        :return: standardized image and feature maps from each stage for input and reference images.
        """
        return self.forward_single(x, mid_output), self.forward_single(y, mid_output)

    def forward_single(self, x: torch.Tensor, mid_output: bool = False
                       ) -> tuple[list[torch.Tensor], Optional[torch.Tensor]]:
        """
        Forward pass for the teacher model.
        :param x: input image tensor.
        :param mid_output: whether to output the mid feature maps.
        :return: standardized image and feature maps from each stage, and mid output for cross prediction.
        """
        mid_features = None
        outputs = [x]

        h = (x - self.mean) / self.std

        h = self.backbone[0](h)
        outputs.append(h)
        h = self.backbone[1](h)
        outputs.append(h)

        h = self.backbone[2](h)
        if mid_output:
            mid_features = h
        h = self.mid_activation(h)
        outputs.append(h)
        h = self.mid_pooling(h)

        h = self.predictor[0](h)
        outputs.append(h)
        h = self.predictor[1](h)
        outputs.append(h)

        return outputs, mid_features

    def load_vgg(self, reused_index: int) -> list[nn.Sequential]:
        """
        Load the VGG16 model and split it into different stages.
        :param reused_index: index of the stage to be reused
        :return: list of stages.
        """
        vgg_pretrained_features = models.vgg16(weights='IMAGENET1K_V1').features
        assert isinstance(vgg_pretrained_features, nn.Sequential)

        stages_list = [
            [0, 4], [5, 9], [10, 16], [17, 23], [24, 30]
        ]
        
        stages = []
        for index in range(len(stages_list)):
            stage = nn.Sequential()
            start, end = stages_list[index]

            if index != 0 and index != reused_index:
                # add L2 pooling layer
                stage.add_module(str(start - 1), L2pooling(channels=self.channel_list[index]))

            if index + 1 == reused_index:
                end = end - 1
            
            for x in range(start, end):
                stage.add_module(str(x), vgg_pretrained_features[x])
            
            stages.append(stage)
        
        return stages
    
    def similarity(self, feats_x: list[torch.Tensor], feats_y: list[torch.Tensor]) -> torch.Tensor:
        """
        Compute the similarity between two sets of features.
        :param feats_x: list of feature maps from distorted image.
        :param feats_y: list of feature maps from reference image.
        :return: similarity score.
        """
        dist1 = 0
        dist2 = 0
        c1 = 1e-6
        c2 = 1e-6

        assert isinstance(self.alpha, nn.Parameter) and isinstance(self.beta, nn.Parameter)
        w_sum = self.alpha.sum() + self.beta.sum()
        alpha = torch.split(self.alpha / w_sum, self.channel_list, dim=1)
        beta = torch.split(self.beta / w_sum, self.channel_list, dim=1)
        for k in range(len(self.channel_list)):
            x_mean = feats_x[k].mean([2, 3], keepdim=True)
            y_mean = feats_y[k].mean([2, 3], keepdim=True)
            S1 = (2 * x_mean * y_mean + c1) / (x_mean**2 + y_mean**2 + c1)
            dist1 = dist1 + (alpha[k] * S1).sum(1, keepdim=True)

            x_var = ((feats_x[k] - x_mean) ** 2).mean([2, 3], keepdim=True)
            y_var = ((feats_y[k] - y_mean) ** 2).mean([2, 3], keepdim=True)
            xy_cov = (feats_x[k] * feats_y[k]).mean(
                [2, 3], keepdim=True
            ) - x_mean * y_mean
            S2 = (2 * xy_cov + c2) / (x_var + y_var + c2)
            dist2 = dist2 + (beta[k] * S2).sum(1, keepdim=True)

        score = 1 - (dist1 + dist2)

        return score.squeeze(-1).squeeze(-1)

    def predict(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Predict a score without changing the module's train/eval mode.
        :param x: input image tensor.
        :param y: reference image tensor.
        :return: predicted score.
        """
        outputs_x, outputs_y = self.forward(x, y)

        # get the feature maps and mid feature maps before relu and pooling
        features_x, _ = outputs_x
        features_y, _ = outputs_y

        # compute scores
        score = self.similarity(features_x, features_y)

        return score

    def legacy_predict(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compatibility alias for the legacy mode-preserving inference path."""
        return self.predict(x, y)
    
class Teacher(BasicRole):
    def __init__(self, reused_index: int, channel_list: list[int]) -> None:
        """
        Initialize the teacher model for image quality assessment.
        """
        super(Teacher, self).__init__(reused_index, channel_list)

        # Freeze the parameters of the DISTS model
        freeze_model(self.backbone)
        freeze_model(self.predictor)

        # freeze self.alpha and self.beta
        assert isinstance(self.alpha, nn.Parameter) and isinstance(self.beta, nn.Parameter)
        self.alpha.requires_grad = False
        self.beta.requires_grad = False
    
    def similarity_single(self, feats_x: torch.Tensor, feats_y: torch.Tensor, stage_index: int) -> torch.Tensor:
        """
        Compute the similarity between two features.
        :param feats_x: feature maps from distorted image.
        :param feats_y: feature maps from reference image.
        :param stage_index: index of the stage of feature maps.
        :return: similarity score.
        """
        dist1 = 0
        dist2 = 0
        c1 = 1e-6
        c2 = 1e-6

        assert isinstance(self.alpha, nn.Parameter) and isinstance(self.beta, nn.Parameter)
        w_sum = self.alpha.sum() + self.beta.sum()
        alpha = torch.split(self.alpha / w_sum, self.channel_list, dim=1)
        beta = torch.split(self.beta / w_sum, self.channel_list, dim=1)
        k = stage_index

        x_mean = feats_x.mean([2, 3], keepdim=True)
        y_mean = feats_y.mean([2, 3], keepdim=True)
        S1 = (2 * x_mean * y_mean + c1) / (x_mean**2 + y_mean**2 + c1)
        dist1 = dist1 + (alpha[k] * S1).sum(1, keepdim=True)

        x_var = ((feats_x - x_mean) ** 2).mean([2, 3], keepdim=True)
        y_var = ((feats_y - y_mean) ** 2).mean([2, 3], keepdim=True)
        xy_cov = (feats_x * feats_y).mean(
            [2, 3], keepdim=True
        ) - x_mean * y_mean
        S2 = (2 * xy_cov + c2) / (x_var + y_var + c2)
        dist2 = dist2 + (beta[k] * S2).sum(1, keepdim=True)

        score = 1 - (dist1 + dist2)

        return score.squeeze(-1).squeeze(-1)


class Student(BasicRole):
    def __init__(self, reused_index: int, channel_list: list[int]) -> None:
        """
        Initialize the student model for image quality assessment.
        """
        super(Student, self).__init__(reused_index, channel_list)


class ImageQA(nn.Module):
    def __init__(self, mos_loss: str, metric_loss: Optional[str], feature_distillation: bool = False) -> None:
        """
        Initialize the image quality assessment model using distillation.
        """
        super(ImageQA, self).__init__()

        self.reused_index = 3
        self.channel_list = [3, 64, 128, 256, 512, 512]

        self.teacher = Teacher(reused_index=self.reused_index, channel_list=self.channel_list)
        self.student = Student(reused_index=self.reused_index, channel_list=self.channel_list)

        # check if values of parameters from teacher and student are the same
        for name, param in self.teacher.named_parameters():
            if name in self.student.state_dict():
                assert torch.equal(param, self.student.state_dict()[name]), f"Parameters {name} are not equal"
            else:
                raise ValueError(f"Parameter {name} not found in student model")
        
        # param values are the same
        assert isinstance(self.student.alpha, nn.Parameter) and isinstance(self.student.beta, nn.Parameter)
        assert isinstance(self.teacher.alpha, nn.Parameter) and isinstance(self.teacher.beta, nn.Parameter)
        assert torch.equal(self.student.alpha, self.teacher.alpha), f"Parameters {name} are not equal"
        assert torch.equal(self.student.beta, self.teacher.beta), f"Parameters {name} are not equal"

        self.teacher_score_scale = nn.Parameter(torch.randn(1), requires_grad=True)
        self.teacher_score_scale.data.normal_(5, 1)

        self.student_score_scale = nn.Parameter(torch.randn(1), requires_grad=True)
        self.student_score_scale.data.normal_(5, 1)

        self.reused_score_scale = nn.Parameter(torch.randn(1), requires_grad=True)
        self.reused_score_scale.data.normal_(5, 1)

        self.mos_loss = MSELoss() if mos_loss == 'MSE' else MSELoss()
        if metric_loss is not None:
            self.metric_loss = NiNLoss() if metric_loss == 'NiN' else PLCCLoss()
        if feature_distillation:
            self.pkd_loss = PKDLoss()

    def forward(self, batch_x: torch.Tensor, batch_y: torch.Tensor, batch_gt_score: torch.Tensor
                ) -> dict[str, torch.Tensor]:
        """
        Forward pass for image quality assessment.
        :param x: input image tensor.
        :param y: reference image tensor.
        :param gt_score: ground truth score.
        :return: loss dictionary.
        """
        assert len(batch_x.shape) == len(batch_y.shape) == 5, "Batched input tensors should be 5D."

        loss = OrderedDict()
        for i in range(len(batch_x)):
            loss_i = self.forward_single(batch_x[i], batch_y[i], batch_gt_score[i])
            for key, value in loss_i.items():
                if key in loss:
                    loss[key] += value
                else:
                    loss[key] = value

        return loss

    def forward_single(self, x: torch.Tensor, y: torch.Tensor, gt_score: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Forward pass of a single sample for image quality assessment.
        :param x: input image tensor.
        :param y: reference image tensor.
        :param gt_score: ground truth score.
        :return: loss dictionary.
        """
        t_outputs_x, t_outputs_y = self.teacher(x, y, mid_output=True)
        s_outputs_x, s_outputs_y = self.student(x, y, mid_output=True)

        # get the feature maps and mid feature maps before relu and pooling
        t_features_x, t_mid_feats_x = t_outputs_x
        t_features_y, t_mid_feats_y = t_outputs_y
        s_features_x, s_mid_feats_x = s_outputs_x
        s_features_y, s_mid_feats_y = s_outputs_y

        # knowledge distillate by cross head
        reused_features_x, reused_features_y = self.reuse_teacher_predictor(
            t_mid_feats_x, t_mid_feats_y, s_mid_feats_x, s_mid_feats_y,
            s_features_x, s_features_y, module=self.teacher)

        # compute dists scores
        teacher_dists_score = self.teacher.similarity(t_features_x, t_features_y)
        student_dists_score = self.student.similarity(s_features_x, s_features_y)
        reused_dists_score = self.teacher.similarity(reused_features_x, reused_features_y)

        teacher_dists_score = teacher_dists_score * self.teacher_score_scale
        student_dists_score = student_dists_score * self.student_score_scale
        reused_dists_score = reused_dists_score * self.reused_score_scale

        loss = self.loss(teacher_dists_score, student_dists_score,
                         reused_dists_score, gt_score,
                         [t_features_x[1:], t_features_y[1:]], [s_features_x[1:], s_features_y[1:]])

        return loss

    def predict(self, batch_x: torch.Tensor, batch_y: torch.Tensor) -> torch.Tensor:
        """
        Predict scores without changing the module's train/eval mode.
        :param x: input image tensor.
        :param y: reference image tensor.
        :return: predicted score.
        """
        x = batch_x.squeeze(0)
        y = batch_y.squeeze(0)
        assert len(x.shape) == len(y.shape) == 4, "Input tensors should be 4D."
        student_score = self.student.predict(x, y)
        student_score = student_score * self.student_score_scale
        return student_score

    def legacy_predict(self, batch_x: torch.Tensor, batch_y: torch.Tensor) -> torch.Tensor:
        """Compatibility alias for the legacy mode-preserving inference path."""
        return self.predict(batch_x, batch_y)

    def reuse_teacher_predictor(
            self, teacher_x: torch.Tensor, teacher_y: torch.Tensor, student_x: torch.Tensor, student_y: torch.Tensor,
            s_features_x: torch.Tensor, s_features_y: torch.Tensor, module: Teacher) -> tuple[list, list]:
        """
        Reuse the teacher predictor for intermediate prediction from the student model.
        :param teacher_x: teacher mid feature maps from distorted image.
        :param teacher_y: teacher mid feature maps from reference image.
        :param student_x: student mid feature maps from distorted image.
        :param student_y: student mid feature maps from reference image.
        :param s_features_x: list of student feature maps from distorted image.
        :param s_features_y: list of student feature maps from reference image.
        :param module: the module containing the branches for multi-scale convolution.
        :return: list of predicted feature maps from distorted image and reference image.
        """
        reused_features_x, reused_features_y = [], []

        reused_features_x.append(s_features_x[0])
        reused_features_y.append(s_features_y[0])

        reused_features_x.append(s_features_x[1])
        reused_features_y.append(s_features_y[1])

        reused_features_x.append(s_features_x[2])
        reused_features_y.append(s_features_y[2])
        
        reused_x = self.align_scale(student_x, teacher_x)
        reused_y = self.align_scale(student_y, teacher_y)

        # activate the intermediate features
        reused_x = module.mid_activation(reused_x)
        reused_features_x.append(reused_x)
        reused_x = module.mid_pooling(reused_x)

        reused_y = module.mid_activation(reused_y)
        reused_features_y.append(reused_y)
        reused_y = module.mid_pooling(reused_y)

        reused_x = module.predictor[0](reused_x)
        reused_features_x.append(reused_x)
        reused_y = module.predictor[0](reused_y)
        reused_features_y.append(reused_y)

        reused_x = module.predictor[1](reused_x)
        reused_features_x.append(reused_x)
        reused_y = module.predictor[1](reused_y)
        reused_features_y.append(reused_y)

        return reused_features_x, reused_features_y
    
    def loss(self, t_score: torch.Tensor, s_score: torch.Tensor, reused_score: torch.Tensor, gt_score: torch.Tensor,
             t_feats: list, s_feats: list) -> dict[str, torch.Tensor]:
        """
        Compute the loss for the model.
        :param t_score: teacher predicted score.
        :param s_score: student predicted score.
        :param reused_score: reused teacher predicted score.
        :param gt_score: ground truth score.
        :param t_feats: list of teacher feature maps.
        :param s_feats: list of student feature maps.
        :return: loss dictionary.
        """
        loss = OrderedDict()
        
        # obtain mean score
        t_score = t_score.mean()
        s_score = s_score.mean()
        reused_score = reused_score.mean()

        gt_score = gt_score.squeeze()
        t_score = t_score.squeeze()
        s_score = s_score.squeeze()
        reused_score = reused_score.squeeze()

        # compute the loss between the gt score and the student predicted score
        loss['mos_student'] = self.mos_loss(s_score, gt_score)
        if hasattr(self, 'metric_loss'):
            loss['metric_student'] = self.metric_loss(s_score, gt_score)

        # compute the cross knowledge distillation loss between the teacher score and the cross predicted score
        loss['mos_reuse'] = self.mos_loss(reused_score, t_score)
        if hasattr(self, 'metric_loss'):
            loss['metric_reuse'] = self.metric_loss(reused_score, t_score)
        
        # compute the loss between the teacher score and the student predicted score
        loss['mos_student_teacher'] = self.mos_loss(s_score, t_score)
        if hasattr(self, 'metric_loss'):
            loss['metric_student_teacher'] = self.metric_loss(s_score, t_score)

        if hasattr(self, 'pkd_loss'):
            # compute the feature distillation loss between the teacher feature maps and the student feature maps
            pkd_loss_x = torch.zeros(len(s_feats[0]), device=s_feats[0][0].device)
            pkd_loss_y = torch.zeros(len(s_feats[0]), device=s_feats[0][0].device)
            for i in range(len(s_feats[0])):
                pkd_loss_x[i] = self.pkd_loss(s_feats[0][i], t_feats[0][i])
                pkd_loss_y[i] = self.pkd_loss(s_feats[1][i], t_feats[1][i])
            
            loss['feature'] = (pkd_loss_x + pkd_loss_y).mean()

        return loss

    def align_scale(self, teacher_feats: torch.Tensor, student_feats: torch.Tensor) -> torch.Tensor:
        """
        Align the scale of student feature maps to teacher feature maps.
        :param teacher_feats: teacher feature maps.
        :param student_feats: student feature maps.
        :return: aligned feature maps.
        """
        N, C, H, W = student_feats.size()
        # normalize student feature
        student_feats = student_feats.permute(1, 0, 2, 3).reshape(C, -1)
        student_mean = student_feats.mean(dim=-1, keepdim=True)
        student_std = student_feats.std(dim=-1, keepdim=True)
        student_feats = (student_feats - student_mean) / (student_std + 1e-6)

        # normalize teacher feature
        teacher_feats = teacher_feats.permute(1, 0, 2, 3).reshape(C, -1)
        teacher_mean = teacher_feats.mean(dim=-1, keepdim=True)
        teacher_std = teacher_feats.std(dim=-1, keepdim=True)

        student_feats = student_feats * teacher_std + teacher_mean

        return student_feats.reshape(C, N, H, W).permute(1, 0, 2, 3)
