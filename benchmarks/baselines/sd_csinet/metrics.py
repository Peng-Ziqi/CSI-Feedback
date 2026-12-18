from __future__ import annotations

import math

import torch


def nmse_per_sample(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    numerator = torch.sum((pred - target).square(), dim=(1, 2, 3, 4))
    denominator = torch.sum(target.square(), dim=(1, 2, 3, 4)) + eps
    return numerator / denominator


def temporal_consistency_error(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    pred_diff = pred[:, 1:] - pred[:, :-1]
    target_diff = target[:, 1:] - target[:, :-1]
    numerator = torch.sum((pred_diff - target_diff).square(), dim=(1, 2, 3, 4))
    denominator = torch.sum(target_diff.square(), dim=(1, 2, 3, 4)) + eps
    return numerator / denominator


def linear_to_db(value: float, eps: float = 1e-12) -> float:
    return 10.0 * math.log10(float(value) + eps)
