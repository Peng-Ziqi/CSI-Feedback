from __future__ import annotations

import math

import torch
import torch.nn.functional as F


@torch.no_grad()
def local_self_information(
    x: torch.Tensor,
    padding_mode: str = 'replicate',
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Paper Eq. (5), vectorized.

    Args:
        x: [B, T, C, H, W], C=2 (real/imag).
        padding_mode: boundary rule is not specified by the paper; configurable.

    Returns:
        I: [B, T, C, H, W], float32.

    Each real/imag map is processed independently. For every pixel p_j we use
    the 3x3 neighborhood (9 pixels, including itself):

        I_j = -log2( (1/9) sum_r 1/sqrt(2*pi) * exp(-|p_j-p'_jr|^2/2) ).
    """
    if x.ndim != 5:
        raise ValueError(f'Expected [B,T,C,H,W], got {tuple(x.shape)}')
    B, T, C, H, W = x.shape
    if C != 2:
        raise ValueError(f'Paper formulation expects C=2 real/imag channels, got C={C}')

    z = x.detach().float().reshape(B * T * C, 1, H, W)
    if padding_mode in {'replicate', 'reflect', 'circular'}:
        z_pad = F.pad(z, (1, 1, 1, 1), mode=padding_mode)
    elif padding_mode == 'constant':
        z_pad = F.pad(z, (1, 1, 1, 1), mode='constant', value=0.0)
    else:
        raise ValueError(f'Unsupported padding_mode={padding_mode!r}')

    # [B*T*C, 9, H*W] -> [B*T*C, 9, H, W]
    nbr = F.unfold(z_pad, kernel_size=3, stride=1).view(B * T * C, 9, H, W)
    diff2 = (nbr - z).square()
    gaussian = torch.exp(-0.5 * diff2) / math.sqrt(2.0 * math.pi)
    prob = gaussian.mean(dim=1)
    info = -torch.log2(prob.clamp_min(eps))
    return info.view(B, T, C, H, W)
