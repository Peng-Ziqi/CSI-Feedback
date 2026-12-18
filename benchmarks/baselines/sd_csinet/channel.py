from __future__ import annotations

import torch
import torch.nn as nn


class AWGNFeedbackChannel(nn.Module):
    """
    Power-normalized AWGN feedback channel for sequence codewords.

    The existing project normalizes latent vectors to unit average power and
    then adds Gaussian noise with variance 1 / SNR_linear. For SD-CsiNet the
    codeword is [B,T,M], so the normalization is applied over all transmitted
    symbols of each sequence.
    """

    @staticmethod
    def _snr_to_tensor(snr_db, batch_size: int, device: torch.device) -> torch.Tensor:
        if isinstance(snr_db, (float, int)):
            return torch.full((batch_size, 1), float(snr_db), device=device)
        if not torch.is_tensor(snr_db):
            raise TypeError(f"Unsupported snr_db type: {type(snr_db)}")
        snr_db = snr_db.to(device=device, dtype=torch.float32)
        if snr_db.ndim == 0:
            return snr_db.view(1, 1).expand(batch_size, 1)
        if snr_db.ndim == 1:
            return snr_db.view(-1, 1)
        return snr_db

    @staticmethod
    def power_normalize(z: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        flat = z.reshape(z.size(0), -1)
        power = torch.mean(flat.square(), dim=1, keepdim=True)
        scale = torch.rsqrt(power + eps).view(z.size(0), *([1] * (z.ndim - 1)))
        return z * scale

    def forward(self, z: torch.Tensor, snr_db) -> torch.Tensor:
        snr = self._snr_to_tensor(snr_db, z.size(0), z.device)
        while snr.ndim < z.ndim:
            snr = snr.unsqueeze(-1)
        snr_linear = torch.pow(10.0, snr / 10.0)
        noise_std = torch.sqrt(1.0 / snr_linear)
        return self.power_normalize(z) + torch.randn_like(z) * noise_std


class SDCsiNetAWGNWrapper(nn.Module):
    """SD-CsiNet encoder -> AWGN feedback -> SD-CsiNet decoder."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.channel = AWGNFeedbackChannel()

    @property
    def code_dim(self) -> int:
        return int(self.model.code_dim)

    def encode(self, x: torch.Tensor, return_aux: bool = False):
        return self.model.encode(x, return_aux=return_aux)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.model.decode(z)

    def forward(self, x: torch.Tensor, snr_db, return_aux: bool = False):
        if return_aux:
            z, aux = self.model.encode(x, return_aux=True)
            z_noisy = self.channel(z, snr_db=snr_db)
            y = self.model.decode(z_noisy)
            aux = dict(aux)
            aux["latent_abs_mean"] = float(z.detach().abs().mean().item())
            aux["latent_std"] = float(z.detach().float().std(unbiased=False).item())
            aux["code_shape"] = tuple(z.shape)
            return y, aux
        z = self.model.encode(x)
        return self.model.decode(self.channel(z, snr_db=snr_db))
