from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from .self_information import local_self_information


def count_parameters(module: nn.Module, trainable_only: bool = True) -> int:
    params = module.parameters()
    if trainable_only:
        params = (p for p in params if p.requires_grad)
    return sum(p.numel() for p in params)


def _conv3d_bn_lrelu(in_ch, out_ch, kernel, padding, slope=0.3):
    return nn.Sequential(
        nn.Conv3d(in_ch, out_ch, kernel_size=kernel, stride=1, padding=padding, bias=True),
        nn.BatchNorm3d(out_ch),
        nn.LeakyReLU(slope, inplace=True),
    )


class SFModule(nn.Module):
    """
    Self-information Transformation (SF) module.

    Paper-supported structure:
      input [B,T,2,H,W]
      feature path: Conv3d 2->64, k=(1,3,3), BN, LReLU
      index path: Eq.(5) -> frozen mapping Conv2d -> BN -> LReLU -> threshold mask
      mask feature maps -> restoration Conv3d 64->2, k=(1,3,3), BN, LReLU

    Paper ambiguity retained as config:
      - Fig.1 mapping conv: 64 x 1 x 1
      - prose mapping conv: 64 x 3 x 3
      - threshold Y and mapping filter values are not reported.
    """
    def __init__(self, cfg: dict, slope: float = 0.3):
        super().__init__()
        self.cfg = cfg
        self.enabled = bool(cfg.get('enabled', True))
        self.feature_channels = int(cfg.get('feature_channels', 64))
        self.padding_mode = str(cfg.get('self_info_padding', 'replicate'))
        self.threshold_mode = str(cfg.get('threshold_mode', 'fixed'))
        self.keep_ratio = float(cfg.get('keep_ratio', 0.5))
        if not (0.0 < self.keep_ratio <= 1.0):
            raise ValueError(f'keep_ratio must be in (0,1], got {self.keep_ratio}')

        self.feature_extract = _conv3d_bn_lrelu(
            2, self.feature_channels, kernel=(1, 3, 3), padding=(0, 1, 1), slope=slope
        )

        k = int(cfg.get('mapping_kernel', 1))
        if k not in (1, 3):
            raise ValueError('mapping_kernel must be 1 or 3 for the paper ambiguity study.')
        self.mapping_kernel = k
        self.mapping = nn.Conv2d(
            2, self.feature_channels, kernel_size=k, padding=k // 2, bias=False
        )
        self._init_frozen_mapping(str(cfg.get('mapping_init', 'frozen_kaiming')), int(cfg.get('mapping_seed', 2305)))
        for p in self.mapping.parameters():
            p.requires_grad_(False)

        # Since the hard threshold blocks gradients, affine BN parameters in this branch
        # cannot be learned through the reconstruction loss. Default affine=False makes that explicit.
        self.mapping_bn = nn.BatchNorm2d(
            self.feature_channels,
            affine=bool(cfg.get('mapping_bn_affine', False)),
            track_running_stats=True,
        )
        self.mapping_act = nn.LeakyReLU(slope, inplace=False)

        self.feature_restore = _conv3d_bn_lrelu(
            self.feature_channels, 2, kernel=(1, 3, 3), padding=(0, 1, 1), slope=slope
        )

        self.register_buffer(
            'threshold', torch.tensor(float(cfg.get('threshold_value', 0.0)), dtype=torch.float32), persistent=True
        )

    def _init_frozen_mapping(self, mode: str, seed: int) -> None:
        with torch.no_grad():
            if mode == 'average':
                self.mapping.weight.fill_(1.0 / float(2 * self.mapping_kernel * self.mapping_kernel))
            elif mode == 'frozen_kaiming':
                # Deterministic local RNG without permanently changing the global seed.
                devices = []
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed(seed)
                    nn.init.kaiming_uniform_(self.mapping.weight, a=math.sqrt(5))
            else:
                raise ValueError(f'Unknown mapping_init={mode!r}')

    @torch.no_grad()
    def mapped_information(self, x: torch.Tensor) -> torch.Tensor:
        """Return D in the paper, shape [B,T,F,H,W]."""
        B, T, C, H, W = x.shape
        info = local_self_information(x, padding_mode=self.padding_mode)
        d = info.reshape(B * T, C, H, W)
        # Mapping branch is intentionally float32 for numerical stability.
        d = self.mapping(d.float())
        d = self.mapping_bn(d)
        d = self.mapping_act(d)
        return d.view(B, T, self.feature_channels, H, W)

    @torch.no_grad()
    def make_mask(self, d: torch.Tensor) -> torch.Tensor:
        if self.threshold_mode in {'fixed', 'calibrated_quantile'}:
            return d >= self.threshold
        if self.threshold_mode == 'dynamic_quantile':
            # Per temporal image; quantile across feature/spatial dimensions.
            B, T, Fch, H, W = d.shape
            flat = d.view(B * T, -1)
            q = torch.quantile(flat, q=1.0 - self.keep_ratio, dim=1, keepdim=True)
            m = flat >= q
            return m.view(B, T, Fch, H, W)
        raise ValueError(f'Unknown threshold_mode={self.threshold_mode!r}')

    @torch.no_grad()
    def calibrate_threshold(
        self,
        loader,
        device: torch.device,
        max_batches: int = 32,
        values_per_batch: int = 200_000,
    ) -> float:
        """
        Calibrate a single fixed Y from normalized training data.

        This is NOT reported by the paper; it is a controlled replacement for the missing Y.
        The chosen Y keeps approximately `keep_ratio` of mapped-information values.
        """
        if self.threshold_mode != 'calibrated_quantile':
            return float(self.threshold.item())

        was_training = self.training
        self.train(True)  # update mapping BN running statistics on training-domain data
        chunks = []
        for bi, batch in enumerate(tqdm(loader, desc='Calibrating SF threshold', total=min(len(loader), max_batches))):
            if bi >= max_batches:
                break
            x = batch[0] if isinstance(batch, (tuple, list)) else batch
            x = x.to(device, non_blocking=True)
            d = self.mapped_information(x).reshape(-1)
            if d.numel() > values_per_batch:
                # deterministic-ish random subsampling uses current torch RNG, seeded by train script
                idx = torch.randperm(d.numel(), device=d.device)[:values_per_batch]
                d = d[idx]
            chunks.append(d.detach().float().cpu())

        if not chunks:
            raise RuntimeError('No batches available for SF threshold calibration.')
        values = torch.cat(chunks, dim=0)
        y = torch.quantile(values, 1.0 - self.keep_ratio)
        self.threshold.copy_(y.to(self.threshold.device))
        self.train(was_training)
        return float(self.threshold.item())

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        if not self.enabled:
            aux = {'mask_keep_ratio': 1.0, 'threshold': float(self.threshold.item())}
            return (x, aux) if return_aux else x

        # Trainable feature path: [B,T,2,H,W] -> [B,2,T,H,W] -> [B,F,T,H,W]
        f = x.permute(0, 2, 1, 3, 4).contiguous()
        f = self.feature_extract(f)

        # Non-differentiable index path.
        with torch.no_grad():
            d = self.mapped_information(x)                       # [B,T,F,H,W]
            mask = self.make_mask(d)                             # bool [B,T,F,H,W]
            keep = float(mask.float().mean().item())
            mask5 = mask.permute(0, 2, 1, 3, 4).to(dtype=f.dtype)

        f = f * mask5
        he = self.feature_restore(f)                             # [B,2,T,H,W]
        he = he.permute(0, 2, 1, 3, 4).contiguous()             # [B,T,2,H,W]

        if return_aux:
            return he, {
                'mask_keep_ratio': keep,
                'threshold': float(self.threshold.item()),
                'mapped_info_mean': float(d.float().mean().item()),
                'mapped_info_std': float(d.float().std(unbiased=False).item()),
            }
        return he


class FeatureCouplingEncoder(nn.Module):
    def __init__(self, flat_dim: int, compression_ratio: float, pool_factor: int = 4, slope: float = 0.3, use_lstm: bool = True):
        super().__init__()
        self.flat_dim = int(flat_dim)
        self.compression_ratio = float(compression_ratio)
        self.code_dim = int(round(self.flat_dim * self.compression_ratio))
        if self.code_dim <= 0:
            raise ValueError('compression ratio produces code_dim <= 0')
        self.pool_factor = int(pool_factor)
        if self.flat_dim % self.pool_factor != 0:
            raise ValueError(f'flat_dim={self.flat_dim} must be divisible by pool_factor={self.pool_factor}')
        self.temporal_input_dim = self.flat_dim // self.pool_factor
        self.use_lstm = bool(use_lstm)

        # Paper Fig.1: 1D conv M x (2*Nc*Nt) x 1, BN, LReLU.
        self.spatial_conv = nn.Conv1d(self.flat_dim, self.code_dim, kernel_size=1, bias=True)
        self.spatial_bn = nn.BatchNorm1d(self.code_dim)
        self.act = nn.LeakyReLU(slope, inplace=True)

        if self.use_lstm:
            self.lstm = nn.LSTM(
                input_size=self.temporal_input_dim,
                hidden_size=self.code_dim,
                num_layers=1,
                batch_first=True,
                bias=True,
            )
        else:
            self.lstm = None

    def forward(self, he: torch.Tensor):
        B, T, C, H, W = he.shape
        v = he.reshape(B, T, self.flat_dim)

        # Spatial branch: temporal length T is the Conv1d signal length.
        s = v.transpose(1, 2).contiguous()      # [B,D,T]
        s = self.spatial_conv(s)                # [B,M,T]
        s = self.act(self.spatial_bn(s))
        s = s.transpose(1, 2).contiguous()      # [B,T,M]

        if not self.use_lstm:
            return s

        # Reverse-engineered from paper Table II: pool D by factor 4 (2048 -> 512),
        # not by factor 2 as the prose claims (2048 -> 1024).
        r = v.reshape(B * T, 1, self.flat_dim)
        r = F.max_pool1d(r, kernel_size=self.pool_factor, stride=self.pool_factor)
        r = r.view(B, T, self.temporal_input_dim)
        r, _ = self.lstm(r)                     # [B,T,M]

        return s + r                             # Fig.1 circle-plus fusion


class CNNBlock(nn.Module):
    """Feature-decoupling CNN block reconstructed from Fig.2 + Table I."""
    def __init__(self, slope: float = 0.3):
        super().__init__()
        self.l1 = _conv3d_bn_lrelu(2, 2, (1, 7, 7), (0, 3, 3), slope)
        self.l2 = _conv3d_bn_lrelu(2, 4, (1, 5, 5), (0, 2, 2), slope)
        self.l3 = _conv3d_bn_lrelu(4, 8, (1, 5, 5), (0, 2, 2), slope)
        self.l4 = _conv3d_bn_lrelu(2, 8, (1, 3, 3), (0, 1, 1), slope)
        # Table I prints padding=1 for layer (5), but 1x1x1 padding=1 would break residual shape.
        # Dimension consistency requires padding=0.
        self.l5 = _conv3d_bn_lrelu(16, 2, (1, 1, 1), (0, 0, 0), slope)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.l1(x)
        upper = self.l4(x1)
        lower = self.l3(self.l2(x1))
        montage = torch.cat([upper, lower], dim=1)
        z = self.l5(montage)
        return x1 + z


class FeatureDecouplingDecoder(nn.Module):
    def __init__(
        self,
        flat_dim: int,
        code_dim: int,
        time_steps: int,
        antenna_dim: int,
        subcarrier_dim: int,
        slope: float = 0.3,
        num_blocks: int = 2,
        output_activation: str = 'sigmoid',
    ):
        super().__init__()
        self.flat_dim = int(flat_dim)
        self.code_dim = int(code_dim)
        self.time_steps = int(time_steps)
        self.antenna_dim = int(antenna_dim)
        self.subcarrier_dim = int(subcarrier_dim)
        self.output_activation = str(output_activation)

        self.expand = nn.Conv1d(self.code_dim, self.flat_dim, kernel_size=1, bias=True)
        self.expand_bn = nn.BatchNorm1d(self.flat_dim)
        self.act = nn.LeakyReLU(slope, inplace=True)
        self.blocks = nn.Sequential(*[CNNBlock(slope) for _ in range(int(num_blocks))])
        self.final_conv = nn.Conv3d(2, 2, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1), bias=True)
        self.final_bn = nn.BatchNorm3d(2)

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        B, T, M = c.shape
        if M != self.code_dim:
            raise ValueError(f'Expected latent M={self.code_dim}, got {M}')
        if T != self.time_steps:
            raise ValueError(f'Expected T={self.time_steps}, got {T}')

        x = c.transpose(1, 2).contiguous()       # [B,M,T]
        x = self.act(self.expand_bn(self.expand(x)))
        x = x.transpose(1, 2).contiguous()      # [B,T,D]
        x = x.view(B, T, 2, self.antenna_dim, self.subcarrier_dim)
        x = x.permute(0, 2, 1, 3, 4).contiguous()  # [B,2,T,A,S]

        x = self.blocks(x)
        x = self.final_bn(self.final_conv(x))

        if self.output_activation == 'sigmoid':
            x = torch.sigmoid(x)
        elif self.output_activation == 'identity':
            pass
        elif self.output_activation == 'tanh':
            x = torch.tanh(x)
        else:
            raise ValueError(f'Unknown output_activation={self.output_activation!r}')

        return x.permute(0, 2, 1, 3, 4).contiguous()


class SDCsiNet(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        mcfg = cfg['model']
        self.time_steps = int(mcfg['time_steps'])
        self.channels = int(mcfg.get('channels', 2))
        if self.channels != 2:
            raise ValueError('This reproduction follows the paper real/imag C=2 representation.')
        self.antenna_dim = int(mcfg['antenna_dim'])
        self.subcarrier_dim = int(mcfg['subcarrier_dim'])
        self.flat_dim = self.channels * self.antenna_dim * self.subcarrier_dim
        self.compression_ratio = float(mcfg['compression_ratio'])
        self.slope = float(mcfg.get('leaky_relu_slope', 0.3))

        self.sf = SFModule(mcfg['sf'], slope=self.slope)
        self.encoder = FeatureCouplingEncoder(
            flat_dim=self.flat_dim,
            compression_ratio=self.compression_ratio,
            pool_factor=int(mcfg.get('pool_factor', 4)),
            slope=self.slope,
            use_lstm=bool(mcfg.get('encoder', {}).get('use_lstm', True)),
        )
        self.decoder = FeatureDecouplingDecoder(
            flat_dim=self.flat_dim,
            code_dim=self.encoder.code_dim,
            time_steps=self.time_steps,
            antenna_dim=self.antenna_dim,
            subcarrier_dim=self.subcarrier_dim,
            slope=self.slope,
            num_blocks=int(mcfg.get('decoder', {}).get('num_cnn_blocks', 2)),
            output_activation=str(mcfg.get('output_activation', 'sigmoid')),
        )

    @property
    def code_dim(self):
        return self.encoder.code_dim

    def _check_shape(self, x: torch.Tensor):
        expected = (self.time_steps, self.channels, self.antenna_dim, self.subcarrier_dim)
        if x.ndim != 5 or tuple(x.shape[1:]) != expected:
            raise ValueError(f'Expected input [B,{expected[0]},{expected[1]},{expected[2]},{expected[3]}], got {tuple(x.shape)}')

    def encode(self, x: torch.Tensor, return_aux: bool = False):
        self._check_shape(x)
        if return_aux:
            he, aux = self.sf(x, return_aux=True)
            c = self.encoder(he)
            return c, aux
        he = self.sf(x)
        return self.encoder(he)

    def decode(self, c: torch.Tensor):
        return self.decoder(c)

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        if return_aux:
            c, aux = self.encode(x, return_aux=True)
            y = self.decode(c)
            aux = dict(aux)
            aux['latent_abs_mean'] = float(c.detach().abs().mean().item())
            aux['latent_std'] = float(c.detach().float().std(unbiased=False).item())
            return y, aux
        return self.decode(self.encode(x))

    def parameter_counts(self) -> Dict[str, int]:
        sf = count_parameters(self.sf, trainable_only=True)
        enc = count_parameters(self.encoder, trainable_only=True)
        dec = count_parameters(self.decoder, trainable_only=True)
        return {
            'sf_trainable': sf,
            'feature_encoder_trainable': enc,
            'ue_trainable': sf + enc,
            'bs_trainable': dec,
            'total_trainable': sf + enc + dec,
            'total_all': count_parameters(self, trainable_only=False),
        }


def build_model(cfg: dict) -> SDCsiNet:
    return SDCsiNet(cfg)
