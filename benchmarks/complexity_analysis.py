#!/usr/bin/env python3
"""
Complexity analysis for the CSI feedback models.

This script is intentionally isolated from the training/testing code. It builds
the same model classes used by the existing evaluation scripts and reports
parameter count, approximate MACs/FLOPs, and inference latency for one 8-frame
CSI sequence.
"""

from __future__ import annotations

import argparse
import csv
import math
import platform
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn

from models.csinet_plus_baseline import CsiNetPlusBaseline
from models.onestep_video_swin_refiner import OneStepVideoSwinRefiner, WindowAttention3D
from models.onestep_vit_refiner import OneStepViTRefiner
from models.se_jscc_snrprior import SEJSCCSNRPrior
from models.sequence_jscc_wrapper import SequenceJSCCWrapper


SEQ_SHAPE = (1, 8, 2, 32, 256)
DEFAULT_SNR_DB = 10.0
DEFAULT_T_INFER = 0.5


def count_params(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return float("nan")
    sorted_values = sorted(values)
    k = (len(sorted_values) - 1) * pct / 100.0
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return sorted_values[int(k)]
    return sorted_values[lo] * (hi - k) + sorted_values[hi] * (k - lo)


def conv_macs(module: nn.Module, output: torch.Tensor) -> int:
    if not isinstance(output, torch.Tensor):
        return 0

    if isinstance(module, (nn.Conv1d, nn.ConvTranspose1d)):
        kernel_ops = module.kernel_size[0] * (module.in_channels // module.groups)
    elif isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        kernel_ops = (
            module.kernel_size[0]
            * module.kernel_size[1]
            * (module.in_channels // module.groups)
        )
    elif isinstance(module, (nn.Conv3d, nn.ConvTranspose3d)):
        kernel_ops = (
            module.kernel_size[0]
            * module.kernel_size[1]
            * module.kernel_size[2]
            * (module.in_channels // module.groups)
        )
    else:
        return 0

    return int(output.numel() * kernel_ops)


def linear_macs(module: nn.Linear, output: torch.Tensor) -> int:
    if not isinstance(output, torch.Tensor):
        return 0
    return int(output.numel() * module.in_features)


def mha_macs(module: nn.MultiheadAttention, inputs: Tuple[torch.Tensor, ...]) -> int:
    query = inputs[0]
    if not isinstance(query, torch.Tensor):
        return 0

    if module.batch_first:
        batch_size, num_tokens, embed_dim = query.shape
    else:
        num_tokens, batch_size, embed_dim = query.shape

    num_heads = int(module.num_heads)
    head_dim = embed_dim // num_heads

    qkv_proj = batch_size * num_tokens * embed_dim * (3 * embed_dim)
    qk = batch_size * num_heads * num_tokens * num_tokens * head_dim
    av = batch_size * num_heads * num_tokens * num_tokens * head_dim
    out_proj = batch_size * num_tokens * embed_dim * embed_dim
    return int(qkv_proj + qk + av + out_proj)


def window_attention_macs(module: WindowAttention3D, inputs: Tuple[torch.Tensor, ...]) -> int:
    x = inputs[0]
    if not isinstance(x, torch.Tensor):
        return 0

    batch_windows, num_tokens, channels = x.shape
    num_heads = int(module.num_heads)
    head_dim = channels // num_heads
    qk = batch_windows * num_heads * num_tokens * num_tokens * head_dim
    av = batch_windows * num_heads * num_tokens * num_tokens * head_dim
    return int(qk + av)


def module_ids_under(module_type: type, model: nn.Module) -> set[int]:
    ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, module_type):
            for child in module.modules():
                ids.add(id(child))
    return ids


def profile_macs(
    model: nn.Module,
    forward_fn: Callable[[], object],
) -> Tuple[int, str]:
    macs: Dict[str, int] = {"total": 0}
    hooks = []
    mha_child_ids = module_ids_under(nn.MultiheadAttention, model)

    def add_macs(amount: int) -> None:
        macs["total"] += int(amount)

    for module in model.modules():
        if isinstance(module, WindowAttention3D):
            hooks.append(
                module.register_forward_hook(
                    lambda m, i, o: add_macs(window_attention_macs(m, i))
                )
            )
        elif isinstance(module, nn.MultiheadAttention):
            hooks.append(
                module.register_forward_hook(lambda m, i, o: add_macs(mha_macs(m, i)))
            )
        elif isinstance(
            module,
            (
                nn.Conv1d,
                nn.Conv2d,
                nn.Conv3d,
                nn.ConvTranspose1d,
                nn.ConvTranspose2d,
                nn.ConvTranspose3d,
            ),
        ):
            hooks.append(
                module.register_forward_hook(lambda m, i, o: add_macs(conv_macs(m, o)))
            )
        elif isinstance(module, nn.Linear) and id(module) not in mha_child_ids:
            hooks.append(
                module.register_forward_hook(lambda m, i, o: add_macs(linear_macs(m, o)))
            )

    model.eval()
    try:
        with torch.inference_mode():
            forward_fn()
    finally:
        for hook in hooks:
            hook.remove()

    warning = (
        "Approximate MACs include Linear, Conv/ConvTranspose, PyTorch "
        "MultiheadAttention QKV/QK/AV/output products, and custom Video-Swin "
        "window-attention QK/AV products. They exclude normalization, activation, "
        "softmax, masking, tensor reshape/permute/roll, concatenation, stochastic "
        "AWGN generation, power-normalization elementwise operations, and SE "
        "multiplications. FLOPs are reported as 2 * MACs."
    )
    return int(macs["total"]), warning


def latency_ms(
    forward_fn: Callable[[], object],
    device: torch.device,
    warmup_iters: int,
    timed_iters: int,
) -> Tuple[float, float, float, float, List[float]]:
    samples: List[float] = []

    with torch.inference_mode():
        for _ in range(warmup_iters):
            forward_fn()

        if device.type == "cuda":
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            for _ in range(timed_iters):
                start.record()
                forward_fn()
                end.record()
                torch.cuda.synchronize()
                samples.append(float(start.elapsed_time(end)))
        else:
            for _ in range(timed_iters):
                t0 = time.perf_counter()
                forward_fn()
                samples.append((time.perf_counter() - t0) * 1000.0)

    mean = statistics.fmean(samples)
    median = statistics.median(samples)
    std = statistics.stdev(samples) if len(samples) > 1 else 0.0
    p95 = percentile(samples, 95.0)
    return mean, median, std, p95, samples


class CsiNetPlusSequenceWrapper(nn.Module):
    """Match test_sequence_csinet_tr38901.py: flatten B*T frames into one batch."""

    def __init__(self, model: CsiNetPlusBaseline, snr_db: float):
        super().__init__()
        self.model = model
        self.snr_db = float(snr_db)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x_seq.shape
        frames = x_seq.reshape(b * t, c, h, w)
        out = self.model(frames, snr_db=self.snr_db)
        return out.reshape(b, t, c, h, w)


class VideoSwinMainHeadOnly(nn.Module):
    """Inference-only wrapper for g=0: compute only the final full residual head."""

    def __init__(self, refiner: OneStepVideoSwinRefiner, use_snr_cond: bool):
        super().__init__()
        self.refiner = refiner
        self.use_snr_cond = bool(use_snr_cond)

    def forward(
        self,
        z_t: torch.Tensor,
        coarse: torch.Tensor,
        t: torch.Tensor,
        snr_db: Optional[torch.Tensor],
    ) -> torch.Tensor:
        cond = self.refiner._make_cond(t, snr_db if self.use_snr_cond else None)
        x = torch.cat([z_t, coarse], dim=2)
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        x = self.refiner.stem(x)
        x = x.permute(0, 2, 3, 4, 1).contiguous()
        for block in self.refiner.blocks:
            x = block(x, cond)
        x = x.permute(0, 4, 1, 2, 3).contiguous()
        return self.refiner.full_head(x)


class ViTMainHeadOnly(nn.Module):
    """Inference-only wrapper for g=0: compute only the final full residual head."""

    def __init__(self, refiner: OneStepViTRefiner, use_snr_cond: bool):
        super().__init__()
        self.refiner = refiner
        self.use_snr_cond = bool(use_snr_cond)

    def forward(
        self,
        z_t: torch.Tensor,
        coarse: torch.Tensor,
        t: torch.Tensor,
        snr_db: Optional[torch.Tensor],
    ) -> torch.Tensor:
        x = torch.cat([z_t, coarse], dim=2)
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        feat = self.refiner.patch_embed(x)
        b, d, gt, gh, gw = feat.shape
        tokens = feat.flatten(2).transpose(1, 2).contiguous()
        cond = self.refiner.cond_mlp(
            t,
            snr_db=snr_db if self.use_snr_cond else None,
        ).unsqueeze(1)
        tokens = tokens + self.refiner.pos_embed[:, : tokens.size(1), :] + cond
        tokens = self.refiner.transformer(tokens)
        tokens = self.refiner.norm(tokens)
        feat = tokens.transpose(1, 2).contiguous().view(b, d, gt, gh, gw)
        res_full = self.refiner.full_head(feat)
        return res_full.permute(0, 2, 1, 3, 4).contiguous()


class RefinerCurrentForward(nn.Module):
    def __init__(self, refiner: nn.Module, use_snr_cond: bool):
        super().__init__()
        self.refiner = refiner
        self.use_snr_cond = bool(use_snr_cond)

    def forward(
        self,
        z_t: torch.Tensor,
        coarse: torch.Tensor,
        t: torch.Tensor,
        snr_db: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        return self.refiner(
            z_t=z_t,
            coarse=coarse,
            t=t,
            snr_db=snr_db if self.use_snr_cond else None,
        )


class FullRefinementPipeline(nn.Module):
    def __init__(
        self,
        base: SEJSCCSNRPrior,
        refiner_module: nn.Module,
        snr_db: float,
        alpha: float,
        t_infer: float,
        gate_mode: str,
    ):
        super().__init__()
        self.seq_jscc = SequenceJSCCWrapper(base)
        self.refiner_module = refiner_module
        self.snr_db = float(snr_db)
        self.alpha = float(alpha)
        self.t_infer = float(t_infer)
        self.gate_mode = str(gate_mode)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        coarse = self.seq_jscc(x_seq, snr_db=self.snr_db, gate_mode=self.gate_mode)
        z_init = torch.zeros_like(coarse)
        t = torch.full((x_seq.size(0), 1), self.t_infer, device=x_seq.device)
        snr_tensor = torch.full((x_seq.size(0), 1), self.snr_db, device=x_seq.device)
        res_full = self.refiner_module(z_init, coarse, t, snr_tensor)
        return coarse + self.alpha * res_full


@dataclass
class BenchmarkTarget:
    method: str
    scope: str
    make_forward: Callable[[torch.device], Tuple[nn.Module, Callable[[], object], str]]
    input_shape: str
    checkpoint_path: str = ""


def load_state_if_requested(model: nn.Module, ckpt_path: str, load_checkpoints: bool) -> None:
    if not load_checkpoints:
        return
    if not ckpt_path:
        return
    path = REPO_ROOT / ckpt_path
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state)


def build_targets(args: argparse.Namespace) -> List[BenchmarkTarget]:
    cr = int(args.cr)
    use_snr_cond = bool(args.use_snr_cond)
    snr_db = float(args.snr_db)
    t_infer = float(args.t_infer)
    alpha = float(args.alpha)

    csinet_plus = CsiNetPlusBaseline(cr=cr, use_awgn=True)
    load_state_if_requested(csinet_plus, args.csinet_plus_ckpt, args.load_checkpoints)
    csinet_plus_seq = CsiNetPlusSequenceWrapper(csinet_plus, snr_db=snr_db)

    spatial_base_for_swin = SEJSCCSNRPrior(cr=cr)
    load_state_if_requested(spatial_base_for_swin, args.base_ckpt, args.load_checkpoints)
    spatial_base_for_vit = SEJSCCSNRPrior(cr=cr)
    load_state_if_requested(spatial_base_for_vit, args.base_ckpt, args.load_checkpoints)

    video_swin = OneStepVideoSwinRefiner(
        in_ch=2,
        cond_dim=128,
        dim=48,
        depth=6,
        num_heads=4,
        window_size=tuple(args.window_size),
        use_snr_cond=use_snr_cond,
    )
    load_state_if_requested(video_swin, args.video_swin_ckpt, args.load_checkpoints)

    vit = OneStepViTRefiner(
        in_ch=2,
        cond_dim=128,
        dim=48,
        depth=6,
        num_heads=4,
        patch_size=tuple(args.vit_patch_size),
        use_snr_cond=use_snr_cond,
    )
    load_state_if_requested(vit, args.vit_ckpt, args.load_checkpoints)

    video_swin_current = RefinerCurrentForward(video_swin, use_snr_cond=use_snr_cond)
    video_swin_main = VideoSwinMainHeadOnly(video_swin, use_snr_cond=use_snr_cond)
    vit_current = RefinerCurrentForward(vit, use_snr_cond=use_snr_cond)
    vit_main = ViTMainHeadOnly(vit, use_snr_cond=use_snr_cond)

    def seq_input(device: torch.device) -> torch.Tensor:
        return torch.randn(*SEQ_SHAPE, device=device)

    def refiner_inputs(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_t = torch.zeros(*SEQ_SHAPE, device=device)
        coarse = torch.randn(*SEQ_SHAPE, device=device)
        t = torch.full((SEQ_SHAPE[0], 1), t_infer, device=device)
        snr_tensor = torch.full((SEQ_SHAPE[0], 1), snr_db, device=device)
        return z_t, coarse, t, snr_tensor

    def make_sequence_forward(module: nn.Module) -> Callable[[torch.device], Tuple[nn.Module, Callable[[], object], str]]:
        def factory(device: torch.device) -> Tuple[nn.Module, Callable[[], object], str]:
            moved = module.to(device).eval()
            x = seq_input(device)
            return moved, lambda: moved(x), str(tuple(SEQ_SHAPE))

        return factory

    def make_refiner_forward(module: nn.Module) -> Callable[[torch.device], Tuple[nn.Module, Callable[[], object], str]]:
        def factory(device: torch.device) -> Tuple[nn.Module, Callable[[], object], str]:
            moved = module.to(device).eval()
            z_t, coarse, t, snr_tensor = refiner_inputs(device)
            return moved, lambda: moved(z_t, coarse, t, snr_tensor), str(tuple(SEQ_SHAPE))

        return factory

    targets = [
        BenchmarkTarget(
            method="CsiNet-Plus",
            scope="complete_framewise_sequence",
            make_forward=make_sequence_forward(csinet_plus_seq),
            input_shape=str(tuple(SEQ_SHAPE)),
            checkpoint_path=args.csinet_plus_ckpt,
        ),
        BenchmarkTarget(
            method="Vanilla Transformer",
            scope="refiner_only_current_full_forward",
            make_forward=make_refiner_forward(vit_current),
            input_shape=str(tuple(SEQ_SHAPE)),
            checkpoint_path=args.vit_ckpt,
        ),
        BenchmarkTarget(
            method="Vanilla Transformer",
            scope="refiner_only_final_main_head",
            make_forward=make_refiner_forward(vit_main),
            input_shape=str(tuple(SEQ_SHAPE)),
            checkpoint_path=args.vit_ckpt,
        ),
        BenchmarkTarget(
            method="Proposed Video-Swin Transformer",
            scope="refiner_only_current_full_forward",
            make_forward=make_refiner_forward(video_swin_current),
            input_shape=str(tuple(SEQ_SHAPE)),
            checkpoint_path=args.video_swin_ckpt,
        ),
        BenchmarkTarget(
            method="Proposed Video-Swin Transformer",
            scope="refiner_only_final_main_head",
            make_forward=make_refiner_forward(video_swin_main),
            input_shape=str(tuple(SEQ_SHAPE)),
            checkpoint_path=args.video_swin_ckpt,
        ),
        BenchmarkTarget(
            method="Vanilla Transformer",
            scope="complete_pipeline_final_main_head",
            make_forward=make_sequence_forward(
                FullRefinementPipeline(
                    base=spatial_base_for_vit,
                    refiner_module=vit_main,
                    snr_db=snr_db,
                    alpha=alpha,
                    t_infer=t_infer,
                    gate_mode=args.gate_mode,
                )
            ),
            input_shape=str(tuple(SEQ_SHAPE)),
            checkpoint_path=f"{args.base_ckpt};{args.vit_ckpt}",
        ),
        BenchmarkTarget(
            method="Proposed Video-Swin Transformer",
            scope="complete_pipeline_final_main_head",
            make_forward=make_sequence_forward(
                FullRefinementPipeline(
                    base=spatial_base_for_swin,
                    refiner_module=video_swin_main,
                    snr_db=snr_db,
                    alpha=alpha,
                    t_infer=t_infer,
                    gate_mode=args.gate_mode,
                )
            ),
            input_shape=str(tuple(SEQ_SHAPE)),
            checkpoint_path=f"{args.base_ckpt};{args.video_swin_ckpt}",
        ),
    ]

    selected = set(args.scopes)
    if "all" in selected:
        return targets
    return [target for target in targets if target.scope in selected]


def format_float(value: Optional[float]) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return f"{value:.6f}"


def benchmark_target(target: BenchmarkTarget, args: argparse.Namespace, device: torch.device) -> Dict[str, object]:
    model, forward_fn, input_shape = target.make_forward(device)
    total_params, trainable_params = count_params(model)

    macs, macs_warning = profile_macs(model, forward_fn)
    flops = 2 * macs

    latency_mean = latency_median = latency_std = latency_p95 = None
    if args.measure_latency:
        latency_mean, latency_median, latency_std, latency_p95, _ = latency_ms(
            forward_fn=forward_fn,
            device=device,
            warmup_iters=args.warmup_iters,
            timed_iters=args.timed_iters,
        )

    gpu_name = ""
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(device)

    return {
        "method": target.method,
        "scope": target.scope,
        "input_shape": input_shape,
        "params": total_params,
        "params_m": total_params / 1e6,
        "trainable_params": trainable_params,
        "trainable_params_m": trainable_params / 1e6,
        "macs": macs,
        "macs_g": macs / 1e9,
        "flops": flops,
        "flops_g": flops / 1e9,
        "latency_mean_ms": latency_mean,
        "latency_median_ms": latency_median,
        "latency_std_ms": latency_std,
        "latency_p95_ms": latency_p95,
        "batch_size": 1,
        "sequence_length": 8,
        "precision": "fp32",
        "device": str(device),
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "",
        "python_version": platform.python_version(),
        "warmup_iters": args.warmup_iters if args.measure_latency else "",
        "timed_iters": args.timed_iters if args.measure_latency else "",
        "snr_db": args.snr_db,
        "alpha": args.alpha,
        "guidance_scale": 0.0,
        "t_infer": args.t_infer,
        "cr": args.cr,
        "checkpoint_path": target.checkpoint_path if args.load_checkpoints else "",
        "checkpoint_loaded": bool(args.load_checkpoints),
        "macs_warning": macs_warning,
    }


def write_csv(rows: List[Dict[str, object]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "method",
        "scope",
        "input_shape",
        "params",
        "params_m",
        "trainable_params",
        "trainable_params_m",
        "macs",
        "macs_g",
        "flops",
        "flops_g",
        "latency_mean_ms",
        "latency_median_ms",
        "latency_std_ms",
        "latency_p95_ms",
        "batch_size",
        "sequence_length",
        "precision",
        "device",
        "gpu_name",
        "torch_version",
        "cuda_version",
        "python_version",
        "warmup_iters",
        "timed_iters",
        "snr_db",
        "alpha",
        "guidance_scale",
        "t_infer",
        "cr",
        "checkpoint_path",
        "checkpoint_loaded",
        "macs_warning",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            clean = {}
            for key in fieldnames:
                value = row.get(key, "")
                if isinstance(value, float):
                    clean[key] = format_float(value)
                else:
                    clean[key] = value
            writer.writerow(clean)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Params/FLOPs/latency benchmark for CSI feedback."
    )
    parser.add_argument("--cr", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--snr-db", type=float, default=DEFAULT_SNR_DB)
    parser.add_argument("--alpha", type=float, default=0.9)
    parser.add_argument("--t-infer", type=float, default=DEFAULT_T_INFER)
    parser.add_argument("--use-snr-cond", action="store_true", default=True)
    parser.add_argument("--no-snr-cond", action="store_false", dest="use_snr_cond")
    parser.add_argument("--gate-mode", type=str, default="estimate", choices=["teacher", "estimate"])
    parser.add_argument("--window-size", type=int, nargs=3, default=[2, 4, 8])
    parser.add_argument("--vit-patch-size", type=int, nargs=3, default=[1, 4, 16])
    parser.add_argument("--measure-latency", action="store_true")
    parser.add_argument("--warmup-iters", type=int, default=100)
    parser.add_argument("--timed-iters", type=int, default=300)
    parser.add_argument("--load-checkpoints", action="store_true")
    parser.add_argument("--base-ckpt", type=str, default="checkpoints/final_unified_tr38901_cr4.pt")
    parser.add_argument(
        "--csinet-plus-ckpt",
        type=str,
        default="checkpoints/csinet_plus_awgn_tr38901_cr4.pt",
    )
    parser.add_argument(
        "--video-swin-ckpt",
        type=str,
        default="checkpoints/onestep_video_swin_tr38901_cr4_snrcond_repa05.pt",
    )
    parser.add_argument(
        "--vit-ckpt",
        type=str,
        default="checkpoints/onestep_video_swin_tr38901_cr4_vit_snrcond_repa05.pt",
    )
    parser.add_argument(
        "--scopes",
        nargs="+",
        default=["all"],
        help="Use 'all' or one or more exact scope names from the output table.",
    )
    parser.add_argument(
        "--out-csv",
        type=str,
        default="benchmarks/results/complexity_results.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    requested = torch.device(args.device)
    if requested.type == "cuda" and not torch.cuda.is_available():
        print("[Warning] CUDA requested but unavailable; falling back to CPU.", file=sys.stderr)
        device = torch.device("cpu")
    else:
        device = requested

    torch.set_grad_enabled(False)

    rows = []
    for target in build_targets(args):
        print(f"[Benchmark] {target.method} | {target.scope}")
        rows.append(benchmark_target(target, args, device))

    out_csv = REPO_ROOT / args.out_csv
    write_csv(rows, out_csv)
    print(f"[Done] Wrote {out_csv}")
    print("[Note] FLOPs are reported as 2 * MACs. See macs_warning in the CSV.")


if __name__ == "__main__":
    main()
