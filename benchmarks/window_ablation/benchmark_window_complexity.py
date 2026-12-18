#!/usr/bin/env python3
"""Window-size complexity benchmark for the temporal window ablation."""

from __future__ import annotations

import argparse
import csv
import math
import platform
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.onestep_video_swin_refiner import OneStepVideoSwinRefiner
from models.se_jscc_snrprior import SEJSCCSNRPrior
from models.sequence_jscc_wrapper import SequenceJSCCWrapper
from benchmarks.complexity_analysis import (
    FullRefinementPipeline,
    VideoSwinMainHeadOnly,
    count_params,
    latency_ms,
    profile_macs,
)


SEQ_SHAPE = (1, 8, 2, 32, 256)


def load_state_if_present(model: nn.Module, ckpt_path: str, device: torch.device, load: bool) -> bool:
    if not load:
        return False
    if not ckpt_path:
        return False
    path = REPO_ROOT / ckpt_path
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state)
    return True


def fmt(value: Optional[float]) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return f"{value:.6f}"


def make_refiner(window_size: Tuple[int, int, int], use_snr_cond: bool) -> OneStepVideoSwinRefiner:
    return OneStepVideoSwinRefiner(
        in_ch=2,
        cond_dim=128,
        dim=48,
        depth=6,
        num_heads=4,
        window_size=window_size,
        use_snr_cond=use_snr_cond,
    )


def benchmark_scope(
    *,
    method: str,
    scope: str,
    model: nn.Module,
    forward_fn,
    input_shape: str,
    window_size: Tuple[int, int, int],
    checkpoint_path: str,
    checkpoint_loaded: bool,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, object]:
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

    return {
        "method": method,
        "scope": scope,
        "window_size": f"{window_size[0]}x{window_size[1]}x{window_size[2]}",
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
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "",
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
        "checkpoint_path": checkpoint_path,
        "checkpoint_loaded": checkpoint_loaded,
        "macs_warning": macs_warning,
    }


def run_window(args: argparse.Namespace, window_size: Tuple[int, int, int], device: torch.device) -> List[Dict[str, object]]:
    use_snr_cond = bool(args.use_snr_cond)
    rows: List[Dict[str, object]] = []

    refiner = make_refiner(window_size, use_snr_cond=use_snr_cond).to(device).eval()
    checkpoint_loaded = load_state_if_present(refiner, args.refiner_ckpt, device, args.load_checkpoints)

    z_t = torch.zeros(*SEQ_SHAPE, device=device)
    coarse = torch.randn(*SEQ_SHAPE, device=device)
    t = torch.full((SEQ_SHAPE[0], 1), float(args.t_infer), device=device)
    snr_tensor = torch.full((SEQ_SHAPE[0], 1), float(args.snr_db), device=device)

    current_forward = lambda: refiner(
        z_t=z_t,
        coarse=coarse,
        t=t,
        snr_db=snr_tensor if use_snr_cond else None,
    )
    rows.append(
        benchmark_scope(
            method="Video-Swin Transformer",
            scope="refiner_only_current_full_forward",
            model=refiner,
            forward_fn=current_forward,
            input_shape=str(tuple(SEQ_SHAPE)),
            window_size=window_size,
            checkpoint_path=args.refiner_ckpt if checkpoint_loaded else "",
            checkpoint_loaded=checkpoint_loaded,
            args=args,
            device=device,
        )
    )

    main_head = VideoSwinMainHeadOnly(refiner, use_snr_cond=use_snr_cond).to(device).eval()
    main_forward = lambda: main_head(z_t, coarse, t, snr_tensor)
    rows.append(
        benchmark_scope(
            method="Video-Swin Transformer",
            scope="refiner_only_final_main_head",
            model=main_head,
            forward_fn=main_forward,
            input_shape=str(tuple(SEQ_SHAPE)),
            window_size=window_size,
            checkpoint_path=args.refiner_ckpt if checkpoint_loaded else "",
            checkpoint_loaded=checkpoint_loaded,
            args=args,
            device=device,
        )
    )

    if args.include_complete_pipeline:
        base = SEJSCCSNRPrior(cr=args.cr).to(device).eval()
        base_loaded = load_state_if_present(base, args.base_ckpt, device, args.load_checkpoints)
        for param in base.parameters():
            param.requires_grad = False

        pipeline = FullRefinementPipeline(
            base=base,
            refiner_module=main_head,
            snr_db=args.snr_db,
            alpha=args.alpha,
            t_infer=args.t_infer,
            gate_mode=args.gate_mode,
        ).to(device).eval()
        x = torch.randn(*SEQ_SHAPE, device=device)
        rows.append(
            benchmark_scope(
                method="Video-Swin Transformer",
                scope="complete_pipeline_final_main_head",
                model=pipeline,
                forward_fn=lambda: pipeline(x),
                input_shape=str(tuple(SEQ_SHAPE)),
                window_size=window_size,
                checkpoint_path=f"{args.base_ckpt};{args.refiner_ckpt}" if checkpoint_loaded or base_loaded else "",
                checkpoint_loaded=bool(checkpoint_loaded or base_loaded),
                args=args,
                device=device,
            )
        )

    return rows


def write_csv(rows: List[Dict[str, object]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "method",
        "scope",
        "window_size",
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
            writer.writerow({key: fmt(value) if isinstance(value, float) else value for key, value in row.items()})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window-size", type=int, nargs=3, action="append", required=True, metavar=("T", "H", "W"))
    parser.add_argument("--base-ckpt", type=str, default="checkpoints/final_unified_tr38901_cr4.pt")
    parser.add_argument("--refiner-ckpt", type=str, default="")
    parser.add_argument("--load-checkpoints", action="store_true")
    parser.add_argument("--cr", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--use-snr-cond", action="store_true", default=True)
    parser.add_argument("--snr-db", type=float, default=10.0)
    parser.add_argument("--alpha", type=float, default=0.9)
    parser.add_argument("--t-infer", type=float, default=0.5)
    parser.add_argument("--gate-mode", type=str, default="estimate", choices=["teacher", "estimate"])
    parser.add_argument("--include-complete-pipeline", action="store_true")
    parser.add_argument("--measure-latency", action="store_true")
    parser.add_argument("--warmup-iters", type=int, default=100)
    parser.add_argument("--timed-iters", type=int, default=300)
    parser.add_argument(
        "--out-csv",
        type=str,
        default="benchmarks/window_ablation/results/window_complexity.csv",
    )
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    all_rows: List[Dict[str, object]] = []

    for window in args.window_size:
        rows = run_window(args, tuple(window), device)
        all_rows.extend(rows)
        for row in rows:
            print(
                f"{row['window_size']} | {row['scope']} | "
                f"params={row['params']} | flops_g={row['flops_g']:.6f} | "
                f"latency_mean_ms={fmt(row['latency_mean_ms'])}"
            )

    out_csv = REPO_ROOT / args.out_csv
    write_csv(all_rows, out_csv)
    print(f"csv: {out_csv}")


if __name__ == "__main__":
    main()
