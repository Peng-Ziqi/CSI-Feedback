from __future__ import annotations

import argparse
import csv
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    from .channel import SDCsiNetAWGNWrapper
    from .dataset import build_train_val_loaders
    from .metrics import nmse_per_sample
    from .model import build_model
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from benchmarks.baselines.sd_csinet.channel import SDCsiNetAWGNWrapper
    from benchmarks.baselines.sd_csinet.dataset import build_train_val_loaders
    from benchmarks.baselines.sd_csinet.metrics import nmse_per_sample
    from benchmarks.baselines.sd_csinet.model import build_model


def seed_all(seed: int = 2026) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, data):
        for f in self.files:
            f.write(data)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()


def setup_log(log_file: str, overwrite: bool) -> None:
    path = Path(log_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing log: {path}")
    log_f = open(path, "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_f)
    sys.stderr = sys.stdout


def parse_snr_list(text: str):
    return [float(v) for v in text.split(",") if v.strip()]


def build_sdcsinet_config(args) -> dict:
    ratio = 1.0 / float(args.cr)
    return {
        "model": {
            "time_steps": 8,
            "channels": 2,
            "antenna_dim": 32,
            "subcarrier_dim": 256,
            "compression_ratio": ratio,
            "pool_factor": args.pool_factor,
            "leaky_relu_slope": 0.3,
            "output_activation": args.output_activation,
            "sf": {
                "enabled": True,
                "feature_channels": 64,
                "mapping_kernel": args.mapping_kernel,
                "mapping_init": "frozen_kaiming",
                "mapping_seed": 2305,
                "mapping_bn_affine": False,
                "self_info_padding": "replicate",
                "threshold_mode": args.sf_threshold_mode,
                "threshold_value": args.sf_threshold_value,
                "keep_ratio": args.sf_keep_ratio,
                "calibration_batches": args.sf_calibration_batches,
                "calibration_values_per_batch": args.sf_calibration_values_per_batch,
            },
            "encoder": {
                "use_lstm": True,
                "fusion": "add",
            },
            "decoder": {
                "num_cnn_blocks": 2,
            },
        }
    }


def count_finite_gradients(model: torch.nn.Module) -> tuple[bool, float]:
    max_abs = 0.0
    ok = True
    for p in model.parameters():
        if p.grad is None:
            continue
        finite = torch.isfinite(p.grad).all().item()
        ok = ok and bool(finite)
        if p.grad.numel() > 0:
            max_abs = max(max_abs, float(p.grad.detach().abs().max().item()))
    return ok, max_abs


@torch.no_grad()
def evaluate(model, loader, device, snrs, max_batches: int | None = None):
    model.eval()
    results = {}
    for snr in snrs:
        total_nmse = 0.0
        total_mse = 0.0
        total_n = 0
        for bi, (x,) in enumerate(loader):
            if max_batches is not None and bi >= max_batches:
                break
            x = x.to(device, non_blocking=True)
            y = model(x, snr_db=float(snr))
            if not torch.isfinite(y).all():
                raise FloatingPointError("Non-finite model output during validation")
            nmse = nmse_per_sample(y, x)
            mse = F.mse_loss(y, x)
            total_nmse += float(nmse.sum().item())
            total_mse += float(mse.item()) * x.size(0)
            total_n += x.size(0)
        if total_n == 0:
            raise RuntimeError("Validation loader produced zero samples")
        results[float(snr)] = {
            "nmse": total_nmse / total_n,
            "mse": total_mse / total_n,
        }
    avg_nmse = sum(v["nmse"] for v in results.values()) / len(results)
    avg_mse = sum(v["mse"] for v in results.values()) / len(results)
    return results, avg_nmse, avg_mse


def save_checkpoint(path: str, model, optimizer, epoch: int, best_val: float, cfg: dict, args) -> None:
    torch.save(
        {
            "model": model.model.state_dict() if isinstance(model, SDCsiNetAWGNWrapper) else model.state_dict(),
            "epoch": int(epoch),
            "best_val_avg_nmse": float(best_val),
            "optimizer": optimizer.state_dict(),
            "sdcsinet_config": cfg,
            "args": vars(args),
        },
        path,
    )


def main():
    parser = argparse.ArgumentParser(description="Train SD-CsiNet baseline on TR 38.901 sequences with AWGN feedback.")
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--cr", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--snr-list", type=str, default="0,5,10,15,20")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--grad-clip-norm", type=float, default=5.0)
    parser.add_argument("--output-activation", type=str, default="tanh", choices=["tanh", "identity", "sigmoid"])
    parser.add_argument("--pool-factor", type=int, default=4)
    parser.add_argument("--mapping-kernel", type=int, default=1, choices=[1, 3])
    parser.add_argument("--sf-threshold-mode", type=str, default="calibrated_quantile", choices=["fixed", "calibrated_quantile", "dynamic_quantile"])
    parser.add_argument("--sf-threshold-value", type=float, default=0.0)
    parser.add_argument("--sf-keep-ratio", type=float, default=0.5)
    parser.add_argument("--sf-calibration-batches", type=int, default=32)
    parser.add_argument("--sf-calibration-values-per-batch", type=int, default=200000)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--tag-suffix", type=str, default="")
    parser.add_argument("--log-file", type=str, default="")
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--last-ckpt", type=str, default="")
    parser.add_argument("--history-csv", type=str, default="")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    args = parser.parse_args()

    seed_all(args.seed)
    tag = "sd_csinet_awgn_tr38901_cr4" if args.cr == 4 else f"sd_csinet_awgn_tr38901_cr{args.cr}"
    if args.tag_suffix:
        tag = f"{tag}_{args.tag_suffix}"

    log_file = args.log_file or f"logs/train_{tag}.log"
    ckpt_path = args.ckpt or f"checkpoints/{tag}.pt"
    last_path = args.last_ckpt or f"checkpoints/{tag}_last.pt"
    history_csv = args.history_csv or f"logs/train_{tag}.csv"

    for path in [ckpt_path, last_path, history_csv]:
        p = Path(path)
        if p.exists() and not args.overwrite:
            raise FileExistsError(f"Refusing to overwrite existing file: {p}")

    setup_log(log_file, overwrite=args.overwrite)
    Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
    Path(last_path).parent.mkdir(parents=True, exist_ok=True)
    Path(history_csv).parent.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    snrs = parse_snr_list(args.snr_list)
    cfg = build_sdcsinet_config(args)

    train_loader, val_loader, train_x, val_x = build_train_val_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_train_samples=args.max_train_samples or None,
        max_val_samples=args.max_val_samples or None,
    )

    base_model = build_model(cfg)
    model = SDCsiNetAWGNWrapper(base_model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    counts = base_model.parameter_counts()
    input_dim_frame = 2 * 32 * 256
    latent_dim_frame = input_dim_frame // args.cr
    transmitted_dim_seq = 8 * latent_dim_frame

    print("=" * 80)
    print("[SD-CsiNet AWGN Baseline Training]")
    print("data_root:", args.data_root)
    print("train:", tuple(train_x.shape))
    print("val:", tuple(val_x.shape))
    print("input_shape:", (args.batch_size, 8, 2, 32, 256))
    print("original_dim_per_frame:", input_dim_frame)
    print("original_dim_per_sequence:", 8 * input_dim_frame)
    print("cr:", args.cr)
    print("sdcsinet_compression_ratio_arg:", 1.0 / args.cr)
    print("code_shape_per_batch:", (args.batch_size, 8, base_model.code_dim))
    print("transmitted_dim_per_sequence:", transmitted_dim_seq)
    print("effective_cr:", (8 * input_dim_frame) / transmitted_dim_seq)
    print("snrs:", snrs)
    print("epochs:", args.epochs)
    print("batch_size:", args.batch_size)
    print("optimizer: Adam")
    print("lr:", args.lr)
    print("weight_decay:", args.weight_decay)
    print("amp:", amp_enabled)
    print("output_activation:", args.output_activation)
    print("device:", device)
    print("checkpoint:", ckpt_path)
    print("last_checkpoint:", last_path)
    print("history_csv:", history_csv)
    print("parameters:", counts)
    print("=" * 80)

    if base_model.code_dim != latent_dim_frame:
        raise ValueError(f"Expected SD-CsiNet M={latent_dim_frame} for CR={args.cr}, got {base_model.code_dim}")

    if args.sf_threshold_mode == "calibrated_quantile":
        y = base_model.sf.calibrate_threshold(
            train_loader,
            device,
            max_batches=args.sf_calibration_batches,
            values_per_batch=args.sf_calibration_values_per_batch,
        )
        print(f"Calibrated SF threshold Y={y:.8f}, keep_ratio={args.sf_keep_ratio:.3f}")

    best_val = float("inf")
    max_train_batches = args.max_train_batches or None
    max_val_batches = args.max_val_batches or None

    with open(history_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "train_mse", "train_nmse", "val_avg_nmse", "val_avg_mse", "lr", "seconds"]
            + [f"val_nmse_{int(s)}db" for s in snrs],
        )
        writer.writeheader()

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        total_loss = 0.0
        total_nmse = 0.0
        total_n = 0
        train_keep = 0.0

        for bi, (x,) in enumerate(train_loader):
            if max_train_batches is not None and bi >= max_train_batches:
                break
            x = x.to(device, non_blocking=True)
            snr = random.choice(snrs)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                y, aux = model(x, snr_db=float(snr), return_aux=True)
                loss = F.mse_loss(y, x)

            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Non-finite loss at epoch={epoch}, batch={bi}")
            scaler.scale(loss).backward()
            if args.grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm)

            grad_ok, grad_max = count_finite_gradients(model)
            if not grad_ok:
                raise FloatingPointError(f"Non-finite gradient at epoch={epoch}, batch={bi}")

            scaler.step(optimizer)
            scaler.update()

            with torch.no_grad():
                nmse = nmse_per_sample(y.float(), x.float())

            bs = x.size(0)
            total_loss += float(loss.item()) * bs
            total_nmse += float(nmse.sum().item())
            total_n += bs
            train_keep += float(aux["mask_keep_ratio"]) * bs

            if bi == 0:
                print(
                    f"Epoch {epoch:03d} first_batch | snr={snr:g} | loss={float(loss.item()):.6e} | "
                    f"grad_max={grad_max:.3e} | mask_keep={aux['mask_keep_ratio']:.3f} | code_shape={aux['code_shape']}"
                )

        if total_n == 0:
            raise RuntimeError("Training loader produced zero samples")

        train_mse = total_loss / total_n
        train_nmse = total_nmse / total_n
        train_keep = train_keep / total_n
        val_results, val_avg_nmse, val_avg_mse = evaluate(
            model,
            val_loader,
            device,
            snrs,
            max_batches=max_val_batches,
        )
        seconds = time.time() - t0

        row = {
            "epoch": epoch,
            "train_mse": train_mse,
            "train_nmse": train_nmse,
            "val_avg_nmse": val_avg_nmse,
            "val_avg_mse": val_avg_mse,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": seconds,
        }
        for s in snrs:
            row[f"val_nmse_{int(s)}db"] = val_results[float(s)]["nmse"]

        with open(history_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writerow(row)

        details = " | ".join([f"{int(s)}dB:{val_results[float(s)]['nmse']:.6f}" for s in snrs])
        print(
            f"Epoch {epoch:03d} | train_mse={train_mse:.6e} | train_nmse={train_nmse:.6f} | "
            f"mask_keep={train_keep:.3f} | val_avg_nmse={val_avg_nmse:.6f} | "
            f"val_avg_mse={val_avg_mse:.6e} | {seconds:.1f}s"
        )
        print("  Val NMSE:", details)

        if val_avg_nmse < best_val:
            best_val = val_avg_nmse
            save_checkpoint(ckpt_path, model, optimizer, epoch, best_val, cfg, args)
            print(f"  [Best] save -> {ckpt_path}")
        save_checkpoint(last_path, model, optimizer, epoch, best_val, cfg, args)

    print("=" * 80)
    print("[Done]")
    print("best_val_avg_nmse:", best_val)
    print("ckpt:", ckpt_path)
    print("last:", last_path)
    print("=" * 80)


if __name__ == "__main__":
    main()
