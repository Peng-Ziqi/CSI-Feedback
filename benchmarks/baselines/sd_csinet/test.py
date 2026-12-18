from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
import torch

try:
    from .channel import SDCsiNetAWGNWrapper
    from .dataset import build_test_loader
    from .metrics import nmse_per_sample, temporal_consistency_error
    from .model import build_model
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from benchmarks.baselines.sd_csinet.channel import SDCsiNetAWGNWrapper
    from benchmarks.baselines.sd_csinet.dataset import build_test_loader
    from benchmarks.baselines.sd_csinet.metrics import nmse_per_sample, temporal_consistency_error
    from benchmarks.baselines.sd_csinet.model import build_model


def seed_all(seed: int = 2026) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_snr_list(text: str):
    return [float(v) for v in text.split(",") if v.strip()]


@torch.no_grad()
def evaluate_group(model, loader, device, snr, speed_filter=None, scenario_filter=None):
    model.eval()
    total_nmse = 0.0
    total_tce = 0.0
    total_n = 0

    for x, speed, scenario in loader:
        mask = torch.ones(x.size(0), dtype=torch.bool)
        if speed_filter is not None:
            mask = mask & (speed == float(speed_filter))
        if scenario_filter is not None:
            mask = mask & (scenario == int(scenario_filter))
        if mask.sum().item() == 0:
            continue

        x = x[mask].to(device, non_blocking=True)
        y = model(x, snr_db=float(snr))
        nmse = nmse_per_sample(y, x)
        tce = temporal_consistency_error(y, x)

        total_nmse += float(nmse.sum().item())
        total_tce += float(tce.sum().item())
        total_n += x.size(0)

    if total_n == 0:
        return None
    return {
        "nmse": total_nmse / total_n,
        "tce": total_tce / total_n,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate SD-CsiNet baseline on TR 38.901 sequences with AWGN feedback.")
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--ckpt", type=str, default="checkpoints/sd_csinet_awgn_tr38901_cr4.pt")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--snr-list", type=str, default="0,5,10,15,20")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--out-csv", type=str, default="logs/test_sd_csinet_awgn_tr38901_cr4.csv")
    args = parser.parse_args()

    seed_all(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    snrs = parse_snr_list(args.snr_list)

    loader, x, speed, scenario = build_test_loader(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    obj = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = obj["sdcsinet_config"]
    base_model = build_model(cfg)
    model = SDCsiNetAWGNWrapper(base_model).to(device)
    model.model.load_state_dict(obj["model"], strict=True)
    model.eval()

    speeds = [float(v.item()) for v in torch.unique(speed)]
    scenarios = [int(v.item()) for v in torch.unique(scenario)]
    rows = []

    print("=" * 80)
    print("[SD-CsiNet AWGN Baseline Evaluation]")
    print("ckpt:", args.ckpt)
    print("test:", tuple(x.shape))
    print("snrs:", snrs)
    print("code_dim:", model.code_dim)
    print("device:", device)
    print("=" * 80)

    for snr in snrs:
        overall = evaluate_group(model, loader, device, snr)
        print(f"SNR={snr:.1f} | nmse={overall['nmse']:.6f} | tce={overall['tce']:.6f}")
        rows.append({"snr_db": snr, "group": "overall", "group_value": "all", **overall})

        for sp in speeds:
            result = evaluate_group(model, loader, device, snr, speed_filter=sp)
            print(f"  speed={sp:g} | nmse={result['nmse']:.6f} | tce={result['tce']:.6f}")
            rows.append({"snr_db": snr, "group": "speed_kmh", "group_value": sp, **result})

        for sc in scenarios:
            result = evaluate_group(model, loader, device, snr, scenario_filter=sc)
            print(f"  scenario={sc} | nmse={result['nmse']:.6f} | tce={result['tce']:.6f}")
            rows.append({"snr_db": snr, "group": "scenario_id", "group_value": sc, **result})

    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing CSV: {out}")
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["snr_db", "group", "group_value", "nmse", "tce"])
        writer.writeheader()
        writer.writerows(rows)

    print("=" * 80)
    print("[Done]")
    print("csv:", out)
    print("=" * 80)


if __name__ == "__main__":
    main()
