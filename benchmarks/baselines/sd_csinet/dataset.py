from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import torch
from torch.utils.data import DataLoader, TensorDataset


EXPECTED_SHAPE = (8, 2, 32, 256)


def safe_torch_load(path: str | Path):
    path = str(path)
    try:
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except TypeError:
        return torch.load(path, map_location="cpu", weights_only=False)


def load_sequence_split(path: str | Path, with_meta: bool = False, max_samples: Optional[int] = None):
    obj = safe_torch_load(path)
    if not isinstance(obj, dict) or "x" not in obj:
        raise ValueError(f"{path} must be a dict containing key 'x'")

    x = obj["x"].float()
    if x.ndim != 5 or tuple(x.shape[1:]) != EXPECTED_SHAPE:
        raise ValueError(f"Expected [N,8,2,32,256], got {tuple(x.shape)} from {path}")

    if max_samples is not None:
        x = x[: int(max_samples)].contiguous()

    if not with_meta:
        return x

    speed = obj.get("speed_kmh")
    scenario = obj.get("scenario_id")
    if speed is None or scenario is None:
        raise ValueError(f"{path} must contain speed_kmh and scenario_id for grouped evaluation")
    speed = speed.float()
    scenario = scenario.long()
    if max_samples is not None:
        speed = speed[: int(max_samples)].contiguous()
        scenario = scenario[: int(max_samples)].contiguous()
    return x, speed, scenario


def build_train_val_loaders(
    data_root: str | Path,
    batch_size: int,
    num_workers: int,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, torch.Tensor, torch.Tensor]:
    root = Path(data_root)
    train_x = load_sequence_split(root / "processed" / "train_tr38901_seq.pt", max_samples=max_train_samples)
    val_x = load_sequence_split(root / "processed" / "val_tr38901_seq.pt", max_samples=max_val_samples)

    train_loader = DataLoader(
        TensorDataset(train_x),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    val_loader = DataLoader(
        TensorDataset(val_x),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    return train_loader, val_loader, train_x, val_x


def build_test_loader(data_root: str | Path, batch_size: int, num_workers: int):
    root = Path(data_root)
    x, speed, scenario = load_sequence_split(root / "processed" / "test_tr38901_seq.pt", with_meta=True)
    loader = DataLoader(
        TensorDataset(x, speed, scenario),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    return loader, x, speed, scenario
