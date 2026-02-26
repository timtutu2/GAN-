from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from torchvision.utils import make_grid, save_image


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj: dict, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


@torch.no_grad()
def save_sample_grid(fake_images: torch.Tensor, save_path: str | Path, nrow: int = 8) -> None:
    imgs = (fake_images + 1.0) / 2.0
    imgs = imgs.clamp(0.0, 1.0)
    grid = make_grid(imgs, nrow=nrow)
    save_image(grid, save_path)

