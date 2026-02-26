from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class FolderImageDataset(Dataset):
    def __init__(self, root: str | Path, image_size: int = 299):
        root = Path(root)
        if not root.exists():
            raise FileNotFoundError(f"Directory not found: {root}")
        self.paths = sorted([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS])
        if not self.paths:
            raise RuntimeError(f"No images found under {root}")
        self.transform = transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
            ]
        )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as img:
            img = img.convert("RGB")
            return self.transform(img)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate FID and Inception Score")
    parser.add_argument("--real_root", type=str, required=True, help="Path to wikiart root")
    parser.add_argument("--style", type=str, default="all", help="Style name under real_root, or all")
    parser.add_argument("--fake_root", type=str, required=True, help="Directory with generated images")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out_json", type=str, default="metrics.json")
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def to_uint8(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0) * 255.0
    return x.to(torch.uint8)


def main():
    args = parse_args()
    device = resolve_device(args.device)
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
        from torchmetrics.image.inception import InceptionScore
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "torchmetrics is required for FID/IS evaluation. "
            "Install with: pip install torchmetrics[image]"
        ) from e

    if args.style.lower() == "all":
        real_dir = Path(args.real_root)
    else:
        real_dir = Path(args.real_root) / args.style

    ds_real = FolderImageDataset(real_dir, image_size=299)
    ds_fake = FolderImageDataset(args.fake_root, image_size=299)

    dl_real = DataLoader(
        ds_real,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    dl_fake = DataLoader(
        ds_fake,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    inc = InceptionScore(normalize=False).to(device)

    for batch in tqdm(dl_real, desc="FID real"):
        batch = to_uint8(batch).to(device, non_blocking=True)
        fid.update(batch, real=True)

    for batch in tqdm(dl_fake, desc="FID/IS fake"):
        batch = to_uint8(batch).to(device, non_blocking=True)
        fid.update(batch, real=False)
        inc.update(batch)

    fid_value = float(fid.compute().item())
    is_mean, is_std = inc.compute()
    metrics = {
        "real_root": str(real_dir),
        "fake_root": str(args.fake_root),
        "num_real": len(ds_real),
        "num_fake": len(ds_fake),
        "fid": fid_value,
        "inception_score_mean": float(is_mean.item()),
        "inception_score_std": float(is_std.item()),
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
