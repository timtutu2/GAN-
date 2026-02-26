from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image
from tqdm import tqdm

from dcgan.models import Generator
from dcgan.utils import ensure_dir


def parse_args():
    parser = argparse.ArgumentParser(description="Generate images from a DCGAN checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--num_images", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main():
    args = parse_args()
    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    ckpt = torch.load(args.checkpoint, map_location=device)
    ckpt_args = ckpt.get("args", {})
    nz = int(ckpt_args.get("nz", 100))
    ngf = int(ckpt_args.get("ngf", 64))

    net_g = Generator(nz=nz, ngf=ngf).to(device)
    net_g.load_state_dict(ckpt["net_g"])
    net_g.eval()

    out_dir = ensure_dir(args.out_dir)
    remaining = args.num_images
    img_idx = 0

    progress = tqdm(total=args.num_images, desc="Generating")
    with torch.no_grad():
        while remaining > 0:
            bsz = min(args.batch_size, remaining)
            noise = torch.randn(bsz, nz, 1, 1, device=device)
            fake = net_g(noise)
            fake = (fake + 1.0) / 2.0
            fake = fake.clamp(0.0, 1.0)

            for i in range(bsz):
                save_image(fake[i], out_dir / f"sample_{img_idx:06d}.png")
                img_idx += 1

            remaining -= bsz
            progress.update(bsz)
    progress.close()


if __name__ == "__main__":
    main()

