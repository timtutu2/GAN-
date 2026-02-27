from __future__ import annotations

import argparse
import csv

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None

from dcgan.data import build_dataloader
from dcgan.models import Discriminator, Generator, weights_init
from dcgan.utils import ensure_dir, save_json, save_sample_grid, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description="Train DCGAN on WikiArt (lecture-style)")
    parser.add_argument("--data_root", type=str, required=True, help="Path to wikiart root")
    parser.add_argument(
        "--style",
        type=str,
        default="all",
        help="Style folder name under data_root, or 'all'",
    )
    parser.add_argument("--out_dir", type=str, default="runs/dcgan_lecture")
    parser.add_argument("--image_size", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--beta1", type=float, default=0.5)
    parser.add_argument("--nz", type=int, default=100)
    parser.add_argument("--ngf", type=int, default=64)
    parser.add_argument("--ndf", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--sample_every", type=int, default=1, help="Save sample every N epochs")
    parser.add_argument("--save_every", type=int, default=1, help="Save checkpoint every N epochs")
    parser.add_argument(
        "--tensorboard",
        action="store_true",
        help="Log training metrics to TensorBoard under out_dir/tensorboard",
    )
    parser.add_argument(
        "--tb_log_every",
        type=int,
        default=1,
        help="Write TensorBoard scalars every N training steps",
    )
    parser.add_argument("--resume", type=str, default="", help="Path to checkpoint to resume from")
    parser.add_argument("--d_steps", type=int, default=1, help="Discriminator updates per mini-batch")
    parser.add_argument(
        "--real_label_min",
        type=float,
        default=0.9,
        help="Lower bound of soft labels for real examples",
    )
    parser.add_argument(
        "--real_label_max",
        type=float,
        default=1.0,
        help="Upper bound of soft labels for real examples",
    )
    parser.add_argument(
        "--fake_label_min",
        type=float,
        default=0.0,
        help="Lower bound of soft labels for fake examples",
    )
    parser.add_argument(
        "--fake_label_max",
        type=float,
        default=0.1,
        help="Upper bound of soft labels for fake examples",
    )
    parser.add_argument(
        "--label_flip_prob",
        type=float,
        default=0.0,
        help="Probability of flipping labels as a stability heuristic",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _sample_targets(batch_size: int, low: float, high: float, device: torch.device) -> torch.Tensor:
    if abs(high - low) < 1e-8:
        return torch.full((batch_size,), low, device=device)
    return torch.empty(batch_size, device=device).uniform_(low, high)


def _maybe_flip_labels(targets: torch.Tensor, prob: float) -> torch.Tensor:
    if prob <= 0.0:
        return targets
    flip_mask = torch.rand_like(targets) < prob
    return torch.where(flip_mask, 1.0 - targets, targets)


def _validate_args(args) -> None:
    if args.image_size != 64:
        raise ValueError("This DCGAN implementation expects --image_size 64.")
    if args.d_steps < 1:
        raise ValueError("--d_steps must be >= 1.")
    if args.tb_log_every < 1:
        raise ValueError("--tb_log_every must be >= 1.")
    bounds = [
        ("real_label_min", args.real_label_min),
        ("real_label_max", args.real_label_max),
        ("fake_label_min", args.fake_label_min),
        ("fake_label_max", args.fake_label_max),
        ("label_flip_prob", args.label_flip_prob),
    ]
    for name, value in bounds:
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"{name} must be in [0, 1].")
    if args.real_label_min > args.real_label_max:
        raise ValueError("real_label_min must be <= real_label_max.")
    if args.fake_label_min > args.fake_label_max:
        raise ValueError("fake_label_min must be <= fake_label_max.")


def main():
    args = parse_args()
    _validate_args(args)
    seed_everything(args.seed)

    out_dir = ensure_dir(args.out_dir)
    ckpt_dir = ensure_dir(out_dir / "checkpoints")
    sample_dir = ensure_dir(out_dir / "samples")

    device = resolve_device(args.device)
    loader = build_dataloader(
        data_root=args.data_root,
        style=args.style,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        drop_last=True,
    )

    net_g = Generator(nz=args.nz, ngf=args.ngf).to(device)
    net_d = Discriminator(ndf=args.ndf).to(device)
    net_g.apply(weights_init)
    net_d.apply(weights_init)

    # Keep logits in D and use BCEWithLogits for numerical stability.
    criterion = nn.BCEWithLogitsLoss()
    optimizer_d = optim.Adam(net_d.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    optimizer_g = optim.Adam(net_g.parameters(), lr=args.lr, betas=(args.beta1, 0.999))

    start_epoch = 1
    global_step = 0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        net_g.load_state_dict(ckpt["net_g"])
        net_d.load_state_dict(ckpt["net_d"])
        optimizer_g.load_state_dict(ckpt["opt_g"])
        optimizer_d.load_state_dict(ckpt["opt_d"])
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt.get("global_step", 0)

    config = vars(args).copy()
    config["device_resolved"] = str(device)
    config["num_images"] = len(loader.dataset)
    save_json(config, out_dir / "train_config.json")

    tb_writer = None
    if args.tensorboard:
        if SummaryWriter is None:
            raise ImportError(
                "TensorBoard logging requires the 'tensorboard' package. "
                "Install it with: pip install tensorboard"
            )
        tb_writer = SummaryWriter(log_dir=str(out_dir / "tensorboard"))

    fixed_noise = torch.randn(64, args.nz, 1, 1, device=device)
    losses_path = out_dir / "losses.csv"
    write_header = not losses_path.exists() or start_epoch == 1

    with open(losses_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "global_step",
                "epoch",
                "batch_idx",
                "loss_d",
                "loss_g",
                "d_x",
                "d_g_z1",
                "d_g_z2",
            ],
        )
        if write_header:
            writer.writeheader()

        for epoch in range(start_epoch, args.epochs + 1):
            progress = tqdm(
                enumerate(loader),
                total=len(loader),
                desc=f"Epoch {epoch}/{args.epochs}",
            )
            for batch_idx, real in progress:
                real = real.to(device, non_blocking=True)
                bsz = real.size(0)

                d_x = 0.0
                d_g_z1 = 0.0
                loss_d_value = 0.0

                for _ in range(args.d_steps):
                    net_d.zero_grad(set_to_none=True)

                    logits_real = net_d(real)
                    target_real = _sample_targets(
                        bsz, args.real_label_min, args.real_label_max, device
                    )
                    target_real = _maybe_flip_labels(target_real, args.label_flip_prob)
                    loss_d_real = criterion(logits_real, target_real)

                    noise = torch.randn(bsz, args.nz, 1, 1, device=device)
                    fake = net_g(noise)
                    logits_fake = net_d(fake.detach())
                    target_fake = _sample_targets(
                        bsz, args.fake_label_min, args.fake_label_max, device
                    )
                    target_fake = _maybe_flip_labels(target_fake, args.label_flip_prob)
                    loss_d_fake = criterion(logits_fake, target_fake)

                    loss_d = loss_d_real + loss_d_fake
                    loss_d.backward()
                    optimizer_d.step()

                    loss_d_value = float(loss_d.item())
                    d_x = float(torch.sigmoid(logits_real).mean().item())
                    d_g_z1 = float(torch.sigmoid(logits_fake).mean().item())

                net_g.zero_grad(set_to_none=True)
                noise = torch.randn(bsz, args.nz, 1, 1, device=device)
                fake_for_g = net_g(noise)
                logits_fake_for_g = net_d(fake_for_g)
                target_for_g = _sample_targets(
                    bsz, args.real_label_min, args.real_label_max, device
                )
                loss_g = criterion(logits_fake_for_g, target_for_g)
                loss_g.backward()
                optimizer_g.step()

                d_g_z2 = float(torch.sigmoid(logits_fake_for_g).mean().item())
                writer.writerow(
                    {
                        "global_step": global_step,
                        "epoch": epoch,
                        "batch_idx": batch_idx,
                        "loss_d": loss_d_value,
                        "loss_g": float(loss_g.item()),
                        "d_x": d_x,
                        "d_g_z1": d_g_z1,
                        "d_g_z2": d_g_z2,
                    }
                )
                f.flush()

                if tb_writer is not None and global_step % args.tb_log_every == 0:
                    tb_writer.add_scalar("loss/discriminator", loss_d_value, global_step)
                    tb_writer.add_scalar("loss/generator", float(loss_g.item()), global_step)
                    tb_writer.add_scalar("scores/d_x", d_x, global_step)
                    tb_writer.add_scalar("scores/d_g_z1", d_g_z1, global_step)
                    tb_writer.add_scalar("scores/d_g_z2", d_g_z2, global_step)

                progress.set_postfix(
                    loss_d=f"{loss_d_value:.4f}",
                    loss_g=f"{loss_g.item():.4f}",
                    d_x=f"{d_x:.3f}",
                    d_g_z2=f"{d_g_z2:.3f}",
                )
                global_step += 1

            if epoch % args.sample_every == 0:
                with torch.no_grad():
                    fake_fixed = net_g(fixed_noise).detach().cpu()
                save_sample_grid(fake_fixed, sample_dir / f"epoch_{epoch:03d}.png", nrow=8)
                if tb_writer is not None:
                    tb_writer.add_images(
                        "samples/fixed_noise",
                        ((fake_fixed + 1.0) / 2.0).clamp(0.0, 1.0),
                        global_step,
                    )

            if epoch % args.save_every == 0:
                ckpt = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "net_g": net_g.state_dict(),
                    "net_d": net_d.state_dict(),
                    "opt_g": optimizer_g.state_dict(),
                    "opt_d": optimizer_d.state_dict(),
                    "args": vars(args),
                }
                torch.save(ckpt, ckpt_dir / f"epoch_{epoch:03d}.pt")

    if tb_writer is not None:
        tb_writer.close()


if __name__ == "__main__":
    main()
