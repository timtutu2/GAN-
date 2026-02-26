from __future__ import annotations

from pathlib import Path
from typing import Iterable

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _is_image(path: Path) -> bool:
    return path.suffix.lower() in IMG_EXTS


def _collect_images(root: Path, style: str = "all") -> list[Path]:
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    if style.lower() == "all":
        paths: Iterable[Path] = root.rglob("*")
    else:
        style_dir = root / style
        if not style_dir.exists():
            raise FileNotFoundError(f"Style directory not found: {style_dir}")
        paths = style_dir.rglob("*")

    images = sorted([p for p in paths if p.is_file() and _is_image(p)])
    if not images:
        scope = str(root) if style.lower() == "all" else str(root / style)
        raise RuntimeError(f"No images found under: {scope}")
    return images


class WikiArtDataset(Dataset):
    def __init__(self, data_root: str | Path, style: str = "all", image_size: int = 64):
        self.data_root = Path(data_root)
        self.style = style
        self.image_paths = _collect_images(self.data_root, style=self.style)
        self.transform = transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        path = self.image_paths[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
            tensor = self.transform(img)
        return tensor


def build_dataloader(
    data_root: str | Path,
    style: str = "all",
    image_size: int = 64,
    batch_size: int = 128,
    num_workers: int = 4,
    shuffle: bool = True,
    drop_last: bool = True,
) -> DataLoader:
    dataset = WikiArtDataset(data_root=data_root, style=style, image_size=image_size)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
    )
    return loader

