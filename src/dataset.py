# src/dataset.py
# Data loading and augmentation for plant disease classification

import os
import sys
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def get_transforms(img_size: int = 160, is_train: bool = True):
    """
    Returns transforms for training or validation.
    CPU-friendly: no heavy augmentations like CutMix/AutoAugment.
    """
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std  = [0.229, 0.224, 0.225]

    if is_train:
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3,
                                   saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(imagenet_mean, imagenet_std),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(int(img_size * 1.1)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(imagenet_mean, imagenet_std),
        ])


def get_data_loaders(
    data_dir: str,
    img_size: int = 160,
    batch_size: int = 16,
    num_workers: int = 0,   # 0 is safest on Windows
):
    """
    Build train and validation DataLoaders from a directory structured as:
        data_dir/train/<class_name>/*.jpg
        data_dir/val/<class_name>/*.jpg

    Returns:
        train_loader, val_loader, class_names (list[str])
    """
    data_dir = Path(data_dir)

    train_dir = data_dir / "train"
    val_dir   = data_dir / "val"

    if not train_dir.exists():
        raise FileNotFoundError(
            f"Training folder not found: {train_dir}\n"
            "Run setup_data.py first to extract the dataset."
        )
    if not val_dir.exists():
        raise FileNotFoundError(
            f"Validation folder not found: {val_dir}\n"
            "Run setup_data.py first to extract the dataset."
        )

    train_dataset = datasets.ImageFolder(
        root=str(train_dir),
        transform=get_transforms(img_size, is_train=True),
    )
    val_dataset = datasets.ImageFolder(
        root=str(val_dir),
        transform=get_transforms(img_size, is_train=False),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,   # No benefit on CPU
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    # class_names[i] is the label for class index i
    class_names = train_dataset.classes

    print(f"  Train: {len(train_dataset):,} images | {len(train_loader)} batches")
    print(f"  Val  : {len(val_dataset):,} images | {len(val_loader)} batches")
    print(f"  Classes ({len(class_names)}): {', '.join(class_names)}\n")

    return train_loader, val_loader, class_names


def save_class_names(class_names: list, save_path: str):
    """Save class names list to JSON so the API can load it."""
    with open(save_path, "w") as f:
        json.dump(class_names, f, indent=2)
    print(f"  Class names saved to: {save_path}")


def load_class_names(path: str) -> list:
    """Load class names from JSON."""
    with open(path, "r") as f:
        return json.load(f)
