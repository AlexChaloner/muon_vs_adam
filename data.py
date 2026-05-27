"""CIFAR-10 dataloaders with standard augmentation, sourced from HuggingFace."""

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import numpy as np


class HFCifar10(Dataset):
    """Wraps a HuggingFace CIFAR-10 split with torchvision transforms."""

    def __init__(self, hf_split, transform=None):
        self.data = hf_split
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        img = item["img"]
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.array(img))
        label = item["label"]
        if self.transform:
            img = self.transform(img)
        return img, label


def get_cifar10_loaders(
    data_dir: str = "./data",
    batch_size: int = 128,
    num_workers: int = 4,
) -> tuple[DataLoader, DataLoader]:
    """Returns (train_loader, val_loader) for CIFAR-10 via HuggingFace datasets."""
    from datasets import load_dataset

    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    ds = load_dataset("uoft-cs/cifar10", cache_dir=data_dir)
    train_ds = HFCifar10(ds["train"], transform=train_transform)
    val_ds = HFCifar10(ds["test"], transform=val_transform)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=256, shuffle=False,
        num_workers=num_workers, pin_memory=True, persistent_workers=True,
    )
    return train_loader, val_loader
