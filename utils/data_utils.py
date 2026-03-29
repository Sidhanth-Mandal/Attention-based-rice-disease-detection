"""
utils/data_utils.py — Dataset transforms and DataLoader construction.
"""
import os
from torchvision import transforms, datasets
from torch.utils.data import DataLoader


def get_transforms(split: str) -> transforms.Compose:
    """Return augmentation pipeline for 'train' or 'val'."""
    if split == "train":
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2,
                                   saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
    else:  # val / test
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])


def get_dataloaders(config) -> tuple:
    """
    Build train and validation DataLoaders from config paths.

    Returns:
        (train_loader, val_loader, class_names)
    """
    train_dataset = datasets.ImageFolder(
        root=config.TRAIN_DIR,
        transform=get_transforms("train"),
    )
    val_dataset = datasets.ImageFolder(
        root=config.VAL_DIR,
        transform=get_transforms("val"),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
    )

    class_names = train_dataset.classes
    print(f"[Data] Train samples : {len(train_dataset)}")
    print(f"[Data] Val   samples : {len(val_dataset)}")
    print(f"[Data] Classes ({len(class_names)}) : {class_names}")

    return train_loader, val_loader, class_names
