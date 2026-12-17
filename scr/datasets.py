"""CIFAR-10 / CIFAR-100 数据加载与预处理（离线可用）。

- 32×32 图像 resize 到 224（配合 ImageNet 预训练权重）+ ImageNet 归一化。
- 固定种子把 50k 训练集划分为 45k 训练 + 5k 验证，10k 测试集留作最终评测。
- dataset: "cifar10" / "cifar100"
- train_fraction: 少样本实验用的训练集比例（1.0 = 全量；0.1 = 10%）
"""
import torch
from torch.utils.data import DataLoader, random_split, Subset
from torchvision import datasets, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DATASET_CLASSES = {
    "cifar10": datasets.CIFAR10,
    "cifar100": datasets.CIFAR100,
}


def build_transforms(train: bool):
    if train:
        return transforms.Compose([
            transforms.Resize(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_dataloaders(root, batch_size, num_workers=2, val_ratio=0.1, seed=0,
                    dataset="cifar10", train_fraction=1.0):
    cls = DATASET_CLASSES[dataset]
    train_full = cls(root=root, train=True, download=False,
                     transform=build_transforms(True))
    test = cls(root=root, train=False, download=False,
               transform=build_transforms(False))

    val_size = int(len(train_full) * val_ratio)
    train_size = len(train_full) - val_size
    gen = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(train_full, [train_size, val_size], generator=gen)

    # 少样本：只取训练集的一部分；验证/测试集保持完整，保证与全量实验可比
    if 0 < train_fraction < 1.0:
        n = max(1, int(len(train_ds) * train_fraction))
        g2 = torch.Generator().manual_seed(seed)
        sub = torch.randperm(len(train_ds), generator=g2)[:n].tolist()
        train_ds = Subset(train_ds, sub)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader, test_loader
