"""CIFAR-10 数据加载与预处理（离线可用）。

关键设计：
- 预训练权重基于 ImageNet（224×224），因此把 CIFAR-10 的 32×32 图像
  统一 resize 到 224×224，并使用 ImageNet 的归一化均值/方差。
- 用固定随机种子把 50k 训练集划分为 45k 训练 + 5k 验证，
  10k 官方测试集保留做最终评测（避免信息泄漏、保证实验可复现）。
"""
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NUM_CLASSES = 10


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


def get_dataloaders(root, batch_size, num_workers=2, val_ratio=0.1, seed=0):
    train_full = datasets.CIFAR10(root=root, train=True, download=False,
                                  transform=build_transforms(True))
    test = datasets.CIFAR10(root=root, train=False, download=False,
                            transform=build_transforms(False))

    val_size = int(len(train_full) * val_ratio)
    train_size = len(train_full) - val_size
    gen = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(train_full, [train_size, val_size], generator=gen)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader, test_loader