"""一键运行：训练 ViT-B/16 教师（H3 跨结构蒸馏用）。

改 DATASET / EPOCHS 后点 ▶ 运行。
- DATASET="cifar10" → 输出 runs/vit_teacher/
- DATASET="cifar100" → 输出 runs_cifar100/vit_teacher/
"""
import os
import torch
from types import SimpleNamespace

from models import build_vit_teacher
from datasets import get_dataloaders
from trainer import set_seed, train_model

# ==================== 参数区 ====================
DATA_ROOT = r"C:\Users\王康杰\Desktop\-\data"
SCR = r"C:\Users\王康杰\Desktop\-\scr"

DATASET = "cifar10"          # "cifar10" 或 "cifar100"
NUM_CLASSES = 10 if DATASET == "cifar10" else 100
RUNS_ROOT = os.path.join(SCR, "runs") if DATASET == "cifar10" else os.path.join(SCR, f"runs_{DATASET}")
OUT_DIR = os.path.join(RUNS_ROOT, "vit_teacher")

EPOCHS = 5               # ViT 是 ImageNet 预训练，5 轮足够；想更准可加
BATCH_SIZE = 32          # ViT 显存占用大，用 32 更稳（OOM 就再降）
LR = 5e-4                # ViT 微调建议更低学习率
VIT_ARCH = "vit_b_32"    # "vit_b_32"（快，推荐）或 "vit_b_16"（慢但强一点）
WEIGHT_DECAY = 1e-4
SEED = 0
NUM_WORKERS = 2
# ================================================


def main():
    args = SimpleNamespace(
        data_root=DATA_ROOT, out_dir=OUT_DIR, epochs=EPOCHS,
        batch_size=BATCH_SIZE, lr=LR, weight_decay=WEIGHT_DECAY,
        seed=SEED, num_workers=NUM_WORKERS,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    print(f"[vit_teacher] arch={VIT_ARCH} | dataset={DATASET} | device={args.device} | "
          f"epochs={args.epochs} | batch={args.batch_size} | lr={args.lr}")

    set_seed(args.seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    train_loader, val_loader, _ = get_dataloaders(
        args.data_root, args.batch_size, num_workers=args.num_workers,
        seed=args.seed, dataset=DATASET)
    model = build_vit_teacher(arch=VIT_ARCH, num_classes=NUM_CLASSES)
    train_model(model, train_loader, val_loader, args, tag="vit_teacher")


if __name__ == "__main__":
    main()
