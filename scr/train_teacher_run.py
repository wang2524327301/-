"""一键运行：训练教师模型（ResNet-50）。

改 DATASET / EPOCHS 后点 ▶ 运行。
- DATASET="cifar10" → 输出 runs/teacher/
- DATASET="cifar100" → 输出 runs_cifar100/teacher/
"""
import os
import torch
from types import SimpleNamespace

from models import build_teacher
from datasets import get_dataloaders
from trainer import set_seed, train_model

# ==================== 参数区（在这里改） ====================
DATA_ROOT = r"C:\Users\王康杰\Desktop\-\data"
SCR = r"C:\Users\王康杰\Desktop\-\scr"

DATASET = "cifar100"          # "cifar10" 或 "cifar100"
NUM_CLASSES = 10 if DATASET == "cifar10" else 100
RUNS_ROOT = os.path.join(SCR, "runs") if DATASET == "cifar10" else os.path.join(SCR, f"runs_{DATASET}")
OUT_DIR = os.path.join(RUNS_ROOT, "teacher")

EPOCHS = 15          # CIFAR-100 可适当加到 15~20
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
SEED = 0
NUM_WORKERS = 2
WEIGHTS = "v2"
# =========================================================


def main():
    args = SimpleNamespace(
        data_root=DATA_ROOT, out_dir=OUT_DIR, epochs=EPOCHS,
        batch_size=BATCH_SIZE, lr=LR, weight_decay=WEIGHT_DECAY,
        seed=SEED, num_workers=NUM_WORKERS, weights=WEIGHTS,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    print(f"[teacher] dataset={DATASET} | classes={NUM_CLASSES} | device={args.device} | "
          f"epochs={args.epochs} | batch={args.batch_size} | lr={args.lr}")

    set_seed(args.seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    train_loader, val_loader, _ = get_dataloaders(
        args.data_root, args.batch_size, num_workers=args.num_workers,
        seed=args.seed, dataset=DATASET)
    model = build_teacher(weights=args.weights, num_classes=NUM_CLASSES)
    train_model(model, train_loader, val_loader, args, tag="teacher")


if __name__ == "__main__":
    main()
