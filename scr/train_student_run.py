"""一键运行：「无蒸馏」学生基线（MobileNetV2，默认从零）。

改 DATASET / TRAIN_FRACTION / EPOCHS 后点 ▶ 运行。
- TRAIN_FRACTION=1.0 → 输出 student_scratch/
- TRAIN_FRACTION=0.1 → 输出 student_scratch_frac10/（少样本）
"""
import os
import torch
from types import SimpleNamespace

from models import build_student
from datasets import get_dataloaders
from trainer import set_seed, train_model

# ==================== 参数区（在这里改） ====================
DATA_ROOT = r"C:\Users\王康杰\Desktop\-\data"
SCR = r"C:\Users\王康杰\Desktop\-\scr"

DATASET = "cifar10"          # "cifar10" 或 "cifar100"
NUM_CLASSES = 10 if DATASET == "cifar10" else 100
RUNS_ROOT = os.path.join(SCR, "runs") if DATASET == "cifar10" else os.path.join(SCR, f"runs_{DATASET}")

TRAIN_FRACTION = 0.01         # 1.0=全量；0.1=10%
_suffix = "" if TRAIN_FRACTION == 1.0 else f"_frac{int(TRAIN_FRACTION * 100)}"
OUT_DIR = os.path.join(RUNS_ROOT, "student_scratch" + _suffix)

EPOCHS = 60
BATCH_SIZE = 64
LR = 1e-2
WEIGHT_DECAY = 1e-4
SEED = 0
NUM_WORKERS = 2
PRETRAINED = False
# =========================================================


def main():
    args = SimpleNamespace(
        data_root=DATA_ROOT, out_dir=OUT_DIR, epochs=EPOCHS,
        batch_size=BATCH_SIZE, lr=LR, weight_decay=WEIGHT_DECAY,
        seed=SEED, num_workers=NUM_WORKERS, pretrained=PRETRAINED,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    print(f"[student] dataset={DATASET} | fraction={TRAIN_FRACTION} | device={args.device} | "
          f"epochs={args.epochs} | batch={args.batch_size} | lr={args.lr}")

    set_seed(args.seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    train_loader, val_loader, _ = get_dataloaders(
        args.data_root, args.batch_size, num_workers=args.num_workers,
        seed=args.seed, dataset=DATASET, train_fraction=TRAIN_FRACTION)
    model = build_student(pretrained=args.pretrained, num_classes=NUM_CLASSES)
    tag = "student_pretrained" if args.pretrained else "student_scratch"
    train_model(model, train_loader, val_loader, args, tag=tag)


if __name__ == "__main__":
    main()
