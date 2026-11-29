"""一键运行：训练「无蒸馏」学生基线（MobileNetV2，默认从零）。

用法：直接点 VSCode 右上角 ▶ 运行即可。
改参数就改下面「参数区」的变量（重点是 EPOCHS 轮次）。
"""
import torch
from types import SimpleNamespace

from models import build_student
from datasets import get_dataloaders
from trainer import set_seed, train_model

# ==================== 参数区（在这里改） ====================
DATA_ROOT    = r"C:\Users\王康杰\Desktop\-\data"          # 含 cifar-10-batches-py/ 的目录
OUT_DIR      = r"C:\Users\王康杰\Desktop\-\scr\runs\student_scratch"

EPOCHS       = 60           # ← 轮次在这里改
BATCH_SIZE   = 64
LR           = 1e-2        # 从零训练用 1e-2；若 PRETRAINED=True 改成 1e-3
WEIGHT_DECAY = 1e-4
SEED         = 0
NUM_WORKERS  = 2
PRETRAINED   = False       # False = 从零（基线）；True = ImageNet 预训练初始化
# ===========================================================


def main():
    args = SimpleNamespace(
        data_root=DATA_ROOT, out_dir=OUT_DIR, epochs=EPOCHS,
        batch_size=BATCH_SIZE, lr=LR, weight_decay=WEIGHT_DECAY,
        seed=SEED, num_workers=NUM_WORKERS, pretrained=PRETRAINED,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    print(f"[student] device={args.device} | epochs={args.epochs} | "
          f"batch={args.batch_size} | lr={args.lr} | pretrained={args.pretrained}")

    set_seed(args.seed)
    # 速度优化：关掉确定性算法（想严格逐位复现就改回 True / False）
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    train_loader, val_loader, _ = get_dataloaders(
        args.data_root, args.batch_size, num_workers=args.num_workers, seed=args.seed)
    model = build_student(pretrained=args.pretrained)
    tag = "student_pretrained" if args.pretrained else "student_scratch"
    train_model(model, train_loader, val_loader, args, tag=tag)


if __name__ == "__main__":
    main()