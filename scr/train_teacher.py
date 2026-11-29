"""一键运行：训练教师模型（ResNet-50）。

用法：直接点 VSCode 右上角 ▶ 运行即可。
改参数就改下面「参数区」的变量（重点是 EPOCHS 轮次）。
"""
import torch
from types import SimpleNamespace

from models import build_teacher
from datasets import get_dataloaders
from trainer import set_seed, train_model

# ==================== 参数区（在这里改） ====================
DATA_ROOT    = r"C:\Users\王康杰\Desktop\-\data"          # 含 cifar-10-batches-py/ 的目录
OUT_DIR      = r"C:\Users\王康杰\Desktop\-\scr\runs\teacher"

EPOCHS       = 10          # ← 轮次在这里改
BATCH_SIZE   = 64
LR           = 1e-3        # 微调预训练模型用 1e-3
WEIGHT_DECAY = 1e-4
SEED         = 0
NUM_WORKERS  = 2
WEIGHTS      = "v2"        # v2 = resnet50-11ad3fa6.pth；v1 = resnet50-0676ba61.pth
# ===========================================================


def main():
    args = SimpleNamespace(
        data_root=DATA_ROOT, out_dir=OUT_DIR, epochs=EPOCHS,
        batch_size=BATCH_SIZE, lr=LR, weight_decay=WEIGHT_DECAY,
        seed=SEED, num_workers=NUM_WORKERS, weights=WEIGHTS,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    print(f"[teacher] device={args.device} | epochs={args.epochs} | "
          f"batch={args.batch_size} | lr={args.lr}")

    set_seed(args.seed)
    # 速度优化：关掉确定性算法（想严格逐位复现就改回 True / False）
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    train_loader, val_loader, _ = get_dataloaders(
        args.data_root, args.batch_size, num_workers=args.num_workers, seed=args.seed)
    model = build_teacher(weights=args.weights)
    train_model(model, train_loader, val_loader, args, tag="teacher")


if __name__ == "__main__":
    main()