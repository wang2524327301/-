"""一键运行：知识蒸馏训练（教师 → 学生）。

改 DATASET / TEACHER_TYPE / TRAIN_FRACTION / EPOCHS / TEMPERATURE / ALPHA 后点 ▶。
- TEACHER_TYPE="resnet" → 教师 runs*/teacher/teacher_best.pth → 输出 student_distill
- TEACHER_TYPE="vit"    → 教师 runs*/vit_teacher/teacher_best.pth → 输出 student_distill_vit
- TRAIN_FRACTION<1.0    → 少样本，输出目录自动加 _fracXX 后缀
"""
import os
import json
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import build_teacher, build_vit_teacher, build_student
from datasets import get_dataloaders
from trainer import set_seed, evaluate

# ==================== 参数区（在这里改） ====================
DATA_ROOT = r"C:\Users\王康杰\Desktop\-\data"
SCR = r"C:\Users\王康杰\Desktop\-\scr"

DATASET = "cifar10"          # "cifar10" 或 "cifar100"
NUM_CLASSES = 10 if DATASET == "cifar10" else 100
RUNS_ROOT = os.path.join(SCR, "runs") if DATASET == "cifar10" else os.path.join(SCR, f"runs_{DATASET}")

TEACHER_TYPE = "vit"      # "resnet" 或 "vit"
VIT_ARCH = "vit_b_32"        # TEACHER_TYPE="vit" 时用：vit_b_32（快）或 vit_b_16
TRAIN_FRACTION = 0.01         # 1.0=全量；0.1=10%

_suffix = "" if TRAIN_FRACTION == 1.0 else f"_frac{int(TRAIN_FRACTION * 100)}"
_tdir = "teacher" if TEACHER_TYPE == "resnet" else "vit_teacher"
_tname = "teacher_best.pth" if TEACHER_TYPE == "resnet" else "vit_teacher_best.pth"
_bdir = "student_distill" if TEACHER_TYPE == "resnet" else "student_distill_vit"
TEACHER_PATH = os.path.join(RUNS_ROOT, _tdir, _tname)
OUT_DIR = os.path.join(RUNS_ROOT, _bdir + _suffix)

EPOCHS = 60
BATCH_SIZE = 64
LR = 1e-2
WEIGHT_DECAY = 1e-4
TEMPERATURE = 4.0
ALPHA = 0.5
SEED = 0
NUM_WORKERS = 2
# =========================================================


def kd_loss(student_logits, teacher_logits, labels, T, alpha):
    ce = F.cross_entropy(student_logits, labels)
    kd = F.kl_div(
        F.log_softmax(student_logits / T, dim=1),
        F.softmax(teacher_logits / T, dim=1),
        reduction="batchmean",
    ) * (T * T)
    return alpha * ce + (1.0 - alpha) * kd


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[distill] dataset={DATASET} | teacher={TEACHER_TYPE} | fraction={TRAIN_FRACTION} | "
          f"device={device} | epochs={EPOCHS} | batch={BATCH_SIZE} | T={TEMPERATURE} | alpha={ALPHA}")

    set_seed(SEED)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    train_loader, val_loader, _ = get_dataloaders(
        DATA_ROOT, BATCH_SIZE, num_workers=NUM_WORKERS, seed=SEED,
        dataset=DATASET, train_fraction=TRAIN_FRACTION)

    if TEACHER_TYPE == "vit":
        teacher = build_vit_teacher(arch=VIT_ARCH, num_classes=NUM_CLASSES)
    else:
        teacher = build_teacher(num_classes=NUM_CLASSES)
    teacher.load_state_dict(torch.load(TEACHER_PATH, map_location="cpu", weights_only=True))
    teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad = False

    student = build_student(pretrained=False, num_classes=NUM_CLASSES).to(device)

    optimizer = torch.optim.SGD(student.parameters(), lr=LR,
                                momentum=0.9, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"dataset": DATASET, "teacher_type": TEACHER_TYPE,
                   "train_fraction": TRAIN_FRACTION, "epochs": EPOCHS,
                   "batch_size": BATCH_SIZE, "lr": LR, "weight_decay": WEIGHT_DECAY,
                   "temperature": TEMPERATURE, "alpha": ALPHA, "seed": SEED,
                   "teacher": TEACHER_PATH}, f, indent=2, ensure_ascii=False)

    best_acc, history = 0.0, []
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        student.train()
        run_loss, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            with torch.no_grad():
                t_logits = teacher(x)
            s_logits = student(x)
            loss = kd_loss(s_logits, t_logits, y, TEMPERATURE, ALPHA)
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * x.size(0)
            correct += (s_logits.argmax(1) == y).sum().item()
            total += y.size(0)
        scheduler.step()

        train_loss = run_loss / total
        train_acc = correct / total
        val_loss, val_acc = evaluate(student, val_loader, criterion, device)

        history.append({
            "epoch": epoch, "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6), "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6), "lr": scheduler.get_last_lr()[0],
            "seconds": round(time.time() - t0, 2),
        })
        print(f"[distill] epoch {epoch:3d}/{EPOCHS} | "
              f"train_loss {train_loss:.4f} train_acc {train_acc:.4f} | "
              f"val_loss {val_loss:.4f} val_acc {val_acc:.4f} | "
              f"{(time.time() - t0):.1f}s", flush=True)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(student.state_dict(), os.path.join(OUT_DIR, "best.pth"))
            print(f"    -> saved best (val_acc {best_acc:.4f})", flush=True)

    torch.save(student.state_dict(), os.path.join(OUT_DIR, "last.pth"))
    with open(os.path.join(OUT_DIR, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    print(f"Done. best val_acc = {best_acc:.4f} | 日志/权重在 {OUT_DIR}")


if __name__ == "__main__":
    main()
