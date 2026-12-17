"""一键运行：多范式融合蒸馏（KD + FitNets特征 + AT注意力）。

L = ALPHA*CE + BETA*KD(T) + GAMMA*MSE(学生池化特征投影, 教师池化特征)
             + DELTA*MSE(学生注意力图, 教师注意力图)

改 DATASET / TRAIN_FRACTION / BETA / GAMMA / DELTA 后点 ▶。
输出：runs*/distill_fusion[_fracXX]/best.pth + history.json
"""
import os
import json
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import build_teacher, build_student
from datasets import get_dataloaders
from trainer import set_seed, evaluate

# ==================== 参数区（在这里改） ====================
DATA_ROOT = r"C:\Users\王康杰\Desktop\-\data"
SCR = r"C:\Users\王康杰\Desktop\-\scr"

DATASET = "cifar10"          # "cifar10" 或 "cifar100"
NUM_CLASSES = 10 if DATASET == "cifar10" else 100
RUNS_ROOT = os.path.join(SCR, "runs") if DATASET == "cifar10" else os.path.join(SCR, f"runs_{DATASET}")

TRAIN_FRACTION = 1.0
_suffix = "" if TRAIN_FRACTION == 1.0 else f"_frac{int(TRAIN_FRACTION * 100)}"
TEACHER_PATH = os.path.join(RUNS_ROOT, "teacher", "teacher_best.pth")
OUT_DIR = os.path.join(RUNS_ROOT, "distill_fusion" + _suffix)

EPOCHS = 60
BATCH_SIZE = 64
LR = 1e-2
WEIGHT_DECAY = 1e-4
TEMPERATURE = 4.0
ALPHA = 0.5      # CE 权重
BETA = 0.5       # KD 权重
GAMMA = 0.5      # 特征损失权重
DELTA = 0.5      # 注意力损失权重
SEED = 0
NUM_WORKERS = 2
# =========================================================


def kd_term(s_logits, t_logits, T):
    return F.kl_div(
        F.log_softmax(s_logits / T, dim=1),
        F.softmax(t_logits / T, dim=1),
        reduction="batchmean",
    ) * (T * T)


class Grab:
    """forward hook：抓某一层输出。"""

    def __init__(self):
        self.out = None

    def __call__(self, module, inp, out):
        self.out = out


def att_map(x):
    """(B,C,H,W) -> (B,H,W)：通道平方和 + 样本级 L2 归一化。"""
    a = (x ** 2).sum(dim=1)
    return a / (a.flatten(1).norm(dim=1, keepdim=True).view(-1, 1, 1) + 1e-8)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[fusion] dataset={DATASET} | fraction={TRAIN_FRACTION} | device={device} | "
          f"epochs={EPOCHS} | ALPHA={ALPHA} BETA={BETA} GAMMA={GAMMA} DELTA={DELTA}")

    set_seed(SEED)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    train_loader, val_loader, _ = get_dataloaders(
        DATA_ROOT, BATCH_SIZE, num_workers=NUM_WORKERS, seed=SEED,
        dataset=DATASET, train_fraction=TRAIN_FRACTION)

    teacher = build_teacher(num_classes=NUM_CLASSES)
    teacher.load_state_dict(torch.load(TEACHER_PATH, map_location="cpu", weights_only=True))
    teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad = False

    student = build_student(pretrained=False, num_classes=NUM_CLASSES).to(device)

    tg, sg = Grab(), Grab()
    teacher.layer4.register_forward_hook(tg)     # (B,2048,7,7)
    student.features.register_forward_hook(sg)   # (B,1280,7,7)
    proj = nn.Linear(1280, 2048).to(device)      # 学生池化特征 -> 教师维度

    optimizer = torch.optim.SGD(list(student.parameters()) + list(proj.parameters()),
                                lr=LR, momentum=0.9, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"dataset": DATASET, "train_fraction": TRAIN_FRACTION,
                   "epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LR,
                   "temperature": TEMPERATURE, "alpha": ALPHA, "beta": BETA,
                   "gamma": GAMMA, "delta": DELTA, "seed": SEED,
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

            t_feat = F.adaptive_avg_pool2d(tg.out, 1).flatten(1).detach()   # (B,2048)
            s_feat = F.adaptive_avg_pool2d(sg.out, 1).flatten(1)            # (B,1280)

            ce = F.cross_entropy(s_logits, y)
            kd = kd_term(s_logits, t_logits, TEMPERATURE)
            feat = F.mse_loss(proj(s_feat), t_feat)
            at = F.mse_loss(att_map(sg.out), att_map(tg.out.detach()))

            loss = ALPHA * ce + BETA * kd + GAMMA * feat + DELTA * at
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
        print(f"[fusion] epoch {epoch:3d}/{EPOCHS} | "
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
