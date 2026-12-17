"""H2 消融实验：温度 T × 软标签权重 alpha 网格。

修改 CONFIGS 后点 ▶ 运行，会依次跑多组；每组写入 runs/ablation/<tag>/ 独立目录，
所以中途崩了也不会丢掉已完成的组。

注意：消融统一 EPOCHS=30（比正式实验少），只用于比较「相对趋势」，
不是拿绝对精度去和正式实验的 60 轮比。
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

# ==================== 参数区 ====================
DATA_ROOT = r"C:\Users\王康杰\Desktop\-\data"
SCR = r"C:\Users\王康杰\Desktop\-\scr"
TEACHER_PATH = os.path.join(SCR, "runs", "teacher", "teacher_best.pth")
OUT_ROOT = os.path.join(SCR, "runs", "ablation")

EPOCHS = 30
BATCH_SIZE = 64
LR = 1e-2
WEIGHT_DECAY = 1e-4
SEED = 0
NUM_WORKERS = 2

CONFIGS = [
    {"T": 2.0, "alpha": 0.5},
    {"T": 4.0, "alpha": 0.5},
    {"T": 8.0, "alpha": 0.5},
    {"T": 4.0, "alpha": 0.3},
    {"T": 4.0, "alpha": 0.7},
]
# ================================================


def kd_loss(s_logits, t_logits, y, T, alpha):
    ce = F.cross_entropy(s_logits, y)
    kd = F.kl_div(
        F.log_softmax(s_logits / T, dim=1),
        F.softmax(t_logits / T, dim=1),
        reduction="batchmean",
    ) * (T * T)
    return alpha * ce + (1.0 - alpha) * kd


def run_one(cfg, teacher, train_loader, val_loader, device):
    T, alpha = cfg["T"], cfg["alpha"]
    tag = f"T{T}_a{alpha}"
    out_dir = os.path.join(OUT_ROOT, tag)
    os.makedirs(out_dir, exist_ok=True)

    set_seed(SEED)
    student = build_student(pretrained=False).to(device)
    optimizer = torch.optim.SGD(student.parameters(), lr=LR,
                                momentum=0.9, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()

    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    best, hist = 0.0, []
    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        student.train()
        rl, cor, tot = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            with torch.no_grad():
                t_logits = teacher(x)
            s_logits = student(x)
            loss = kd_loss(s_logits, t_logits, y, T, alpha)
            loss.backward()
            optimizer.step()
            rl += loss.item() * x.size(0)
            cor += (s_logits.argmax(1) == y).sum().item()
            tot += y.size(0)
        scheduler.step()
        _, va = evaluate(student, val_loader, criterion, device)
        hist.append({"epoch": ep, "train_loss": round(rl / tot, 6),
                     "val_acc": round(va, 6), "seconds": round(time.time() - t0, 2)})
        print(f"[{tag}] ep {ep:2d}/{EPOCHS} | val_acc {va:.4f} | {time.time() - t0:.0f}s", flush=True)
        if va > best:
            best = va
            torch.save(student.state_dict(), os.path.join(out_dir, "best.pth"))

    with open(os.path.join(out_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(hist, f, indent=2)
    print(f"[{tag}] DONE  best val_acc = {best:.4f}\n", flush=True)
    return tag, best


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ablation] device={device} | 共 {len(CONFIGS)} 组 | 每组 {EPOCHS} 轮")
    set_seed(SEED)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    train_loader, val_loader, _ = get_dataloaders(
        DATA_ROOT, BATCH_SIZE, num_workers=NUM_WORKERS, seed=SEED)

    teacher = build_teacher()
    teacher.load_state_dict(torch.load(TEACHER_PATH, map_location="cpu", weights_only=True))
    teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad = False

    results = []
    for cfg in CONFIGS:
        results.append(run_one(cfg, teacher, train_loader, val_loader, device))

    print("===== 消融汇总（best val_acc）=====")
    for tag, acc in results:
        print(f"{tag}: {acc:.4f}")


if __name__ == "__main__":
    main()
