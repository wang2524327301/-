"""进阶蒸馏：特征蒸馏(feat) 与 注意力迁移(at)。

MODE = "feat"：基础 KD + 「教师/学生全局池化特征」的 MSE（FitNets 思路）。
MODE = "at"  ：基础 KD + 「空间注意力图」的 MSE（Attention Transfer）。

两者都从零训练学生，与 student_scratch（无蒸馏）、student_distill（纯 KD）
放在一起就是 4 个点，直接对比「不同蒸馏范式」。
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

MODE = "at"                 # "feat" 或 "at"
OUT_DIR = os.path.join(SCR, "runs", f"distill_{MODE}")

EPOCHS = 60
BATCH_SIZE = 64
LR = 1e-2
WEIGHT_DECAY = 1e-4
TEMPERATURE = 4.0
ALPHA = 0.5
BETA = 1.0                    # 特征/注意力损失权重
SEED = 0
NUM_WORKERS = 2
# ================================================


def kd_loss(s_logits, t_logits, y, T, alpha):
    ce = F.cross_entropy(s_logits, y)
    kd = F.kl_div(
        F.log_softmax(s_logits / T, dim=1),
        F.softmax(t_logits / T, dim=1),
        reduction="batchmean",
    ) * (T * T)
    return alpha * ce + (1.0 - alpha) * kd


class Grab:
    """forward hook：抓某一层的输出。"""

    def __init__(self):
        self.out = None

    def __call__(self, module, inp, out):
        self.out = out


def att_map(x):
    """(B,C,H,W) -> (B,H,W)：通道平方和，再按样本做 L2 归一化。"""
    a = (x ** 2).sum(dim=1)
    a = a / (a.flatten(1).norm(dim=1, keepdim=True).view(-1, 1, 1) + 1e-8)
    return a


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{MODE}] device={device} | epochs={EPOCHS} | T={TEMPERATURE} | alpha={ALPHA} | beta={BETA}")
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

    student = build_student(pretrained=False).to(device)

    t_grab, s_grab = Grab(), Grab()
    teacher.layer4.register_forward_hook(t_grab)     # (B,2048,7,7)
    student.features.register_forward_hook(s_grab)   # (B,1280,7,7)

    proj = None
    extra_params = []
    if MODE == "feat":
        proj = nn.Linear(1280, 2048).to(device)      # 学生池化特征 -> 教师维度
        extra_params = list(proj.parameters())
    elif MODE != "at":
        raise ValueError("MODE 只能是 'feat' 或 'at'")

    optimizer = torch.optim.SGD(list(student.parameters()) + extra_params,
                                lr=LR, momentum=0.9, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"mode": MODE, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
                   "lr": LR, "T": TEMPERATURE, "alpha": ALPHA, "beta": BETA,
                   "seed": SEED}, f, indent=2, ensure_ascii=False)

    best, hist = 0.0, []
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        student.train()
        rl, cor, tot = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()

            with torch.no_grad():
                t_logits = teacher(x)
            s_logits = student(x)

            loss = kd_loss(s_logits, t_logits, y, TEMPERATURE, ALPHA)

            if MODE == "feat":
                t_f = F.adaptive_avg_pool2d(t_grab.out, 1).flatten(1)   # (B,2048)
                s_f = F.adaptive_avg_pool2d(s_grab.out, 1).flatten(1)   # (B,1280)
                loss = loss + BETA * F.mse_loss(proj(s_f), t_f.detach())
            else:  # at
                loss = loss + BETA * F.mse_loss(att_map(s_grab.out),
                                                att_map(t_grab.out.detach()))

            loss.backward()
            optimizer.step()
            rl += loss.item() * x.size(0)
            cor += (s_logits.argmax(1) == y).sum().item()
            tot += y.size(0)
        scheduler.step()

        _, va = evaluate(student, val_loader, criterion, device)
        hist.append({"epoch": epoch, "train_loss": round(rl / tot, 6),
                     "val_acc": round(va, 6), "seconds": round(time.time() - t0, 2)})
        print(f"[{MODE}] ep {epoch:2d}/{EPOCHS} | val_acc {va:.4f} | {time.time() - t0:.0f}s", flush=True)
        if va > best:
            best = va
            torch.save(student.state_dict(), os.path.join(OUT_DIR, "best.pth"))

    with open(os.path.join(OUT_DIR, "history.json"), "w", encoding="utf-8") as f:
        json.dump(hist, f, indent=2)
    print(f"Done. best val_acc = {best:.4f} | {OUT_DIR}")


if __name__ == "__main__":
    main()
