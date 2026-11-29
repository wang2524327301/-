"""共享训练工具：随机种子、训练/验证循环、checkpoint 与日志保存。"""
import os
import json
import time
import random

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False   # 追求可复现；若想提速可改为 False
    torch.backends.cudnn.benchmark = True


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    run_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        run_loss += criterion(logits, y).item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return run_loss / total, correct / total


def train_model(model, train_loader, val_loader, args, tag):
    device = torch.device(args.device)
    model = model.to(device)

    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr,
                                momentum=0.9, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"{tag}_config.json"), "w") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False, default=str)

    best_acc, history = 0.0, []
    log_path = os.path.join(args.out_dir, f"{tag}_history.json")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        run_loss, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
        scheduler.step()

        train_loss = run_loss / total
        train_acc = correct / total
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
            "lr": scheduler.get_last_lr()[0],
            "seconds": round(time.time() - t0, 2),
        })
        print(f"[{tag}] epoch {epoch:3d}/{args.epochs} | "
              f"train_loss {train_loss:.4f} train_acc {train_acc:.4f} | "
              f"val_loss {val_loss:.4f} val_acc {val_acc:.4f} | "
              f"{(time.time() - t0):.1f}s", flush=True)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(args.out_dir, f"{tag}_best.pth"))
            print(f"    -> saved best (val_acc {best_acc:.4f})", flush=True)

    torch.save(model.state_dict(), os.path.join(args.out_dir, f"{tag}_last.pth"))
    with open(log_path, "w") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    print(f"Done. best val_acc = {best_acc:.4f} | 日志/权重在 {args.out_dir}", flush=True)
    return best_acc
