"""一键运行：多指标评测（Top-1/Top-5、参数量、FLOPs、推理延迟）。

改 DATASET 后点 ▶，会自动评测对应 runs 目录下已有的模型，缺失的自动跳过。
结果保存到 <RUNS_ROOT>/eval/eval_report.json。
"""
import os
import json
import time

import torch

from models import build_teacher, build_student
from datasets import get_dataloaders

# ==================== 参数区 ====================
DATA_ROOT = r"C:\Users\王康杰\Desktop\-\data"
SCR = r"C:\Users\王康杰\Desktop\-\scr"

DATASET = "cifar10"          # "cifar10" 或 "cifar100"
NUM_CLASSES = 10 if DATASET == "cifar10" else 100
RUNS_ROOT = os.path.join(SCR, "runs") if DATASET == "cifar10" else os.path.join(SCR, f"runs_{DATASET}")
OUT_DIR = os.path.join(RUNS_ROOT, "eval")

BATCH_SIZE = 128
LATENCY_BATCH = 1
LATENCY_WARMUP = 10
LATENCY_REPEAT = 50

def _pick(subdir, *names):
    """在子目录里按顺序找第一个存在的权重文件（兼容新旧命名）。"""
    d = os.path.join(RUNS_ROOT, subdir)
    for n in names:
        p = os.path.join(d, n)
        if os.path.exists(p):
            return p
    return os.path.join(d, names[0])


MODELS = [
    ("teacher",         "teacher", _pick("teacher", "teacher_best.pth", "best.pth")),
    ("student_scratch", "student", _pick("student_scratch", "student_scratch_best.pth", "best.pth")),
    ("student_distill", "student", _pick("student_distill", "best.pth", "student_distill_best.pth")),
]
if DATASET == "cifar10":
    MODELS += [
        ("student_feat", "student", _pick("distill_feat", "best.pth")),
        ("student_at", "student", _pick("distill_at", "best.pth")),
        ("student_fusion", "student", _pick("distill_fusion", "best.pth")),
        ("student_distill_vit", "student", _pick("student_distill_vit", "best.pth")),
    ]
# ================================================


@torch.no_grad()
def eval_topk(model, loader, device, k=5):
    model.eval()
    correct1 = correctk = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        _, pred = logits.topk(k, dim=1)
        correct1 += (pred[:, 0] == y).sum().item()
        correctk += (pred == y.unsqueeze(1)).any(dim=1).sum().item()
        total += y.size(0)
    return correct1 / total, correctk / total


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def measure_flops(model, device, input_shape=(1, 3, 224, 224)):
    try:
        from torch.utils.flop_counter import FlopCounterMode
        x = torch.randn(*input_shape, device=device)
        counter = FlopCounterMode(display=False)
        with counter:
            model(x)
        return counter.get_total_flops()
    except Exception as e:
        print(f"  [warn] FLOPs 统计失败：{e}")
        return None


def measure_latency(model, device, batch=LATENCY_BATCH,
                    warmup=LATENCY_WARMUP, repeat=LATENCY_REPEAT):
    x = torch.randn(batch, 3, 224, 224, device=device)
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(repeat):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
    ms_per_batch = (t1 - t0) / repeat * 1000
    return ms_per_batch, ms_per_batch / batch


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[eval] dataset={DATASET} | classes={NUM_CLASSES} | device={device}")

    _, _, test_loader = get_dataloaders(DATA_ROOT, BATCH_SIZE, num_workers=0,
                                        seed=0, dataset=DATASET)

    report = []
    for name, kind, path in MODELS:
        if not os.path.exists(path):
            print(f"[skip] {name}: 未找到 {path}")
            continue

        model = build_teacher(num_classes=NUM_CLASSES) if kind == "teacher" \
            else build_student(pretrained=False, num_classes=NUM_CLASSES)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.to(device).eval()

        top1, top5 = eval_topk(model, test_loader, device)
        params = count_params(model)
        flops = measure_flops(model, device)
        _, ms_img = measure_latency(model, device)

        rec = {
            "model": name,
            "top1": round(top1, 4),
            "top5": round(top5, 4),
            "params_m": round(params / 1e6, 3),
            "size_mb": round(params * 4 / 1024 / 1024, 2),
            "flops_g": round(flops / 1e9, 3) if flops else None,
            "latency_ms_per_image": round(ms_img, 3),
        }
        report.append(rec)

        flops_str = f"{rec['flops_g']}G" if rec["flops_g"] else "N/A"
        print(f"\n[{name}] Top-1 {top1:.4f} | Top-5 {top5:.4f} | "
              f"Params {rec['params_m']}M | FLOPs {flops_str} | "
              f"Latency {rec['latency_ms_per_image']} ms/img")

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "eval_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n===== 汇总 =====")
    print(f"{'model':<18}{'Top-1':>8}{'Top-5':>8}{'Params(M)':>11}{'FLOPs(G)':>10}{'ms/img':>9}")
    for r in report:
        fg = r["flops_g"] if r["flops_g"] is not None else 0.0
        print(f"{r['model']:<18}{r['top1']:>8.4f}{r['top5']:>8.4f}"
              f"{r['params_m']:>11.3f}{fg:>10.3f}{r['latency_ms_per_image']:>9.3f}")
    print(f"\n结果已保存：{os.path.join(OUT_DIR, 'eval_report.json')}")


if __name__ == "__main__":
    main()
