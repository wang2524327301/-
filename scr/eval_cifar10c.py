"""一键运行：CIFAR-10-C 鲁棒性评测。

在 15 种腐蚀 × 若干 severity 上评测 教师 / 学生基线 / KD / 融合，
输出每种腐蚀的 Top-1 与平均值。

前置：
1. 下载并解压 CIFAR-10-C 到 C10C_DIR（含 labels.npy + 15 个 .npy）
2. 预处理必须和训练一致：resize 224 + ImageNet 归一化
"""
import os
import json

import numpy as np
import torch
import torch.nn.functional as F

from models import build_teacher, build_student

# ==================== 参数区 ====================
C10C_DIR = r"C:\Users\王康杰\Desktop\-\data\CIFAR-10-C"
SCR = r"C:\Users\王康杰\Desktop\-\scr"
OUT_DIR = os.path.join(SCR, "runs", "eval")
OUT_JSON = os.path.join(OUT_DIR, "cifar10c_report.json")

SEVERITIES = [3, 5]          # 想跑全部 5 档改成 [1, 2, 3, 4, 5]
BATCH = 256

CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness", "contrast",
    "elastic_transform", "pixelate", "jpeg_compression",
]

MODELS = [
    ("teacher",         "teacher", os.path.join(SCR, "runs", "teacher", "teacher_best.pth")),
    ("student_scratch", "student", os.path.join(SCR, "runs", "student_scratch", "student_scratch_best.pth")),
    ("student_distill", "student", os.path.join(SCR, "runs", "student_distill", "student_distill_best.pth")),
    ("distill_fusion",  "student", os.path.join(SCR, "runs", "distill_fusion", "best.pth")),
]
# ================================================

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def preprocess(imgs_uint8):
    """uint8 (B,32,32,3) -> 归一化后的 (B,3,224,224)，与训练预处理一致。"""
    x = torch.from_numpy(np.ascontiguousarray(imgs_uint8)).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
    return (x - MEAN) / STD


@torch.no_grad()
def top1(model, data, labels, device):
    model.eval()
    correct = 0
    for i in range(0, len(data), BATCH):
        x = preprocess(data[i:i + BATCH]).to(device)
        y = torch.from_numpy(labels[i:i + BATCH]).long().to(device)
        pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
    return correct / len(data)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[cifar10c] device={device} | severities={SEVERITIES}")

    labels = np.load(os.path.join(C10C_DIR, "labels.npy"))
    report = {}

    for name, kind, path in MODELS:
        if not os.path.exists(path):
            print(f"[skip] {name}: 找不到 {path}")
            continue

        model = build_teacher(num_classes=10) if kind == "teacher" \
            else build_student(pretrained=False, num_classes=10)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.to(device).eval()

        res = {}
        vals = []
        for corr in CORRUPTIONS:
            f = os.path.join(C10C_DIR, f"{corr}.npy")
            if not os.path.exists(f):
                print(f"  [{name}] skip {corr}: 文件不存在")
                continue
            d = np.load(f)
            for sev in SEVERITIES:
                idx = slice((sev - 1) * 10000, sev * 10000)
                acc = top1(model, d[idx], labels[idx], device)
                res[f"{corr}_s{sev}"] = round(float(acc), 4)
                vals.append(acc)
            print(f"  [{name}] {corr}: " + "  ".join(
                f"s{s}={res[f'{corr}_s{s}']:.3f}" for s in SEVERITIES), flush=True)

        res["mean_top1"] = round(float(np.mean(vals)), 4)
        report[name] = res
        print(f"[{name}] mean Top-1 = {res['mean_top1']:.4f}\n", flush=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("===== 汇总（mean Top-1）=====")
    for name in report:
        print(f"{name:18s} {report[name]['mean_top1']:.4f}")
    print(f"\n结果已保存：{OUT_JSON}")


if __name__ == "__main__":
    main()
