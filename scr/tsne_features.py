"""t-SNE 特征可视化：教师 / 学生基线 / 蒸馏学生 的特征分布对比。

不用训练，直接读已训练好的权重：抽 2000 张测试图 → 提取池化特征 → t-SNE 降维 → 画图。
输出到 runs/eval/tsne_features.png。
"""
import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colormaps
from sklearn.manifold import TSNE

from torchvision import datasets, transforms
from models import build_teacher, build_student

# ==================== 参数区 ====================
DATA_ROOT = r"C:\Users\王康杰\Desktop\-\data"
SCR = r"C:\Users\王康杰\Desktop\-\scr"
OUT_DIR = os.path.join(SCR, "runs", "eval")
NUM_SAMPLES = 2000
SEED = 0

MODELS = [
    ("teacher (ResNet-50)", "teacher", os.path.join(SCR, "runs", "teacher", "teacher_best.pth")),
    ("student baseline", "student", os.path.join(SCR, "runs", "student_scratch", "student_scratch_best.pth")),
    ("student distilled", "student", os.path.join(SCR, "runs", "student_distill", "student_distill_best.pth")),
]
# ================================================

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def feature_extractor(model):
    """去掉分类头，保留到全局池化后的特征（ResNet: 2048 维；MobileNetV2: 1280 维）。"""
    return nn.Sequential(*list(model.children())[:-1]).eval()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)
    print(f"[tsne] device={device} | samples={NUM_SAMPLES}")

    tf = transforms.Compose([transforms.Resize(224), transforms.ToTensor(),
                             transforms.Normalize(MEAN, STD)])
    test = datasets.CIFAR10(root=DATA_ROOT, train=False, download=False, transform=tf)

    g = torch.Generator().manual_seed(SEED)
    idx = torch.randperm(len(test), generator=g)[:NUM_SAMPLES].tolist()
    imgs = torch.stack([test[i][0] for i in idx])
    labels = np.array([test[i][1] for i in idx])
    print(f"[tsne] 取到 {len(imgs)} 张测试图")

    feats = {}
    for name, kind, path in MODELS:
        if not os.path.exists(path):
            print(f"[skip] {name}: 找不到 {path}")
            continue
        model = build_teacher() if kind == "teacher" else build_student(pretrained=False)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        ext = feature_extractor(model).to(device)

        out = []
        with torch.no_grad():
            for s in range(0, len(imgs), 128):
                f = ext(imgs[s:s + 128].to(device)).flatten(1).cpu().numpy()
                out.append(f)
        feats[name] = np.concatenate(out, axis=0)
        print(f"[feat] {name}: {feats[name].shape}")

    cmap = colormaps["tab10"]
    fig, axes = plt.subplots(1, len(feats), figsize=(6.2 * len(feats), 5.5), squeeze=False)
    for ax, (name, F) in zip(axes[0], feats.items()):
        print(f"[tsne] 计算 {name} ...")
        Y = TSNE(n_components=2, perplexity=30, init="pca", random_state=SEED).fit_transform(F)
        for c in range(10):
            m = labels == c
            ax.scatter(Y[m, 0], Y[m, 1], s=7, color=cmap(c), label=str(c))
        ax.set_title(name)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "tsne_features.png")
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"\n已保存：{out_path}")


if __name__ == "__main__":
    main()
