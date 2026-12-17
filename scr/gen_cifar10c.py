"""从本地 CIFAR-10 生成 CIFAR-10-C 格式的 .npy（免下载 2.9GB）。

前置：pip install imagecorruptions -i https://pypi.tuna.tsinghua.edu.cn/simple

输出：<DATA_ROOT>/CIFAR-10-C/
    labels.npy          # (50000,) = 5 个 severity 各 10000 张
    <corruption>.npy    # (50000, 32, 32, 3) uint8，顺序为 sev1×10000, sev2×10000...

与官方 CIFAR-10-C 结构一致，eval_cifar10c.py 可直接读。
"""
import os
import numpy as np
from multiprocessing import Pool

# ==================== 参数区 ====================
DATA_ROOT = r"C:\Users\王康杰\Desktop\-\data"
OUT_DIR = os.path.join(DATA_ROOT, "CIFAR-10-C")

SEVERITIES = [1, 2, 3, 4, 5]     # 保持 1~5，格式才和官方一致
CORRUPTIONS = None               # None=全部 15 种；也可只生成子集，例如：
# CORRUPTIONS = ["gaussian_noise", "shot_noise", "defocus_blur", "fog", "pixelate"]
NUM_PROC = 8                     # 进程数，按 CPU 核数调整
# ================================================


def _load_test(data_root):
    from torchvision.datasets import CIFAR10
    ds = CIFAR10(root=data_root, train=False, download=False)
    imgs = np.stack([np.array(img) for img, _ in ds])   # (10000,32,32,3) uint8
    labels = np.array([y for _, y in ds])               # (10000,)
    return imgs, labels


_IMGS = None


def _init(data_root):
    global _IMGS
    _IMGS, _ = _load_test(data_root)


def _job(args):
    from imagecorruptions import corrupt
    i, corr, sev = args
    return corrupt(_IMGS[i], corruption_name=corr, severity=sev)


def main():
    from imagecorruptions import get_corruption_names

    imgs, labels = _load_test(DATA_ROOT)
    os.makedirs(OUT_DIR, exist_ok=True)

    # labels 按 severity 拼接：sev1 的 10000 张 + sev2 的 10000 张 ...
    np.save(os.path.join(OUT_DIR, "labels.npy"), np.tile(labels, len(SEVERITIES)))

    names = CORRUPTIONS or get_corruption_names()
    print(f"[gen] corruptions={len(names)} | severities={SEVERITIES} | procs={NUM_PROC}")

    for corr in names:
        jobs = [(i, corr, sev) for sev in SEVERITIES for i in range(len(imgs))]
        with Pool(NUM_PROC, initializer=_init, initargs=(DATA_ROOT,)) as pool:
            results = pool.map(_job, jobs, chunksize=128)
        out = np.stack(results).astype(np.uint8)
        np.save(os.path.join(OUT_DIR, f"{corr}.npy"), out)
        print(f"  {corr}: {out.shape} saved", flush=True)

    print(f"完成，输出目录：{OUT_DIR}")


if __name__ == "__main__":
    main()
