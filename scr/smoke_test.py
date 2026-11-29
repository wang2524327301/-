"""冒烟测试：验证离线环境下 数据 + 模型权重 都能正常加载。

用法：
    1. 把 root 改成你放 cifar-10-batches-py 的目录
    2. 运行：python smoke_test.py
自包含写法，兼容新旧 torchvision（不使用 *_Weights 枚举）。
"""
import torch
import torchvision
import torch.nn as nn
from torchvision import datasets, transforms, models

# ========== ① 数据离线加载 ==========
root = r"C:\Users\王康杰\Desktop\-\data"  # 里面要有 cifar-10-batches-py/
train = datasets.CIFAR10(root=root, train=True, download=False, transform=transforms.ToTensor())
test = datasets.CIFAR10(root=root, train=False, download=False, transform=transforms.ToTensor())

print("torch", torch.__version__, "| torchvision", torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CIFAR-10:", len(train), "train /", len(test), "test")


# ========== ② 模型离线加载（手动按 URL，兼容旧版） ==========
def _new(fn):
    try:
        return fn(weights=None)        # torchvision >= 0.13
    except TypeError:
        return fn(pretrained=False)    # torchvision < 0.13


def _load(model, url):
    state = torch.hub.load_state_dict_from_url(url, map_location="cpu")
    model.load_state_dict(state)


teacher = _new(models.resnet50)
_load(teacher, "https://download.pytorch.org/models/resnet50-11ad3fa6.pth")  # V2；若下的是 V1 改成 0676ba61
teacher.fc = nn.Linear(teacher.fc.in_features, 10)

student = _new(models.mobilenet_v2)   # 基线：不加载预训练
student.classifier[1] = nn.Linear(student.classifier[1].in_features, 10)

print("teacher params: %.2fM" % (sum(p.numel() for p in teacher.parameters()) / 1e6))
print("student params: %.2fM" % (sum(p.numel() for p in student.parameters()) / 1e6))


# ========== ③ 前向自检 ==========
x = torch.randn(2, 3, 32, 32)
with torch.no_grad():
    print("teacher logits:", teacher(x).shape)
    print("student logits:", student(x).shape)

print("OK: 数据与权重均离线加载成功")