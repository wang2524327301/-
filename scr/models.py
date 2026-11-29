"""教师/学生模型构建：加载预训练权重，并把分类头改成 CIFAR-10 的 10 类。

为什么不用 weights=...IMAGENET1K_... 枚举？
  不同 torchvision 版本的预训练权重 API 不一致：旧版本（< 0.13）没有
  *_Weights 枚举，会报 `AttributeError: module 'torchvision.models' has
  no attribute 'MobileNetV2_Weights'`。

本文件的兼容做法：
  1) 用各版本都支持的方式（weights=None / pretrained=False）建出网络骨架；
  2) 用 torch.hub.load_state_dict_from_url 按固定 URL 手动加载权重，
     该函数会优先命中本地缓存（~/.cache/torch/hub/checkpoints），离线可用。
"""
import torch
import torch.nn as nn
from torchvision import models

NUM_CLASSES = 10

# 与已下载的 .pth 文件一一对应（放在 ~/.cache/torch/hub/checkpoints/）
RESNET50_V2_URL = "https://download.pytorch.org/models/resnet50-11ad3fa6.pth"   # IMAGENET1K_V2
RESNET50_V1_URL = "https://download.pytorch.org/models/resnet50-0676ba61.pth"   # IMAGENET1K_V1
MOBILENET_V2_WEIGHTS_URL = "https://download.pytorch.org/models/mobilenet_v2-b0353104.pth"


def _new_resnet50():
    try:
        return models.resnet50(weights=None)       # torchvision >= 0.13
    except TypeError:
        return models.resnet50(pretrained=False)   # torchvision < 0.13


def _new_mobilenet_v2():
    try:
        return models.mobilenet_v2(weights=None)
    except TypeError:
        return models.mobilenet_v2(pretrained=False)


def _load_weights(model, url):
    try:
        state = torch.hub.load_state_dict_from_url(url, map_location="cpu")
        model.load_state_dict(state)
    except Exception as e:
        print(f"[warn] 预训练权重加载失败（{url}）：{e}；使用随机初始化")


def build_teacher(weights="v2"):
    """ResNet-50，ImageNet 预训练 + 10 类分类头。

    weights: "v2" 用 resnet50-11ad3fa6.pth；"v1" 用 resnet50-0676ba61.pth。
    """
    model = _new_resnet50()
    url = RESNET50_V1_URL if weights == "v1" else RESNET50_V2_URL
    _load_weights(model, url)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model


def build_student(pretrained=False):
    """MobileNetV2，默认从零初始化；pretrained=True 时加载 ImageNet 权重。"""
    model = _new_mobilenet_v2()
    if pretrained:
        _load_weights(model, MOBILENET_V2_WEIGHTS_URL)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
    return model
