"""教师/学生模型构建：加载预训练权重，并把分类头改成指定类别数（默认 10 类）。

支持：
- ResNet-50 教师
- ViT-B/16 教师（H3 跨结构，较慢）
- ViT-B/32 教师（H3 跨结构，patch=32，快 3~4 倍，推荐）
- MobileNetV2 学生
"""
import torch
import torch.nn as nn
from torchvision import models

DEFAULT_NUM_CLASSES = 10

RESNET50_V2_URL = "https://download.pytorch.org/models/resnet50-11ad3fa6.pth"
RESNET50_V1_URL = "https://download.pytorch.org/models/resnet50-0676ba61.pth"
MOBILENET_V2_WEIGHTS_URL = "https://download.pytorch.org/models/mobilenet_v2-b0353104.pth"
VIT_B16_URL = "https://download.pytorch.org/models/vit_b_16-c867db91.pth"
VIT_B32_URL = "https://download.pytorch.org/models/vit_b_32-d86f8d99.pth"


def _new_resnet50():
    try:
        return models.resnet50(weights=None)
    except TypeError:
        return models.resnet50(pretrained=False)


def _new_mobilenet_v2():
    try:
        return models.mobilenet_v2(weights=None)
    except TypeError:
        return models.mobilenet_v2(pretrained=False)


def _new_vit_b16():
    try:
        return models.vit_b_16(weights=None)
    except TypeError:
        return models.vit_b_16(pretrained=False)


def _new_vit_b32():
    try:
        return models.vit_b_32(weights=None)
    except TypeError:
        return models.vit_b_32(pretrained=False)


def _load_weights(model, url):
    try:
        state = torch.hub.load_state_dict_from_url(url, map_location="cpu")
        model.load_state_dict(state)
    except Exception as e:
        print(f"[warn] 预训练权重加载失败（{url}）：{e}；使用随机初始化")


def build_teacher(weights="v2", num_classes=DEFAULT_NUM_CLASSES):
    """ResNet-50，ImageNet 预训练 + 指定类别数分类头。"""
    model = _new_resnet50()
    url = RESNET50_V1_URL if weights == "v1" else RESNET50_V2_URL
    _load_weights(model, url)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_vit_teacher(arch="vit_b_32", num_classes=DEFAULT_NUM_CLASSES):
    """ViT 教师（H3 跨结构蒸馏用）。arch: "vit_b_16" 或 "vit_b_32"。"""
    if arch == "vit_b_16":
        model = _new_vit_b16()
        _load_weights(model, VIT_B16_URL)
    else:
        model = _new_vit_b32()
        _load_weights(model, VIT_B32_URL)
    model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    return model


def build_student(pretrained=False, num_classes=DEFAULT_NUM_CLASSES):
    """MobileNetV2，默认从零初始化；pretrained=True 时加载 ImageNet 权重。"""
    model = _new_mobilenet_v2()
    if pretrained:
        _load_weights(model, MOBILENET_V2_WEIGHTS_URL)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model
