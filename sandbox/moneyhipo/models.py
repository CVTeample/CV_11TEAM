"""모델 만들기 (구체화 문서 6절).

- resnet18: ImageNet 사전학습, 마지막 층 fc(512→1000)를 512→2로 바꿈
- vgg19_bn: ImageNet 사전학습, 마지막 층(4096→1000)을 4096→2로 바꿈 (실험 D)
- smallcnn: 직접 설계한 작은 CNN, 처음부터 학습 (실험 B 하한선)
- mobilenet_v3_small, efficientnet_b0: ImageNet 사전학습 가벼운 모델 (실험 M, 데모 노트북 CPU 속도 비교)

학습 범위(stage)
- feature: 몸통 고정, 마지막 층만 학습 (1차 특징 추출)
- finetune: 마지막 블록(resnet layer4 / vgg 5번째 블록)과 마지막 층을 학습 (2차 미세조정)
- all: 전부 학습 (smallcnn)
"""

import torch.nn as nn
from torchvision import models


class SmallCNN(nn.Module):
    """작은 CNN: [합성곱-배치정규화-ReLU-최대풀링] 4번 → 전역 평균 풀링 → 드롭아웃 → 2클래스."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        layers, ch = [], 3
        for out in [32, 64, 128, 256]:
            layers += [nn.Conv2d(ch, out, 3, padding=1), nn.BatchNorm2d(out), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            ch = out
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        # [시작값] 드롭아웃 0.3
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(ch, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_model(name: str, pretrained: bool = True, head_dropout: float = 0.0) -> nn.Module:
    """이름으로 모델을 만들고 마지막 층을 2클래스로 바꾼다.

    head_dropout > 0이면 resnet18 마지막 층 앞에 드롭아웃을 넣는다 (실험 K, 과적합 억제)
    """
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        fc = nn.Linear(m.fc.in_features, 2)
        m.fc = nn.Sequential(nn.Dropout(head_dropout), fc) if head_dropout > 0 else fc
    elif name == "vgg19_bn":
        m = models.vgg19_bn(weights=models.VGG19_BN_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[6] = nn.Linear(m.classifier[6].in_features, 2)
    elif name == "mobilenet_v3_small":
        # 실험 M: 가벼운 모델 (파라미터 약 250만 개, ResNet18의 1/5)
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, 2)
    elif name == "efficientnet_b0":
        # 실험 M: 크기 대비 정확도가 좋은 모델 (파라미터 약 530만 개)
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
    elif name == "smallcnn":
        m = SmallCNN()
    else:
        raise ValueError(name)
    return m


def remap_head(state: dict, model: nn.Module) -> dict:
    """드롭아웃 없는 fc 가중치(fc.weight)를 드롭아웃이 붙은 fc(fc.1.weight)에 넣을 수 있게 이름을 바꾼다."""
    keys = set(model.state_dict())
    out = {}
    for k, v in state.items():
        if k not in keys and k.startswith("fc.") and "fc.1." + k[3:] in keys:
            k = "fc.1." + k[3:]
        out[k] = v
    return out


def head_and_block(model: nn.Module, name: str):
    """(마지막 층, 마지막 블록) 모듈을 돌려준다."""
    if name == "resnet18":
        return model.fc, model.layer4
    if name == "vgg19_bn":
        # vgg19_bn features[40:]가 5번째 합성곱 블록, classifier 전체를 마지막 층으로 본다
        return model.classifier, model.features[40:]
    if name == "mobilenet_v3_small":
        # 마지막 역잔차 블록 3개 + 마지막 1x1 합성곱
        return model.classifier, model.features[-4:]
    if name == "efficientnet_b0":
        # 마지막 MBConv 단계 + 마지막 1x1 합성곱
        return model.classifier, model.features[-2:]
    raise ValueError(name)


def set_stage(model: nn.Module, name: str, stage: str) -> list:
    """학습할 층만 requires_grad=True로 두고, 학습할 파라미터 목록을 돌려준다."""
    if stage == "all":
        for p in model.parameters():
            p.requires_grad = True
        return list(model.parameters())
    for p in model.parameters():
        p.requires_grad = False
    head, block = head_and_block(model, name)
    train_parts = [head] if stage == "feature" else [block, head]
    params = []
    for part in train_parts:
        for p in part.parameters():
            p.requires_grad = True
            params.append(p)
    return params


def cam_layer(model: nn.Module, name: str) -> nn.Module:
    """Grad-CAM을 걸 마지막 합성곱 층(블록)."""
    if name == "resnet18":
        return model.layer4
    if name == "vgg19_bn":
        return model.features[51]  # 마지막 합성곱 블록의 ReLU 출력
    if name == "smallcnn":
        return model.features[-2]  # 마지막 ReLU 출력 (풀링 직전)
    if name in ("mobilenet_v3_small", "efficientnet_b0"):
        return model.features[-1]  # 마지막 1x1 합성곱 블록 출력
    raise ValueError(name)
