"""데이터 로더와 전처리·증강 (구체화 문서 5절).

- 입력은 224×224, ImageNet 평균·표준편차로 정규화
- 기본 증강: 좌우·상하 뒤집기, 회전, 무작위 자르기, 밝기·대비 소폭
- 색조·채도 증강은 기본에서 뺀다(색이 곧 정답이라). 실험 F에서만 'color'로 켠다
"""

import csv

import torch
from torch.utils.data import Dataset
from torchvision import transforms

from common import DATA, MEAN, STD, SPLITS, load_image

IMG_SIZE = 224


def build_transform(train: bool, aug: str = "basic", view: str = "crop", gray: bool = False):
    """학습용(증강 포함) 또는 평가용 변환을 만든다.

    aug: none / basic / color
    view: crop = 짧은 변 256 → 가운데 224 자르기 (긴 쪽 가장자리가 잘림)
          full = 사진 전체를 정사각형으로 줄임 (비율은 찌그러지지만 가장자리가 안 잘림, 실험 J)
    gray: True면 흑백으로 바꿔 3채널로 넣는다 (색 정보를 빼도 되는지 보는 실험 I)
    """
    norm = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    pre = [transforms.Grayscale(num_output_channels=3)] if gray else []
    if not train or aug == "none":
        if view == "full":
            return transforms.Compose([*pre, transforms.Resize((IMG_SIZE, IMG_SIZE)), *norm])
        # 평가: 짧은 변을 256으로 맞춘 뒤 가운데 224를 자른다 (잎을 화면 중앙에 크게 찍는 규칙)
        return transforms.Compose([*pre, transforms.Resize(256), transforms.CenterCrop(IMG_SIZE), *norm])
    if view == "full":
        # 전체를 정사각형으로 줄인 뒤 자르기 증강 (평가 때와 같은 비율로 보게)
        pre = [*pre, transforms.Resize((256, 256))]
    t = [
        *pre,
        # [시작값] 무작위 자르기: 원래 넓이의 60~100%
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        # [시작값] 밝기·대비 ±10%
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
    ]
    if aug == "color":
        # 실험 F 전용: 채도·색조까지 흔든다 (라벨을 흐리는지 확인용)
        t.append(transforms.ColorJitter(saturation=0.3, hue=0.05))
    return transforms.Compose([*t, *norm])


def transform_for(cfg: dict, train: bool):
    """실행 설정(config.json)에 맞는 변환. 학습·평가·웹앱이 같은 전처리를 쓰게 한다."""
    return build_transform(train, cfg.get("aug", "basic"), cfg.get("view", "crop"), cfg.get("gray", False))


def read_split(name: str = "model1") -> list:
    """splits/<name>.csv를 읽어 행 목록(dict)으로 돌려준다."""
    with open(SPLITS / f"{name}.csv", encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def select(rows: list, split: str, data: str = "direct_web") -> list:
    """분할과 데이터 구성으로 고른다. data: direct(직접 촬영만) / direct_web(직접 + 웹)"""
    out = [r for r in rows if r["split"] == split]
    if data == "direct":
        out = [r for r in out if r["source"] == "직접촬영"]
    return out


class LeafDataset(Dataset):
    """잎 사진 데이터셋. 사진은 처음 한 번만 읽어 줄인 뒤 메모리에 둔다."""

    _cache: dict = {}  # 경로 → 줄인 PIL 사진 (여러 데이터셋이 같이 씀)

    def __init__(self, rows: list, transform):
        self.rows = rows
        self.transform = transform
        for r in rows:
            if r["path"] not in self._cache:
                self._cache[r["path"]] = load_image(DATA / r["path"])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        x = self.transform(self._cache[r["path"]])
        return x, torch.tensor(int(r["label"]))

    def labels(self) -> list:
        return [int(r["label"]) for r in self.rows]
