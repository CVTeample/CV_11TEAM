"""여러 스크립트가 함께 쓰는 경로·상수·사진 읽기 함수."""

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

# 저장소 맨 위 폴더 (이 파일은 src/ 안에 있음)
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RUNS = ROOT / "runs"  # 학습 결과 (git에 안 올림)
HERE = Path(__file__).resolve().parent
SPLITS = HERE / "splits"  # 분할 목록 (git에 올림, 한 번 정하면 안 바꿈)
LOG_CSV = ROOT / "docs" / "실험기록.csv"
# 지금 쓰는 분할 이름 (실험기록.csv '분할' 칸). 분할을 다시 만들면 바꾼다
# v2: 12-02·12-03 수연 추가 촬영 200장을 넣고, 12-03 새 라벨 기준으로 전부 다시 라벨링해 나눔
# v2-f1: 같은 분할 v2, 최고 시점 저장·조기 종료 기준을 검증 정확도 → 검증 macro F1로 바꾼 뒤 (12-03)
SPLIT_TAG = "v2-f1(12-03, 분할 v2, 선택 기준 macro F1)"

# 모델 1 클래스: 폴더 이름 앞 숫자가 라벨
MODEL1_CLASSES = ["초록잎", "초록 아님"]
MODEL1_DIRS = ["0_초록색잎", "1_초록색아닌잎"]

# ImageNet 평균·표준편차 (사전학습 모델 입력 정규화)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# 사진을 미리 줄여 둘 크기(짧은 변). 원본은 4032×3024라 매번 읽으면 느리다
CACHE_SHORT_SIDE = 320


def set_seed(seed: int) -> None:
    """난수 시드를 고정해 같은 설정이면 같은 결과가 나오게 한다."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # GPU 연산도 같은 결과가 나오게 (조금 느려질 수 있음)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_image(path: Path, short_side: int | None = CACHE_SHORT_SIDE) -> Image.Image:
    """사진을 RGB로 읽는다. 폰 사진의 회전 정보(EXIF)를 반영하고 짧은 변을 줄인다."""
    # 한글 경로도 문제없도록 PIL로 직접 연다
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return shrink(im.convert("RGB"), short_side)


def shrink(im: Image.Image, short_side: int | None = CACHE_SHORT_SIDE) -> Image.Image:
    """짧은 변을 short_side로 줄인다(더 작으면 그대로). 사진·영상 프레임 모두 학습 때와 같은 크기로 맞춘다."""
    if short_side is not None:
        w, h = im.size
        scale = short_side / min(w, h)
        if scale < 1:
            im = im.resize((round(w * scale), round(h * scale)), Image.BICUBIC)
    return im.copy()


def device() -> torch.device:
    """GPU가 있으면 GPU, 없으면 CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
