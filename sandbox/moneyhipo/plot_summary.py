"""실험 요약 그림: 실험별 평가 정확도 (시드 3개 평균 ± 표준편차) → results/실험요약.png

runs/요약.csv(experiments.py가 만듦)와 docs/실험기록.csv의 실험 A(HSV 규칙) 줄을 읽는다.
점 = 평균, 가로선 = ±표준편차. 축이 0부터 시작하지 않으므로 막대 대신 점으로 그린다.

실행: python plot_summary.py
"""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import HERE, LOG_CSV, RUNS, SPLIT_TAG
from evaluate import plt as _plt  # noqa: F401  한글 글꼴 설정

# 그림에 넣을 실행과 이름 (위에서 아래 순서 = 발표 순서: 기준선 → 사전학습 → 설정 비교 → 후보)
ROWS = [
    ("A_hsv_th0.80", "A  HSV 색 비율 규칙 (기준 0.80)"),
    ("B_smallcnn", "B  작은 CNN, 처음부터"),
    ("C_resnet18_feature", "C  ResNet18 특징 추출"),
    ("C_resnet18_finetune", "C  ResNet18 미세조정"),
    ("D_vgg19bn_feature", "D  VGG19-BN 특징 추출"),
    ("D_vgg19bn_finetune", "D  VGG19-BN 미세조정"),
    ("E_resnet18_feature_direct", "E  ResNet18 특징 추출, 직접 촬영만"),
    ("E_resnet18_finetune_direct", "E  ResNet18 미세조정, 직접 촬영만"),
    ("F_resnet18_feature_aug-none", "F  증강 없음"),
    ("F_resnet18_feature_aug-color", "F  색 증강 추가"),
    ("H_resnet18_feature_sgd", "H  SGD lr 0.001 (수업 설정)"),
    ("H_resnet18_feature_sgd-lr0.01", "H  SGD lr 0.01"),
    ("I_resnet18_feature_gray", "I  흑백 입력"),
    ("J_resnet18_feature_full", "J  자르지 않고 전체 축소"),
    ("K_resnet18_finetune_reg", "K  미세조정 + 드롭아웃·가중치 감쇠"),
    ("L_resnet18_feature_ep60", "L  특징 추출, 60 epoch"),
    ("M_mobilenetv3s_feature", "M  MobileNetV3-Small 특징 추출"),
    ("M_effb0_finetune", "M  EfficientNet-B0 미세조정"),
    ("N_resnet18_finetune_direct_ep60", "N  ResNet18 미세조정, 직접만·60 epoch"),
    ("N_mobilenetv3s_feature_direct_ep60", "N  MobileNetV3-Small, 직접만·60 epoch"),
    ("N_effb0_finetune_direct_ep60", "N  EfficientNet-B0 미세조정, 직접만·60 epoch"),
]

BLUE = "#257de0"  # 계열 색 (dataviz 기본 팔레트 1번)
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"  # 글자·보조 글자·격자


def load() -> dict:
    """실행 이름 → (평균, 표준편차, 시드 수)."""
    out = {}
    with open(RUNS / "요약.csv", encoding="utf-8-sig") as fp:
        for r in csv.DictReader(fp):
            out[r["실행"]] = (float(r["평가 정확도 평균"]), float(r["표준편차"]), int(r["시드 수"]))
    # 실험 A는 시드가 없는 규칙이라 기록표에서 지금 분할 줄을 읽는다
    with open(LOG_CSV, encoding="utf-8-sig") as fp:
        for r in csv.DictReader(fp):
            if r["실행 이름"].startswith("A_") and r["분할"] == SPLIT_TAG:
                out[r["실행 이름"]] = (float(r["평가 정확도"]), 0.0, 1)
    return out


def main() -> None:
    data = load()
    rows = [(name, label) for name, label in ROWS if name in data]
    fig, ax = plt.subplots(figsize=(8.2, 0.34 * len(rows) + 1.2))
    ys = list(range(len(rows)))[::-1]
    for y, (name, label) in zip(ys, rows):
        m, s, n = data[name]
        ax.errorbar(m, y, xerr=s, fmt="o", ms=7, color=BLUE, ecolor=BLUE, elinewidth=2, capsize=0)
        ax.text(1.02, y, f"{m:.3f}" + (f" ±{s:.3f}" if n > 1 else ""), va="center", ha="left", fontsize=8, color=MUTED,
                transform=ax.get_yaxis_transform())
    ax.set_yticks(ys)
    ax.set_yticklabels([label for _, label in rows], fontsize=9, color=INK)
    ax.set_xlim(0.55, 1.015)  # 1.000 점이 잘리지 않게 조금 넓힘
    ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("평가 정확도 (평가 55장, 시드 3개 평균 ± 표준편차)", fontsize=9, color=INK)
    ax.set_title("모델 1 (초록잎 / 초록 아님) 실험 요약", fontsize=11, color=INK, loc="left")
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", colors=MUTED, length=0)
    fig.tight_layout()
    out = HERE / "results" / "실험요약.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
