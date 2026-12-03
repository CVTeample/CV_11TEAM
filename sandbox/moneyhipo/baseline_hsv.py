"""실험 A 기준선: 딥러닝 없이 HSV 초록 픽셀 비율로 모델 1(초록잎 vs 초록 아님)을 판정한다.

방법
1. 평가 때와 같게 사진 가운데를 자른다(잎을 중앙에 크게 찍는 규칙).
2. 잎 영역 대신 '색이 있는 픽셀'(채도·밝기가 일정 이상)을 잎으로 본다. 회색 바닥·그림자 등을 빼기 위함
3. 그중 색조가 초록 범위인 픽셀의 비율을 구한다.
4. 비율 ≥ 기준이면 초록잎(0), 아니면 초록 아님(1).
   - 라벨 정의대로 기준 0.80으로 한 번,
   - 학습+검증 데이터로 가장 잘 맞는 기준을 골라 한 번 더 평가한다.

실행: python baseline_hsv.py
"""

import time

import numpy as np
from torchvision import transforms

from common import DATA, RUNS, load_image
from dataset import read_split, select
from metrics import append_log, cm_text, macro_f1, report

# [시작값] 색이 있는 픽셀(잎 후보): 채도 ≥ 0.25, 밝기 ≥ 0.20 (0~1 기준)
S_MIN, V_MIN = 0.25, 0.20
# [시작값] 초록 색조 범위 (도, 0~360). 노랑은 약 60도라 65도부터 초록으로 본다
HUE_LO, HUE_HI = 65, 170
# 라벨 정의의 기준: 초록 80% 이상이면 초록잎
RULE_THRESHOLD = 0.80

crop = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])


def green_ratio(img) -> float:
    """색이 있는 픽셀 중 초록 픽셀의 비율 (색 있는 픽셀이 없으면 0)."""
    hsv = np.asarray(crop(img).convert("HSV"), dtype=np.float32) / 255.0
    h, s, v = hsv[..., 0] * 360, hsv[..., 1], hsv[..., 2]
    leaf = (s >= S_MIN) & (v >= V_MIN)
    if leaf.sum() == 0:
        return 0.0
    green = leaf & (h >= HUE_LO) & (h <= HUE_HI)
    return float(green.sum() / leaf.sum())


def predict(ratios, threshold):
    return [0 if r >= threshold else 1 for r in ratios]


def best_threshold(ratios, labels):
    """후보 기준(0.05~0.95) 중 정확도가 가장 높은 것. 같으면 0.80에 가까운 것."""
    cands = np.round(np.arange(0.05, 0.96, 0.01), 2)
    scored = [(np.mean(np.array(predict(ratios, t)) == np.array(labels)), -abs(t - RULE_THRESHOLD), t) for t in cands]
    return max(scored)[2]


def main() -> None:
    t0 = time.time()
    rows = read_split("model1")
    # 기준 고르기는 직접 촬영 학습+검증으로 (웹 사진은 촬영 조건이 달라 뺌), 평가는 직접 촬영 평가 데이터
    fit = select(rows, "train", "direct") + select(rows, "val", "direct")
    test = select(rows, "test", "direct")

    fit_r = [green_ratio(load_image(DATA / r["path"])) for r in fit]
    fit_y = [int(r["label"]) for r in fit]
    test_r = [green_ratio(load_image(DATA / r["path"])) for r in test]
    test_y = [int(r["label"]) for r in test]

    tuned = best_threshold(fit_r, fit_y)
    out_dir = RUNS / "A_hsv"
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for name, th in [("규칙 0.80", RULE_THRESHOLD), (f"학습+검증으로 고른 {tuned:.2f}", tuned)]:
        fit_rep = report(fit_y, predict(fit_r, th))
        rep = report(test_y, predict(test_r, th))
        lines.append(
            f"[{name}] 학습+검증 정확도 {fit_rep['acc']:.3f} / 평가 정확도 {rep['acc']:.3f}, "
            f"F1(초록 아님) {rep[1]['f1']:.3f}, 혼동행렬 {cm_text(rep['cm'])}"
        )
        append_log({
            "실행 이름": f"A_hsv_th{th:.2f}", "실험": "A", "대상 모델": 1, "모델": "HSV 초록 비율 규칙",
            "사전학습": "-", "고정 범위": "-", "데이터": "직접촬영", "증강": "-", "옵티마이저": "-",
            "학습률": "-", "epoch": "-", "배치": "-", "입력 크기": 224, "시드": "-",
            "최고 검증 macro F1": f"{macro_f1(fit_rep):.3f}", "최고 검증 정확도": f"{fit_rep['acc']:.3f}", "그 epoch": "-",
            "평가 정확도": f"{rep['acc']:.3f}", "평가 macro F1": f"{macro_f1(rep):.3f}",
            "평가 F1(초록 아님)": f"{rep[1]['f1']:.3f}",
            "평가 혼동행렬": cm_text(rep["cm"]), "학습 시간(초)": f"{time.time() - t0:.1f}",
            "메모": f"기준 {th:.2f}; '최고 검증 정확도' 칸은 학습+검증 전체 정확도",
        })

    # 사진별 비율도 남긴다 (경계 사례 확인용)
    with open(out_dir / "ratios.csv", "w", encoding="utf-8-sig") as fp:
        fp.write("path,label,split,green_ratio\n")
        for r, g in zip(fit + test, fit_r + test_r):
            fp.write(f"{r['path']},{r['label']},{r['split']},{g:.3f}\n")
    (out_dir / "result.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
