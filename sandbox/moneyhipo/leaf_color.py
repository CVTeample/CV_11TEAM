"""모델 2 경계를 숫자로 정해 보기: 잎만 남기는 마스크(GrabCut) + 단풍색 픽셀 비율.

1) 잎 마스크: 사진 가장자리 띠를 배경으로 두고 GrabCut으로 잎 영역만 남긴다(외부 모델 없음).
2) 색 비율: 잎 픽셀 중 '단풍색'(빨강·주황·노랑·보라, 채도·밝기가 충분) 비율을 잰다.
   채도가 낮거나 어두운 주황빛은 '갈색'으로 따로 센다.
3) 규칙 '단풍색 비율 >= T 이면 단풍'의 기준값(S_MIN, V_MIN, T)을 수연 분할의 학습+검증으로 고르고,
   평가 20장에서 수연 라벨과 비교한다. 마스크 있음/없음(사진 전체)을 둘 다 한다.

기준값은 모두 [시작값]이며 팀이 사진을 보고 정한다.
사용: python -I sandbox/moneyhipo/leaf_color.py
결과: sandbox/moneyhipo/results/model2_color/ (CSV·요약), runs/model2_color/ (마스크 미리보기, git 안 올림)
"""
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LABELS = ROOT / "sandbox" / "KimSuYeon125" / "KSY_모델2_라벨검토" / "재분류_복사본" / "labels.csv"
OUT = ROOT / "sandbox" / "moneyhipo" / "results" / "model2_color"
PREVIEW = ROOT / "runs" / "model2_color"
CLASSES = ("단풍", "단풍아님")

LONG_SIDE = 400        # 계산용으로 줄이는 크기
BORDER = 0.03          # 가장자리 몇 %를 확실한 배경으로 둘지
WARM_HUE_MAX = 34      # OpenCV 색상(0~179)에서 빨강~노랑 끝
PURPLE_HUE_MIN = 125   # 보라~빨강 시작
GREEN_HUE = (35, 85)

# 고를 후보 [시작값]
S_MINS = (60, 80, 100, 120, 140)
V_MINS = (60, 90, 120)
THRESHOLDS = [round(t, 2) for t in np.arange(0.02, 0.81, 0.02)]


def suyeon_split(rows):
    """수연 train_KSY_model2.py의 split_rows()와 같은 방식으로 분할을 다시 만든다(시드 42, 묶음 단위)."""
    grouped = defaultdict(list)
    for r in rows:
        if r["label"] == "예외(X)":
            continue
        grouped[r["group"]].append((r["filename"], CLASSES.index(r["label"])))
    groups = sorted(grouped)
    sizes = [tuple(sum(y == lab for _, y in grouped[g]) for lab in range(2)) for g in groups]
    totals = [sum(s[lab] for s in sizes) for lab in range(2)]
    rng = random.Random(42)
    best = None
    for _ in range(6000):
        assignment = rng.choices(range(3), weights=(6, 2, 2), k=len(groups))
        counts = [[0, 0] for _ in range(3)]
        for sp, size in zip(assignment, sizes):
            for lab in range(2):
                counts[sp][lab] += size[lab]
        if any(not c for row in counts for c in row):
            continue
        score = sum(((counts[sp][lab] - totals[lab] * ratio) / totals[lab]) ** 2
                    for sp, ratio in enumerate((0.6, 0.2, 0.2)) for lab in range(2))
        if best is None or score < best[0]:
            best = score, assignment, counts
    split_of = {}
    for g, sp in zip(groups, best[1]):
        for name, _ in grouped[g]:
            split_of[name] = ("train", "val", "test")[sp]
    return split_of, best[2]


def load(path):
    """한글 경로 때문에 np.fromfile + imdecode로 읽고, 긴 변을 LONG_SIDE로 줄인다."""
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    scale = LONG_SIDE / max(img.shape[:2])
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def leaf_mask(img):
    """가장자리 띠 = 확실한 배경, 나머지 = 아마 잎으로 두고 GrabCut을 돌린다. 실패하면 None."""
    h, w = img.shape[:2]
    b = max(2, int(BORDER * min(h, w)))
    mask = np.full((h, w), cv2.GC_PR_FGD, np.uint8)
    mask[:b, :] = mask[-b:, :] = cv2.GC_BGD
    mask[:, :b] = mask[:, -b:] = cv2.GC_BGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(img, mask, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
    fg = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    # 가장 큰 덩어리 하나만 남긴다(잎 한 장을 찍은 사진이라)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    if n <= 1:
        return None
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    fg = (lab == biggest).astype(np.uint8)
    ratio = fg.mean()
    if ratio < 0.05 or ratio > 0.95:  # 거의 없거나 거의 전부면 실패로 본다
        return None
    return fg.astype(bool)


def pixel_hsv(img, mask):
    """마스크 안 픽셀의 H, S, V 배열."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    px = hsv[mask] if mask is not None else hsv.reshape(-1, 3)
    return px[:, 0].astype(int), px[:, 1].astype(int), px[:, 2].astype(int)


VERSION = "v1"  # main()에서 v1/v2를 바꿔 가며 돌린다


def vivid_ratio(h, s, v, s_min, v_min):
    """단풍색 비율.
    v1: 빨강~노랑 또는 보라~빨강 색상이면서 채도·밝기가 기준 이상인 픽셀 비율.
    v2: v1에서 틀린 유형을 고친 것
        - 짙은 자주·빨강(H<=8 또는 >=125)은 어두워도(V>=40) 채도만 높으면 단풍색
        - 연노랑(H 18~34, 밝음, 채도 조금)은 단풍색(은행잎)
        - 흰색에 가까운 픽셀(채도<30, 밝음)은 잎이 아니라고 보고 분모에서 뺀다(흰 종이 등)
    """
    if VERSION == "v1":
        warm = (h <= WARM_HUE_MAX) | (h >= PURPLE_HUE_MIN)
        return float(np.mean(warm & (s >= s_min) & (v >= v_min)))
    white = (s < 30) & (v > 180)
    red = ((h <= 8) | (h >= PURPLE_HUE_MIN)) & (s >= s_min) & (v >= 40)
    orange_yellow = (h > 8) & (h <= WARM_HUE_MAX) & (s >= s_min) & (v >= v_min)
    pale_yellow = (h >= 18) & (h <= WARM_HUE_MAX) & (s >= 30) & (v >= 170)
    keep = ~white
    if keep.sum() == 0:
        return 0.0
    return float(np.mean((red | orange_yellow | pale_yellow)[keep]))


def other_ratios(h, s, v, s_min, v_min):
    """참고용: 초록, 갈색(따뜻한 색상인데 채도나 밝기가 모자람), 어두움 비율."""
    warm = (h <= WARM_HUE_MAX) | (h >= PURPLE_HUE_MIN)
    green = (h >= GREEN_HUE[0]) & (h <= GREEN_HUE[1]) & (s >= 60) & (v >= 50)
    dark = v < 50
    brown = warm & ~((s >= s_min) & (v >= v_min)) & ~dark
    return float(green.mean()), float(brown.mean()), float(dark.mean())


def balanced_acc(y, p):
    """두 클래스 정확도 평균(단풍이 많아 '전부 단풍'이 높게 나오는 것을 막는다)."""
    y, p = np.array(y), np.array(p)
    return float(np.mean([np.mean(p[y == c] == c) for c in (0, 1)]))


def fit_rule(items, key):
    """학습+검증에서 균형 정확도가 가장 높은 (S_MIN, V_MIN, T)를 고른다. 같으면 T가 중간에 가까운 쪽."""
    best = None
    for s_min in S_MINS:
        for v_min in V_MINS:
            ratios = [vivid_ratio(*it[key], s_min, v_min) for it in items]
            ys = [it["y"] for it in items]
            for t in THRESHOLDS:
                preds = [0 if r >= t else 1 for r in ratios]
                score = balanced_acc(ys, preds)
                if best is None or score > best[0] + 1e-9:
                    best = (score, s_min, v_min, t)
    return best


def overlay(img, mask):
    """마스크 밖을 어둡게 하고 경계선을 그린 미리보기."""
    out = img.copy()
    if mask is None:
        cv2.putText(out, "MASK FAIL", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        return out
    out[~mask] = (out[~mask] * 0.25).astype(np.uint8)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (0, 255, 255), 2)
    return out


def sheet(tiles, cols=8, cell=180):
    """미리보기 여러 장을 한 장으로 모은다."""
    rows = (len(tiles) + cols - 1) // cols
    canvas = np.full((rows * cell, cols * cell, 3), 255, np.uint8)
    for i, (title, im) in enumerate(tiles):
        s = (cell - 4) / max(im.shape[:2])
        im = cv2.resize(im, None, fx=s, fy=s)
        y, x = (i // cols) * cell + 2, (i % cols) * cell + 2
        canvas[y:y + im.shape[0], x:x + im.shape[1]] = im
        cv2.rectangle(canvas, (x, y), (x + 120, y + 18), (0, 0, 0), -1)
        cv2.putText(canvas, title, (x + 3, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return canvas


def save_jpg(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(path))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    with open(LABELS, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    split_of, counts = suyeon_split(rows)
    print("분할(단풍, 단풍아님) 학습/검증/평가:", counts)

    items, tiles = [], []
    for r in rows:
        img = load(ROOT / "data" / r["path"])
        mask = leaf_mask(img)
        it = dict(name=r["filename"], label=r["label"], split=split_of.get(r["filename"], "예외"),
                  y=CLASSES.index(r["label"]) if r["label"] in CLASSES else -1,
                  mask_ok=mask is not None, leaf_area=float(mask.mean()) if mask is not None else 1.0,
                  masked=pixel_hsv(img, mask), whole=pixel_hsv(img, None))
        items.append(it)
        short = r["label"].replace("단풍아님", "N").replace("단풍", "A").replace("예외(X)", "X")
        tiles.append((f"{r['filename'][-7:-4]} {short}", overlay(img, mask)))
    for i in range(0, len(tiles), 40):  # 40장씩 미리보기
        save_jpg(PREVIEW / f"마스크_{i // 40 + 1}.jpg", sheet(tiles[i:i + 40]))

    labeled = [it for it in items if it["y"] >= 0]
    fit_set = [it for it in labeled if it["split"] in ("train", "val")]
    test_set = [it for it in labeled if it["split"] == "test"]

    global VERSION
    OUT.mkdir(parents=True, exist_ok=True)
    lines, rules = [], {}
    for VERSION, key, title in (("v1", "whole", "v1 사진 전체"), ("v1", "masked", "v1 잎 마스크 안"),
                                ("v2", "whole", "v2 사진 전체"), ("v2", "masked", "v2 잎 마스크 안")):
        score, s_min, v_min, t = fit_rule(fit_set, key)
        rules[key] = (s_min, v_min, t)  # 마지막(v2) 기준값이 사진별 CSV에 쓰인다
        res = {}
        for nm, group in (("학습+검증", fit_set), ("평가", test_set), ("전체", labeled)):
            ys = [it["y"] for it in group]
            ps = [0 if vivid_ratio(*it[key], s_min, v_min) >= t else 1 for it in group]
            acc = float(np.mean(np.array(ys) == np.array(ps)))
            res[nm] = (acc, balanced_acc(ys, ps), sum(y == p for y, p in zip(ys, ps)), len(ys))
        lines.append(f"[{title}] 고른 기준: S>={s_min}, V>={v_min}, 단풍색 비율 >= {t:.2f}")
        for nm, (acc, bacc, ok, n) in res.items():
            lines.append(f"  {nm}: 정확도 {acc:.3f} ({ok}/{n}), 균형 정확도 {bacc:.3f}")

    n_fail = sum(not it["mask_ok"] for it in items)
    lines.append(f"마스크 실패(사진 전체로 대신 계산): {n_fail}/{len(items)}장")
    summary = "\n".join(lines)
    print(summary)
    (OUT / "요약.txt").write_text(summary + "\n", encoding="utf-8")

    # 사진별 수치와 판정 (마스크 기준값으로)
    s_min, v_min, t = rules["masked"]
    s2, v2, t2 = rules["whole"]
    with open(OUT / "사진별.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["파일", "수연 라벨", "분할", "마스크 성공", "잎 면적", "단풍색(마스크)", "초록", "갈색", "어두움",
                    "판정(마스크)", "단풍색(전체)", "판정(전체)", "수연과 다름(마스크)"])
        for it in items:
            vr = vivid_ratio(*it["masked"], s_min, v_min)
            g, b, d = other_ratios(*it["masked"], s_min, v_min)
            vw = vivid_ratio(*it["whole"], s2, v2)
            pm = "단풍" if vr >= t else "단풍아님"
            pw = "단풍" if vw >= t2 else "단풍아님"
            w.writerow([it["name"], it["label"], it["split"], it["mask_ok"], f"{it['leaf_area']:.2f}",
                        f"{vr:.3f}", f"{g:.3f}", f"{b:.3f}", f"{d:.3f}", pm, f"{vw:.3f}", pw,
                        "O" if it["y"] >= 0 and pm != it["label"] else ""])
    print(f"결과 → {OUT}, 미리보기 → {PREVIEW}")


if __name__ == "__main__":
    main()
