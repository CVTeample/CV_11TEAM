"""합성 도전 사진 만들기 (실험 O 평가용, 진짜 도전 사진을 찍기 전 임시).

평가 분할(test) 잎을 마스크로 오려, 학습 분할(train) 사진의 배경에 붙인다.
- green: 초록 덤불·잔디 배경 → '초록 덤불 위 단풍'을 초록잎으로 보는지(배경에 속는지) 잰다
- brown: 갈색·주황 낙엽/바닥 배경 → '낙엽 위 초록잎'을 초록 아님으로 보는지 잰다
배경 판은 학습 사진에서 잎 부분을 지우고(inpaint) 만든다. 붙인 잎이 가운데를 덮으므로 지운 흔적은 대부분 가려진다.
평가 사진의 배경은 쓰지 않는다(평가 사진 정보가 학습 배경과 섞이지 않게).

결과: data/합성도전/{green,brown}/<원래이름>.jpg, sandbox/moneyhipo/splits/synth.csv (git에 올림, 사진은 안 올림)
사용: python -I sandbox/moneyhipo/build_synth.py
"""
import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, RUNS, load_image  # noqa: E402
from leaf_mask import grabcut_mask, load_mask, sheet  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = DATA / "합성도전"
GREEN_MIN = 0.45   # [시작값] 배경 중 초록 픽셀 비율이 이 이상이면 초록 배경
BROWN_MIN = 0.45   # [시작값] 배경 중 갈색·주황 픽셀 비율이 이 이상이면 갈색 배경
SIZES = {"": 0.65, "_small": 0.40}  # [시작값] 붙인 잎의 긴 변 = 배경 짧은 변의 65% / 40%
BAD_TEST_MASKS = {"20261123_134514", "20261123_134517", "20261123_134729"}


def skin_frac(rgb: np.ndarray, region: np.ndarray) -> float:
    """region 안에서 피부색(손) 픽셀 비율. leaf_mask._not_leaf와 같은 피부색 범위 [시작값]."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0][region], hsv[..., 1][region], hsv[..., 2][region]
    return float(np.mean(((h <= 12) | (h >= 168)) & (s >= 35) & (s <= 130) & (v >= 100)))


def bg_kind(rgb: np.ndarray, leaf: np.ndarray):
    """배경(잎 밖) 픽셀로 초록/갈색 배경인지 판단. 손이 보이는 배경은 쓰지 않는다(손 = 초록잎 단서가 될 수 있어서)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    bg = ~cv2.dilate(leaf.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    if skin_frac(rgb, bg) > 0.03:
        return None, 0.0
    h, s, v = hsv[..., 0][bg], hsv[..., 1][bg], hsv[..., 2][bg]
    green = np.mean((h >= 35) & (h <= 85) & (s >= 50) & (v >= 40))
    brown = np.mean((h >= 5) & (h <= 30) & (s >= 60) & (v >= 60))
    if green >= GREEN_MIN:
        return "green", green
    if brown >= BROWN_MIN:
        return "brown", brown
    return None, max(green, brown)


def plate(rgb: np.ndarray, leaf: np.ndarray) -> np.ndarray:
    """잎 부분을 지워 배경 판을 만든다."""
    # 번지게 칠하면(inpaint) 흐릿한 얼룩이 남아서, 잎 크기만큼 옮긴 배경을 복사해 채운다(덤불 결이 남음)
    hole = cv2.dilate(leaf.astype(np.uint8), np.ones((21, 21), np.uint8)).astype(bool)
    ys, xs = np.where(hole)
    bh, bw = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    out, filled = rgb.copy(), ~hole
    for dy, dx in [(0, bw), (0, -bw), (bh, 0), (-bh, 0), (bh, bw), (-bh, -bw), (bh, -bw), (-bh, bw),
                   (0, 2 * bw), (0, -2 * bw), (2 * bh, 0), (-2 * bh, 0)]:
        src = np.roll(out, (dy, dx), axis=(0, 1))
        ok = np.roll(filled, (dy, dx), axis=(0, 1))
        take = ~filled & ok
        out[take] = src[take]
        filled |= take
        if filled.all():
            break
    if not filled.all():  # 그래도 남은 곳만 번지게 칠한다
        out = cv2.inpaint(out, (~filled).astype(np.uint8) * 255, 9, cv2.INPAINT_TELEA)
    return out


def paste(bg: np.ndarray, rgb: np.ndarray, leaf: np.ndarray, size: float) -> np.ndarray:
    """잎만 오려 배경 가운데에 붙인다. 가장자리는 살짝 흐리게 섞는다."""
    ys, xs = np.where(leaf)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop, m = rgb[y0:y1, x0:x1], leaf[y0:y1, x0:x1].astype(np.float32)
    H, W = bg.shape[:2]
    s = size * min(H, W) / max(crop.shape[:2])
    crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    m = cv2.resize(m, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_LINEAR)
    m = cv2.GaussianBlur(m, (5, 5), 0)[..., None]
    h, w = crop.shape[:2]
    oy, ox = (H - h) // 2, (W - w) // 2
    out = bg.copy().astype(np.float32)
    region = out[oy:oy + h, ox:ox + w]
    out[oy:oy + h, ox:ox + w] = region * (1 - m) + crop.astype(np.float32) * m
    return out.astype(np.uint8)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    with open(HERE / "splits" / "model1.csv", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["source"] == "직접촬영"]

    # 1) 학습 분할 사진에서 배경 판 모으기
    plates = {"green": [], "brown": []}
    for r in rows:
        if r["split"] != "train":
            continue
        img = load_image(DATA / r["path"])
        rgb = np.array(img)
        leaf = np.array(load_mask(r["path"], img.size)) > 127
        if leaf.all():
            continue
        kind, _ = bg_kind(rgb, leaf)
        if kind:
            plates[kind].append((Path(r["path"]).stem, plate(rgb, leaf)))
    print({k: len(v) for k, v in plates.items()}, "장 배경 판")

    # 2) 평가 분할 잎을 붙인다 (마스크가 실패한 사진은 뺀다)
    rng = random.Random(42)
    out_rows, tiles = [], []
    for r in rows:
        if r["split"] != "test":
            continue
        img = load_image(DATA / r["path"])
        rgb = np.array(img)
        leaf = np.array(load_mask(r["path"], img.size)) > 127
        # 마스크 미리보기를 눈으로 보고 뺀 사진: 134514(실패, 사진 전체), 134517(작은 잎 대신 손을 잡음), 134729(손이 같이 잡힘)
        # 피부색 비율로 자동으로 거르면 분홍·황갈색 잎까지 빠져서 쓰지 않는다
        if leaf.all() or Path(r["path"]).stem in BAD_TEST_MASKS:
            print("  마스크가 잎을 못 잡아 뺌:", r["path"])
            continue
        for kind, ps in plates.items():
            if not ps:
                continue
            bg_name, bg = rng.choice(ps)
            # 잎 크기 두 가지: 크게(65%) / 작게(40%, 배경 비중이 커서 배경에 속기 쉬움). 같은 배경을 쓴다
            for sfx, size in SIZES.items():
                syn = paste(bg, rgb, leaf, size)
                rel = f"합성도전/{kind}{sfx}/{Path(r['path']).stem}.jpg"
                (DATA / rel).parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(syn).save(DATA / rel, quality=92)
                out_rows.append({"path": rel, "label": r["label"], "source": "합성", "group": r["group"],
                                 "split": f"synth_{kind}{sfx}", "orig": r["path"], "background": bg_name})
                tiles.append((f"{kind[:2]}{sfx[:2]} L{r['label']} {Path(r['path']).stem[-6:]}", syn))

    with open(HERE / "splits" / "synth.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    prev = RUNS / "synth_preview"
    prev.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(tiles), 48):
        Image.fromarray(sheet(tiles[i:i + 48])).save(prev / f"합성_{i // 48 + 1}.jpg", quality=85)

    # 3) 합성 사진의 마스크도 데모와 똑같이 GrabCut으로 만든다 (붙인 위치를 알려 주지 않음)
    from leaf_mask import mask_path
    for r in out_rows:
        m, _ = grabcut_mask(np.array(load_image(DATA / r["path"])))
        mask_path(r["path"]).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((m * 255).astype(np.uint8)).save(mask_path(r["path"]))
    print(f"합성 {len(out_rows)}장 → {OUT}, 목록 → splits/synth.csv, 미리보기 → {prev}")


if __name__ == "__main__":
    main()
