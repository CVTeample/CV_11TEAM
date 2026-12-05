"""잎 마스크(잎=1, 배경=0) 만들기·읽기. 실험 O(마스크 활용)에서 쓴다.

GrabCut: 사진 가장자리 띠를 '확실한 배경', 나머지를 '아마 잎'으로 두고 돌린 뒤 가장 큰 덩어리만 남긴다.
외부 모델 없이 OpenCV만 쓴다. 잎 한 장을 화면 가운데 크게 찍는 규칙을 전제로 한다.

마스크는 common.load_image()로 줄인 사진(짧은 변 320, EXIF 회전 반영)과 같은 크기로 만들어
data/마스크/<원래 경로>.png 에 저장한다(git에 안 올림).

사용: python -I sandbox/moneyhipo/leaf_mask.py   (분할 목록의 직접 촬영 사진 전체 마스크 + 미리보기)
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, RUNS, load_image  # noqa: E402

MASK_DIR = DATA / "마스크"
BORDER = 0.03        # [시작값] 가장자리 몇 %를 확실한 배경으로 둘지
ITERS = 5            # [시작값] GrabCut 반복 횟수
MIN_AREA, MAX_AREA = 0.05, 0.95  # 잎 면적이 이 범위를 벗어나면 실패로 본다


def _largest(fg: np.ndarray):
    """가장 큰 덩어리 하나만 남긴다. 덩어리가 없으면 None."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), 8)
    if n <= 1:
        return None
    return lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def _not_leaf(rgb: np.ndarray, fg: np.ndarray, b: int) -> np.ndarray:
    """잎으로 잡혔지만 잎이 아닌 곳: 흰 종이·휴지, 사진 가장자리에서 들어온 손.

    - 흰색: 채도 < 25, 밝기 > 200 [시작값] (희끄무레한 잎이 지워지지 않게 엄격히)
    - 손: 분홍빛 피부색(색상 0~12 또는 168~179, 채도 35~130, 밝기 100 이상) [시작값] 덩어리 중
      사진 가장자리에 닿고 사진의 2% 이상인 것만. 분홍 단풍잎은 채도가 더 높고 보통 가장자리에 안 닿는다
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h_, s_, v_ = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    white = (s_ < 25) & (v_ > 200)
    skin = ((h_ <= 12) | (h_ >= 168)) & (s_ >= 35) & (s_ <= 130) & (v_ >= 100) & fg
    skin = cv2.morphologyEx(skin.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(skin, 8)
    hand = np.zeros_like(fg)
    H, W = fg.shape
    edge = b + 3
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        touches = x <= edge or y <= edge or x + w >= W - edge or y + h >= H - edge
        if touches and area >= 0.02 * H * W:
            hand |= lab == i
    return (white | hand) & fg


def grabcut_mask(rgb: np.ndarray):
    """RGB 배열 → (잎 마스크 bool 배열, 성공 여부). 실패하면 전부 True(사진 전체)를 돌려준다.

    1차 GrabCut → 흰 종이·손을 '확실한 배경'으로 표시 → 2차 GrabCut → 가장 큰 덩어리 → 작은 구멍 메우기
    """
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    b = max(2, int(BORDER * min(h, w)))
    mask = np.full((h, w), cv2.GC_PR_FGD, np.uint8)
    mask[:b, :] = mask[-b:, :] = cv2.GC_BGD
    mask[:, :b] = mask[:, -b:] = cv2.GC_BGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.setRNGSeed(0)  # 같은 사진이면 같은 마스크가 나오게
    cv2.grabCut(bgr, mask, None, bgd, fgd, ITERS, cv2.GC_INIT_WITH_MASK)
    fg = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))
    bad = _not_leaf(rgb, fg, b)
    if bad.mean() > 0.005:
        # 잎이 아닌 곳을 배경으로 못 박고 한 번 더 돌린다
        mask[bad] = cv2.GC_BGD
        cv2.grabCut(bgr, mask, None, bgd, fgd, 3, cv2.GC_EVAL)
        fg2 = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)) & ~bad
        if fg2.mean() >= 0.015:  # 거의 다 지워지면 1차 결과를 쓴다 (손 위 작은 잎은 4% 정도)
            fg = fg2
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    fg = _largest(fg)
    if fg is None:
        return np.ones((h, w), bool), False
    # 잎 안의 작은 구멍(반점·빛 반사로 빠진 곳)은 채운다
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)).astype(bool)
    if not (MIN_AREA <= fg.mean() <= MAX_AREA):
        return np.ones((h, w), bool), False
    return fg, True


def mask_path(rel: str) -> Path:
    """사진의 data/ 기준 경로 → 마스크 파일 경로."""
    return MASK_DIR / Path(rel).with_suffix(".png")


def load_mask(rel: str, size) -> Image.Image:
    """저장된 마스크를 읽어 L 모드(0/255) PIL 사진으로. size=(w, h)가 다르면 맞춘다."""
    m = Image.open(mask_path(rel)).convert("L")
    return m if m.size == size else m.resize(size, Image.NEAREST)


def blackout(img: Image.Image, mask: Image.Image) -> Image.Image:
    """마스크 밖(배경)을 검게 칠한 사진."""
    return Image.composite(img, Image.new("RGB", img.size, (0, 0, 0)), mask)


def overlay(rgb: np.ndarray, m: np.ndarray, ok: bool) -> np.ndarray:
    """미리보기: 배경을 어둡게, 경계선을 노랗게."""
    out = rgb.copy()
    out[~m] = (out[~m] * 0.25).astype(np.uint8)
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (255, 255, 0), 2)
    if not ok:
        cv2.putText(out, "FAIL", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)
    return out


def sheet(tiles, cols=8, cell=170):
    """(제목, RGB 배열) 목록을 한 장으로 모은다."""
    rows = (len(tiles) + cols - 1) // cols
    canvas = np.full((rows * cell, cols * cell, 3), 255, np.uint8)
    for i, (title, im) in enumerate(tiles):
        s = (cell - 4) / max(im.shape[:2])
        im = cv2.resize(im, None, fx=s, fy=s)
        y, x = (i // cols) * cell + 2, (i % cols) * cell + 2
        canvas[y:y + im.shape[0], x:x + im.shape[1]] = im
        cv2.rectangle(canvas, (x, y), (x + 150, y + 16), (0, 0, 0), -1)
        cv2.putText(canvas, title, (x + 3, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
    return canvas


def main():
    import csv
    sys.stdout.reconfigure(encoding="utf-8")
    from tqdm import tqdm
    with open(Path(__file__).resolve().parent / "splits" / "model1.csv", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["source"] == "직접촬영"]
    preview = RUNS / "mask_model1"
    preview.mkdir(parents=True, exist_ok=True)
    tiles = {"0": [], "1": []}
    fails = []
    for r in tqdm(rows, desc="마스크", ncols=90):
        rgb = np.array(load_image(DATA / r["path"]))
        m, ok = grabcut_mask(rgb)
        dst = mask_path(r["path"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((m * 255).astype(np.uint8)).save(dst)
        if not ok:
            fails.append(r["path"])
        name = Path(r["path"]).stem
        tiles[r["label"]].append((f"{name[-6:]} {r['split'][:2]} {m.mean():.2f}", overlay(rgb, m, ok)))
    for lab, ts in tiles.items():
        for i in range(0, len(ts), 48):
            out = sheet(ts[i:i + 48])
            Image.fromarray(out).save(preview / f"라벨{lab}_{i // 48 + 1}.jpg", quality=85)
    print(f"마스크 {len(rows)}장, 실패 {len(fails)}장: {fails}")
    print(f"미리보기 → {preview}")


if __name__ == "__main__":
    main()
