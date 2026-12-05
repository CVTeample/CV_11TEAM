"""PlantDoc(CC BY 4.0) 병든 잎 사진 일부를 받아 잎 상자대로 잘라 둔다. 모델 2 '단풍 아님' 후보용.

PlantDoc 사진은 밭에서 잎 여러 장을 찍은 것이라, 우리 데이터(잎 한 장을 가운데 크게)와 맞추려고
라벨 CSV의 잎 상자(xmin~ymax)대로 잘라 쓴다. 처음에는 클래스마다 몇 장만 받는다(소량 먼저).

사용: python -I sandbox/moneyhipo/plantdoc_fetch.py --per-class 20
결과: data/웹_병든잎/조각/<종류>/, data/웹_병든잎/출처.csv, data/웹_병든잎/_미리보기/<종류>.jpg
"""
import argparse
import csv
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "웹_병든잎"
RAW = OUT / "_원본"
BASE_URL = "https://raw.githubusercontent.com/pratikkayal/PlantDoc-Object-Detection-Dataset/master/"

# 물들거나 누렇게·갈색으로 변하는 병 위주로 고른 클래스 (PlantDoc 이름 → 우리 폴더 이름)
CLASSES = {
    "Apple rust leaf": "사과_녹병",
    "Corn leaf blight": "옥수수_잎마름병",
    "grape leaf black rot": "포도_검은썩음병",
    "Tomato leaf yellow virus": "토마토_황화바이러스",
}

MIN_SIDE = 120      # 잘라낸 잎의 짧은 변이 이보다 작으면 버린다(너무 흐림)
MARGIN = 0.05       # 상자 둘레로 조금 더 잘라 잎 가장자리가 잘리지 않게 한다


def read_boxes():
    """train/test 라벨 CSV에서 고른 클래스의 상자만 읽는다."""
    rows = []
    for split, name in (("TRAIN", "train_labels.csv"), ("TEST", "test_labels.csv")):
        with open(RAW / name, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["class"] in CLASSES:
                    r["split"] = split
                    for k in ("width", "height", "xmin", "ymin", "xmax", "ymax"):
                        r[k] = int(float(r[k]))
                    rows.append(r)
    return rows


def pick(rows, per_class):
    """클래스마다 사진 한 장에서 가장 큰 상자 하나만, 큰 순서로 per_class장 고른다."""
    best = {}
    for r in rows:
        w, h = r["xmax"] - r["xmin"], r["ymax"] - r["ymin"]
        if min(w, h) < MIN_SIDE:
            continue
        r["area"] = w * h
        key = (r["class"], r["split"], r["filename"])
        if key not in best or r["area"] > best[key]["area"]:
            best[key] = r
    picked = {c: [] for c in CLASSES}
    for r in sorted(best.values(), key=lambda r: -r["area"]):
        if len(picked[r["class"]]) < per_class:
            picked[r["class"]].append(r)
    return picked


def download(r):
    """원본 사진을 받아 _원본/<분할>/에 둔다. 이미 있으면 다시 받지 않는다."""
    dst = RAW / r["split"] / r["filename"].replace("?", "_")  # 윈도우는 파일 이름에 ?를 못 쓴다
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = BASE_URL + r["split"] + "/" + urllib.parse.quote(r["filename"])
        urllib.request.urlretrieve(url, dst)
    return dst


def crop(src, r):
    """상자대로 자른다. CSV의 크기와 실제 사진 크기가 다르면 비율로 맞춘다."""
    img = Image.open(src).convert("RGB")
    sx, sy = img.width / r["width"], img.height / r["height"]
    w, h = r["xmax"] - r["xmin"], r["ymax"] - r["ymin"]
    x0 = max(0, (r["xmin"] - MARGIN * w) * sx)
    y0 = max(0, (r["ymin"] - MARGIN * h) * sy)
    x1 = min(img.width, (r["xmax"] + MARGIN * w) * sx)
    y1 = min(img.height, (r["ymax"] + MARGIN * h) * sy)
    return img.crop((int(x0), int(y0), int(x1), int(y1)))


def contact_sheet(paths, dst, cell=200, cols=5):
    """눈으로 확인하려고 잘라낸 사진을 한 장에 모은다(번호 표시)."""
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * cell), "white")
    draw = ImageDraw.Draw(sheet)
    for i, p in enumerate(paths):
        im = Image.open(p)
        im.thumbnail((cell - 4, cell - 4))
        x, y = (i % cols) * cell, (i // cols) * cell
        sheet.paste(im, (x + 2, y + 2))
        draw.rectangle((x + 2, y + 2, x + 34, y + 20), fill="black")
        draw.text((x + 5, y + 5), f"{i + 1:02d}", fill="white")
    dst.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dst, quality=90)


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # python -I는 PYTHONIOENCODING을 무시하므로 직접 맞춘다
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=20)
    args = ap.parse_args()

    picked = pick(read_boxes(), args.per_class)
    sources = []
    for cls, rows in picked.items():
        folder = CLASSES[cls]
        out_dir = OUT / "조각" / folder
        out_dir.mkdir(parents=True, exist_ok=True)
        saved = []
        for i, r in enumerate(rows, 1):
            try:
                src = download(r)
                leaf = crop(src, r)
            except Exception as e:  # 깨진 파일·없는 파일은 건너뛴다
                print(f"  건너뜀 {r['filename']}: {e}")
                continue
            name = f"pd_{folder}_{i:02d}.jpg"
            leaf.save(out_dir / name, quality=95)
            saved.append(out_dir / name)
            box = f"{r['xmin']},{r['ymin']},{r['xmax']},{r['ymax']}"
            sources.append([name, folder, "PlantDoc", r["class"], r["split"] + "/" + r["filename"], box,
                            "CC BY 4.0", "Singh et al., PlantDoc (2020)"])
        contact_sheet(saved, OUT / "_미리보기" / f"{folder}.jpg")
        print(f"{folder}: {len(saved)}장")

    with open(OUT / "출처.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["파일", "종류", "사이트", "원래 클래스", "원본 파일", "잎 상자", "라이선스", "작성자"])
        w.writerows(sources)
    print(f"총 {len(sources)}장 → {OUT}")


if __name__ == "__main__":
    main()
