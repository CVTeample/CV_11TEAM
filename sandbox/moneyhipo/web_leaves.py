"""위키미디어 커먼즈 '흰 바탕 위 잎' 사진을 받아 잎 한 장씩 잘라 낸다 (웹 사진 보충, 학습 전용).

왜: 겨울이라 초록잎을 더 찍기 어렵다. 흰 바탕에 잎을 늘어놓고 스캔한 사진은 잎을 자동으로 찾아 자르기 쉽다.
출처: Category:Leaves on white background (대부분 Dmitry Makeev의 표본 스캔, CC BY-SA 4.0).
라이선스: CC/퍼블릭 도메인만, 변경 금지(ND)는 뺀다. 출처는 결과 폴더의 출처.csv에 적는다.

단계 (각 단계는 앞 단계 결과를 이어서 쓴다. 이미 받은 파일은 다시 받지 않음)
  python web_leaves.py list      분류 안 사진 목록·라이선스 → 목록.json
  python web_leaves.py thumbs    작은 미리보기(가로 500) 받기. 오래 걸리면 중간에 꺼도 받은 만큼으로 다음 단계 진행 가능
  python web_leaves.py analyze   미리보기에서 잎을 찾아 잎마다 크기·초록 비율 계산 → 분석.csv
  python web_leaves.py crop      고른 사진만 크게(가로 1280) 받아 잎 단위로 자름 → 조각/<제안 라벨>/, 출처.csv
  python web_leaves.py review    web_leaves_review.csv(눈으로 본 검토 결과)대로 조각을 옮기고 출처.csv에 '검토 라벨' 기록
  python web_leaves.py sheet     자른 잎을 라벨별로 모아 보는 그림 → 확인용/

결과는 data/웹_조각후보/ (git에 안 올림). 라벨은 초록 비율로 정한 '제안'을 사람이 검토한 것이다.
팀 확인 뒤에 data/웹/으로 옮긴다.
"""

import csv
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from common import DATA

OUT = DATA / "웹_조각후보"
THUMBS = OUT / "_미리보기"
BIG = OUT / "_원본"
CROPS = OUT / "조각"
CATEGORY = "Category:Leaves on white background"
UA = {"User-Agent": "cv-course-leaf-dataset/0.1 (student project)"}

# [시작값] 잎 판정 제안 기준: 잎 면적 중 초록 비율. 라벨 정의(80%)에 여유를 둬 가운데는 '애매'로 뺀다
# [시작값] '초록 픽셀' 범위: 색조·채도는 실험 A와 같고, 밝기만 0.10까지 낮춤 (진한 초록잎이 빠지지 않게)
G_HUE_LO, G_HUE_HI, G_S_MIN, G_V_MIN = 65, 170, 0.25, 0.10
GREEN_MIN = 0.85
NOT_GREEN_MAX = 0.50
# [시작값] 1280 크기에서 잎 조각의 긴 변이 이 픽셀 이상일 때만 쓴다 (학습 입력 224)
MIN_SIDE_BIG = 256
# [시작값] 한 종(같은 식물)에서 가져올 사진 수 상한, 클래스별 목표 조각 수
PER_SPECIES = 4
TARGET_PER_CLASS = 150


def api(params: dict) -> dict:
    """커먼즈 API 호출. 요청이 많다고 거절(429)되면 기다렸다가 다시."""
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(
        {"action": "query", "format": "json", "maxlag": "5", **params})
    for k in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(10 * (k + 1))
    raise RuntimeError("429가 계속됨")


def fetch(url: str, path) -> bool:
    """파일 하나 받기. 이미 있으면 건너뜀."""
    if path.exists():
        return True
    for k in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                data = r.read()
            path.write_bytes(data)
            time.sleep(0.2)  # 서버 부담을 줄이려고 천천히
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            time.sleep(5 * (k + 1))
        except Exception:
            time.sleep(5 * (k + 1))
    return False


def license_ok(lic: str) -> bool:
    """CC·퍼블릭 도메인이면서 변경 금지(ND)가 아닌 것."""
    lo = lic.lower()
    if re.search(r"(^|[\s-])nd([\s-]|$)", lo):
        return False
    return lo.startswith("cc") or "public domain" in lo or lo.startswith("pd")


def species_of(title: str) -> str:
    """'File:2020 year. Herbarium. Acer platanoides. img-003.jpg' → 'Acer platanoides'. 형식이 다르면 제목 앞부분."""
    m = re.search(r"Herbarium\.\s*(.+?)\.\s*img", title)
    if m:
        return m.group(1).strip()
    return re.sub(r"^File:", "", title).split(".")[0][:40]


def cmd_list() -> None:
    items, cont = [], {}
    while True:
        d = api({"generator": "categorymembers", "gcmtitle": CATEGORY, "gcmtype": "file", "gcmlimit": "100",
                 "prop": "imageinfo", "iiprop": "url|size|extmetadata", "iiurlwidth": "400", **cont})
        for p in d.get("query", {}).get("pages", {}).values():
            if "imageinfo" not in p:
                continue
            ii = p["imageinfo"][0]
            md = ii.get("extmetadata", {})
            artist = re.sub("<[^>]+>", "", md.get("Artist", {}).get("value", "")).strip()
            items.append({"id": p["pageid"], "title": p["title"], "lic": md.get("LicenseShortName", {}).get("value", ""),
                          "w": ii["width"], "h": ii["height"], "thumb": ii.get("thumburl", ""), "url": ii["url"],
                          "page": ii["descriptionurl"], "artist": artist[:200]})
        time.sleep(1.5)
        if "continue" not in d:
            break
        cont = d["continue"]
    items = [it for it in items if license_ok(it["lic"]) and re.search(r"\.(jpe?g|png)$", it["title"], re.I)]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "목록.json").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"라이선스 통과 {len(items)}장 → {OUT / '목록.json'}")


def load_list() -> list:
    return json.loads((OUT / "목록.json").read_text(encoding="utf-8"))


def cmd_thumbs() -> None:
    THUMBS.mkdir(parents=True, exist_ok=True)
    items = load_list()
    fail = 0
    for it in tqdm(items, desc="미리보기 받기", unit="장"):
        if not fetch(it["thumb"], THUMBS / f"{it['id']}.jpg"):
            fail += 1
    print(f"끝. 실패 {fail}장")


def segment(rgb: np.ndarray) -> list:
    """흰 바탕에서 잎 덩어리를 찾는다. 돌려주는 값: [(x, y, w, h, 마스크(덩어리 크기), 초록 비율)]."""
    H, W = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    # 바탕색 = 가장자리 픽셀의 중앙값
    border = np.concatenate([lab[:3].reshape(-1, 3), lab[-3:].reshape(-1, 3), lab[:, :3].reshape(-1, 3), lab[:, -3:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    # [시작값] 바탕색과의 색 거리 18 이상이면 잎 후보
    fg = (np.linalg.norm(lab - bg, axis=2) > 18).astype(np.uint8)
    # 스캔 아래쪽 자(흑백 눈금) 지우기: 폭의 절반 넘게 차 있는데 색이 거의 없는 줄은 자로 본다
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1].astype(np.float32) / 255
    filled = fg.mean(axis=1)
    row_sat = (sat * fg).sum(axis=1) / np.maximum(fg.sum(axis=1), 1)
    fg[(filled > 0.5) & (row_sat < 0.15)] = 0
    k = max(3, (min(H, W) // 150) | 1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # 스캔 가장자리의 얇은 테두리·그림자는 바탕으로 (가장자리 1.5% 띠를 지움)
    m = max(2, int(0.015 * min(H, W)))
    fg[:m], fg[-m:], fg[:, :m], fg[:, -m:] = 0, 0, 0, 0
    # 잎 안쪽 구멍 메우기: 가장자리에서 닿지 않는 바탕은 잎으로
    flood = fg.copy()
    cv2.floodFill(flood, np.zeros((H + 2, W + 2), np.uint8), (0, 0), 2)
    fg = np.where(flood == 2, 0, 1).astype(np.uint8)

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    h, s, v = hsv[..., 0] * 2, hsv[..., 1] / 255, hsv[..., 2] / 255
    green = (h >= G_HUE_LO) & (h <= G_HUE_HI) & (s >= G_S_MIN) & (v >= G_V_MIN)

    n, lbl, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    out = []
    for i in range(1, n):
        x, y, w, hh, area = stats[i]
        if area < 0.004 * H * W:
            continue  # 작은 티끌·글자
        comp = lbl[y:y + hh, x:x + w] == i
        if hh < 0.08 * H and w > 0.25 * W:
            continue  # 아래쪽 자(눈금) 같은 가로 띠
        if s[y:y + hh, x:x + w][comp].mean() < 0.12:
            continue  # 색이 거의 없는 것(자, 종이 라벨)
        ratio = float(green[y:y + hh, x:x + w][comp].mean())
        out.append((int(x), int(y), int(w), int(hh), comp, ratio))
    return out


def suggest(ratio: float) -> str:
    if ratio >= GREEN_MIN:
        return "0_초록색잎"
    if ratio <= NOT_GREEN_MAX:
        return "1_초록색아닌잎"
    return "애매"


def cmd_analyze() -> None:
    items = load_list()
    rows = []
    for it in tqdm(items, desc="잎 찾기", unit="장"):
        p = THUMBS / f"{it['id']}.jpg"
        if not p.exists():
            continue
        try:
            rgb = np.asarray(Image.open(p).convert("RGB"))
        except Exception:
            continue
        comps = segment(rgb)
        scale = 1280 / rgb.shape[1]
        for k, (x, y, w, h, _, r) in enumerate(comps):
            rows.append({"id": it["id"], "k": k, "species": species_of(it["title"]), "n_leaves": len(comps),
                         "x": x, "y": y, "w": w, "h": h, "big_side": round(max(w, h) * min(scale, it["w"] / rgb.shape[1])),
                         "green": round(r, 3), "suggest": suggest(r)})
    with open(OUT / "분석.csv", "w", newline="", encoding="utf-8-sig") as fp:
        wr = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    cnt = defaultdict(int)
    for r in rows:
        cnt[r["suggest"]] += 1
    print(f"잎 {len(rows)}개 / 사진 {len({r['id'] for r in rows})}장. 제안 라벨: {dict(cnt)}")


def pick(rows: list) -> set:
    """잘라 쓸 사진 고르기: 잎이 충분히 크고, 종마다 PER_SPECIES장까지, 클래스별 TARGET_PER_CLASS조각 근처까지."""
    by_img = defaultdict(list)
    for r in rows:
        by_img[int(r["id"])].append(r)
    chosen, per_sp, got = set(), defaultdict(int), defaultdict(int)
    # 잎 수가 많은 사진(늘어놓고 찍은 사진) 먼저
    for iid, rs in sorted(by_img.items(), key=lambda kv: -len(kv[1])):
        usable = [r for r in rs if int(r["big_side"]) >= MIN_SIDE_BIG and r["suggest"] != "애매"]
        if not usable:
            continue
        sp = rs[0]["species"]
        need = [c for c in ("0_초록색잎", "1_초록색아닌잎") if got[c] < TARGET_PER_CLASS]
        if per_sp[sp] >= PER_SPECIES or not any(r["suggest"] in need for r in usable):
            continue
        chosen.add(iid)
        per_sp[sp] += 1
        for r in usable:
            got[r["suggest"]] += 1
    print(f"고른 사진 {len(chosen)}장, 예상 조각 {dict(got)}")
    return chosen


def square_crop(rgb: np.ndarray, x, y, w, h, margin=0.10) -> Image.Image:
    """잎 둘레에 여백을 두고 자른 뒤 흰색으로 정사각형을 채운다 (가운데 자르기에서 잎이 잘리지 않게)."""
    H, W = rgb.shape[:2]
    m = int(max(w, h) * margin)
    x0, y0, x1, y1 = max(0, x - m), max(0, y - m), min(W, x + w + m), min(H, y + h + m)
    piece = Image.fromarray(rgb[y0:y1, x0:x1])
    side = max(piece.size)
    bg = tuple(int(c) for c in np.median(np.concatenate([rgb[:3].reshape(-1, 3), rgb[-3:].reshape(-1, 3)]), axis=0))
    canvas = Image.new("RGB", (side, side), bg)
    canvas.paste(piece, ((side - piece.width) // 2, (side - piece.height) // 2))
    if side > 512:
        canvas = canvas.resize((512, 512), Image.BICUBIC)
    return canvas


def cmd_crop() -> None:
    items = {it["id"]: it for it in load_list()}
    rows = list(csv.DictReader(open(OUT / "분석.csv", encoding="utf-8-sig")))
    chosen = pick(rows)
    BIG.mkdir(parents=True, exist_ok=True)
    for c in ("0_초록색잎", "1_초록색아닌잎", "애매"):
        (CROPS / c).mkdir(parents=True, exist_ok=True)
    src_rows = []
    for iid in tqdm(sorted(chosen), desc="크게 받아 자르기", unit="장"):
        it = items[iid]
        # 미리보기 주소의 '/500px-'를 '/1280px-'로 바꾸면 큰 사진. 원본이 더 작으면 원본
        url = re.sub(r"/\d+px-", "/1280px-", it["thumb"].split("?")[0]) if it["w"] > 1280 else it["url"]
        p = BIG / f"{iid}.jpg"
        if not fetch(url, p):
            continue
        rgb = np.asarray(Image.open(p).convert("RGB"))
        # 큰 사진에서 다시 찾는다 (미리보기와 잎 번호가 다를 수 있음)
        for k, (x, y, w, h, _, r) in enumerate(segment(rgb)):
            if max(w, h) < MIN_SIDE_BIG:
                continue
            lab = suggest(r)
            name = f"wl_{iid}_{k}.jpg"
            square_crop(rgb, x, y, w, h).save(CROPS / lab / name, quality=92)
            src_rows.append([name, lab, round(r, 3), f"wl-{iid}", species_of(it["title"]), "Wikimedia Commons",
                             it["title"].removeprefix("File:"), it["page"], it["lic"], it["artist"]])
    with open(OUT / "출처.csv", "w", newline="", encoding="utf-8-sig") as fp:
        wr = csv.writer(fp)
        wr.writerow(["파일", "제안 라벨", "초록 비율", "묶음(원본 사진)", "종", "사이트", "원래 제목", "원본 페이지", "라이선스", "작성자"])
        wr.writerows(src_rows)
    cnt = defaultdict(int)
    for r in src_rows:
        cnt[r[1]] += 1
    print(f"조각 {len(src_rows)}개: {dict(cnt)} → {CROPS}")


def cmd_review() -> None:
    """검토 목록에 있는 조각은 검토 라벨 폴더로 옮기고, 없는 조각은 제안 라벨을 그대로 검토 라벨로 둔다."""
    review = {r["파일"]: r for r in csv.DictReader(open(Path(__file__).with_name("web_leaves_review.csv"), encoding="utf-8-sig"))}
    src = list(csv.DictReader(open(OUT / "출처.csv", encoding="utf-8-sig")))
    for r in src:
        key = r["파일"][3:-4]  # 'wl_105406523_0.jpg' → '105406523_0'
        new = review[key]["검토 라벨"] if key in review else r["제안 라벨"]
        old = r.get("검토 라벨") or r["제안 라벨"]
        if new != old:
            (CROPS / new).mkdir(parents=True, exist_ok=True)
            (CROPS / old / r["파일"]).replace(CROPS / new / r["파일"])
        r["검토 라벨"] = new
        r["검토 이유"] = review[key]["이유"] if key in review else ""
    with open(OUT / "출처.csv", "w", newline="", encoding="utf-8-sig") as fp:
        wr = csv.DictWriter(fp, fieldnames=list(src[0].keys()))
        wr.writeheader()
        wr.writerows(src)
    cnt = defaultdict(int)
    for r in src:
        cnt[r["검토 라벨"]] += 1
    print(f"검토 반영: {dict(cnt)}")


def cmd_sheet() -> None:
    """라벨(검토했으면 검토 라벨, 아니면 제안 라벨)별로 조각을 초록 비율 순서로 늘어놓은 확인용 그림."""
    src = list(csv.DictReader(open(OUT / "출처.csv", encoding="utf-8-sig")))
    for r in src:
        r["제안 라벨"] = r.get("검토 라벨") or r["제안 라벨"]  # 아래에서는 지금 폴더 기준으로 쓴다
    out = OUT / "확인용"
    for old in out.glob("*.jpg"):
        old.unlink()  # 예전 그림 지우고 다시 만든다
    out.mkdir(exist_ok=True)
    try:
        font = ImageFont.truetype("malgun.ttf", 12)
    except OSError:
        font = ImageFont.load_default()
    cell, cols, per = 150, 10, 60
    for lab in ("0_초록색잎", "1_초록색아닌잎", "애매", "제외"):
        rs = sorted([r for r in src if r["제안 라벨"] == lab], key=lambda r: float(r["초록 비율"]))
        for s in range(0, len(rs), per):
            chunk = rs[s:s + per]
            sheet = Image.new("RGB", (cols * cell, ((len(chunk) + cols - 1) // cols) * (cell + 16)), "white")
            d = ImageDraw.Draw(sheet)
            for i, r in enumerate(chunk):
                im = Image.open(CROPS / lab / r["파일"])
                im.thumbnail((cell - 4, cell - 4))
                x, y = (i % cols) * cell, (i // cols) * (cell + 16)
                sheet.paste(im, (x + 2, y + 16))
                d.text((x + 2, y + 1), f"{r['파일'][3:-4]} {float(r['초록 비율']):.2f}", fill="black", font=font)
            sheet.save(out / f"{lab}_{s // per + 1:02d}.jpg", quality=85)
    print(f"저장: {out}")


if __name__ == "__main__":
    {"list": cmd_list, "thumbs": cmd_thumbs, "analyze": cmd_analyze, "crop": cmd_crop, "review": cmd_review,
     "sheet": cmd_sheet}[sys.argv[1]]()
