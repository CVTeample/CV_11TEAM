"""12-02·12-03 추가 촬영 사진(수연, 200장)을 new_photos.csv의 라벨대로 data/ 아래 폴더에 복사한다.

- 라벨 0/1 → data/직접촬영/{0_초록색잎,1_초록색아닌잎}/, '애매함' → data/애매함/
- 원본(data/ 바로 아래, data/data2(추가촬영)/)은 그대로 두고 복사만 한다
- 묶음(같은 잎을 여러 번 찍은 사진)은 split.py가 new_photos.csv의 group 칸을 읽어 쓴다
- 라벨을 고치면 new_photos.csv만 고치고 --clean으로 다시 돌린다

실행: python import_new_photos.py           (없는 것만 복사)
      python import_new_photos.py --clean   (이전에 복사한 새 사진을 지우고 다시 복사)
"""

import argparse
import csv
import shutil

from common import DATA, HERE, MODEL1_DIRS

NEW_CSV = HERE / "new_photos.csv"


def read_new() -> list:
    """new_photos.csv 행 목록."""
    with open(NEW_CSV, encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def target_dir(label: str):
    """라벨 → 복사할 폴더."""
    if label in ("0", "1"):
        return DATA / "직접촬영" / MODEL1_DIRS[int(label)]
    return DATA / "애매함"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--clean", action="store_true", help="이전에 복사한 새 사진을 먼저 지움")
    a = p.parse_args()
    rows = read_new()
    names = {r["filename"] for r in rows}
    if a.clean:
        # 라벨이 바뀐 사진이 옛 폴더에 남지 않도록, 이 목록에 있는 파일만 지운다
        for d in [*(DATA / "직접촬영" / x for x in MODEL1_DIRS), DATA / "애매함"]:
            for f in d.glob("*.jpg"):
                if f.name in names:
                    f.unlink()
    copied = 0
    for r in rows:
        src = DATA.parent / r["원본 폴더"] / r["filename"]
        dst_dir = target_dir(r["label"])
        dst_dir.mkdir(parents=True, exist_ok=True)
        if not (dst_dir / r["filename"]).exists():
            shutil.copy2(src, dst_dir / r["filename"])
            copied += 1
    print(f"복사 {copied}장 (목록 {len(rows)}장)")
    for d in [*(DATA / "직접촬영" / x for x in MODEL1_DIRS), DATA / "애매함"]:
        print(f"  {d.relative_to(DATA)}: {len(list(d.glob('*.jpg')))}장")


if __name__ == "__main__":
    main()
