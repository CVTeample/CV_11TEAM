"""라벨 목록(labels_model1.csv)대로 직접 촬영 사진을 data/ 폴더에 정리한다.

- 라벨 0 → data/직접촬영/0_초록색잎/, 1 → data/직접촬영/1_초록색아닌잎/, X(예외·애매함) → data/애매함/
- 라벨 기준은 docs/프로젝트_구체화.md 2절 (12-03 새 기준)
- 라벨을 고치려면 labels_model1.csv의 label 칸만 고치고 이 스크립트를 다시 돌린다 (파일이 맞는 폴더로 옮겨짐)
- 추가 촬영 원본이 남아 있으면(data/ 바로 아래, data/data2(추가촬영)/) 정리된 폴더에 같은 크기의 사본이 있을 때만 지운다

실행: python organize_data.py           (옮기기)
      python organize_data.py --check   (옮기지 않고 어긋난 것만 보여 줌)
"""

import argparse
import csv
import shutil

from common import DATA, HERE, MODEL1_DIRS

LABELS_CSV = HERE / "labels_model1.csv"
TARGET = {"0": DATA / "직접촬영" / MODEL1_DIRS[0], "1": DATA / "직접촬영" / MODEL1_DIRS[1], "X": DATA / "애매함"}
# 예전에 추가 촬영 원본이 있던 곳 (정리 후에는 없어야 함)
OLD_PLACES = [DATA, DATA / "data2(추가촬영)"]


def read_labels() -> list:
    """labels_model1.csv 행 목록."""
    with open(LABELS_CSV, encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true", help="옮기지 않고 확인만")
    a = p.parse_args()
    rows = read_labels()
    for d in TARGET.values():
        d.mkdir(parents=True, exist_ok=True)

    moved, missing = 0, []
    for r in rows:
        name, dst = r["filename"], TARGET[r["label"]] / r["filename"]
        if dst.exists():
            # 맞는 폴더에 있음. 다른 정리 폴더에 남은 사본은 지운다
            for d in TARGET.values():
                if d != dst.parent and (d / name).exists():
                    if a.check:
                        print(f"중복: {(d / name).relative_to(DATA)}")
                    else:
                        (d / name).unlink()
            continue
        # 다른 정리 폴더에 있으면 옮기고, 없으면 예전 원본에서 복사한다
        src = next((d / name for d in TARGET.values() if (d / name).exists()), None)
        src = src or next((d / name for d in OLD_PLACES if (d / name).exists()), None)
        if src is None:
            missing.append(name)
            continue
        if a.check:
            print(f"옮길 것: {src.relative_to(DATA)} → {dst.relative_to(DATA)}")
        elif src.parent in TARGET.values():
            shutil.move(src, dst)
        else:
            shutil.copy2(src, dst)
        moved += 1

    # 예전 원본 지우기: 정리된 폴더에 같은 크기의 사본이 있을 때만
    removed = 0
    names = {r["filename"]: r["label"] for r in rows}
    for d in OLD_PLACES:
        for f in sorted(d.glob("*.jpg")):
            if f.name not in names:
                continue
            copy = TARGET[names[f.name]] / f.name
            if copy.exists() and copy.stat().st_size == f.stat().st_size:
                if not a.check:
                    f.unlink()
                removed += 1
    extra = DATA / "data2(추가촬영)"
    if not a.check and extra.exists() and not any(extra.iterdir()):
        extra.rmdir()

    # 정리 폴더에 있는데 라벨 목록에 없는 사진: split.py는 폴더를 읽으므로 모르게 분할에 들어간다
    unknown = [f.relative_to(DATA) for d in TARGET.values() for f in sorted(d.glob("*.jpg")) if f.name not in names]
    for u in unknown:
        print(f"  라벨 목록에 없음(labels_model1.csv에 추가할 것): {u}")

    verb = "옮길/복사할" if a.check else "옮김/복사"
    print(f"{verb} {moved}장, 예전 원본 {'지울' if a.check else '지움'} {removed}장, 못 찾음 {len(missing)}장")
    for m in missing:
        print("  못 찾음:", m)
    for k, d in TARGET.items():
        print(f"  {k}: {d.relative_to(DATA)} {len(list(d.glob('*.jpg')))}장")


if __name__ == "__main__":
    main()
