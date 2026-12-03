"""모델 1 분할 목록 만들기: 직접 촬영 사진을 '묶음' 단위로 학습/검증/평가로 나눈다.

- 같은 잎을 연달아 찍은 사진은 거의 같은 사진이라, 학습과 평가에 섞이면 정확도가 실제보다 높게 나온다.
  그래서 파일 이름의 촬영 시각(예: 20261123_134514)이 가까운 사진을 한 묶음으로 보고, 묶음째 나눈다.
- 웹 사진은 학습에만 쓴다(구체화 문서 4절).
- 결과는 splits/model1.csv에 저장하고 git에 올린다. 평가 데이터는 한 번 정하면 바꾸지 않는다.

실행: python split.py            (이미 파일이 있으면 덮어쓰지 않음)
      python split.py --force    (다시 만들기. 평가 데이터가 바뀌므로 팀과 상의 후에만)
"""

import argparse
import csv
import random
from datetime import datetime

from common import DATA, HERE, MODEL1_DIRS, SPLITS

# 직접 촬영 전체의 라벨·묶음 목록 (organize_data.py와 같은 파일). 추가 촬영 사진은 group 칸이 채워져 있다
NEW_CSV = HERE / "labels_model1.csv"

# [시작값] 촬영 간격이 이 초 이하이면 같은 묶음(같은 잎)으로 본다
# 사진을 직접 보니 같은 잎을 다시 찍은 건 3초 안쪽 연속 촬영이었다 (10초로 하면 다른 잎이 7장씩 묶임)
GAP_SECONDS = 3
# [시작값] 직접 촬영 사진의 학습/검증/평가 비율 (구체화 문서 13절: 비율은 아직 안 정함)
RATIOS = {"train": 0.6, "val": 0.2, "test": 0.2}
SEED = 42


def shot_time(name: str) -> datetime:
    """'20261123_134514.jpg' → 촬영 시각."""
    return datetime.strptime(name[:15], "%Y%m%d_%H%M%S")


def read_new_groups() -> dict:
    """추가 촬영 사진(labels_model1.csv에서 group 칸이 있는 것)의 파일 이름 → 묶음.

    추가 촬영은 같은 잎을 앞뒤로 5~20초 간격으로 찍어서 촬영 간격으로는 못 묶는다.
    그래서 사진을 직접 보고 같은 잎끼리 정한 묶음(group 칸)을 쓴다.
    """
    if not NEW_CSV.exists():
        return {}
    with open(NEW_CSV, encoding="utf-8-sig") as fp:
        return {r["filename"]: r["group"] for r in csv.DictReader(fp) if r["group"]}


def make_groups(files: list) -> list:
    """묶음 목록을 만든다.

    - 추가 촬영 사진: labels_model1.csv의 묶음(group 칸)
    - 처음 찍은 사진(파일 이름이 촬영 시각): 시각 순으로 정렬해 간격이 GAP_SECONDS 이하인 것끼리
    """
    new_groups = read_new_groups()
    by_csv: dict = {}
    for f in files:
        if f.name in new_groups:
            by_csv.setdefault(new_groups[f.name], []).append(f)
    rest = [f for f in files if f.name not in new_groups]
    # 파일 이름이 촬영 시각이 아닌데 묶음도 없으면 어느 잎인지 알 수 없다 (예외였던 사진을 0/1로 바꿀 때 생김)
    no_group = [f.name for f in rest if not f.name[:15].replace("_", "").isdigit()]
    if no_group:
        raise SystemExit(f"labels_model1.csv에서 group 칸을 채워야 함: {', '.join(no_group)}")
    files = sorted(rest, key=lambda p: shot_time(p.name))
    if not files:
        return list(by_csv.values())
    groups, cur = [], [files[0]]
    for prev, f in zip(files, files[1:]):
        if (shot_time(f.name) - shot_time(prev.name)).total_seconds() <= GAP_SECONDS:
            cur.append(f)
        else:
            groups.append(cur)
            cur = [f]
    groups.append(cur)
    return groups + list(by_csv.values())


def assign(groups: list, rng: random.Random) -> dict:
    """묶음을 섞은 뒤(큰 묶음 먼저) 목표 장수보다 가장 많이 모자란 분할에 하나씩 넣는다."""
    total = sum(len(g) for g in groups)
    order = groups[:]
    rng.shuffle(order)
    order.sort(key=len, reverse=True)  # 같은 크기끼리는 섞인 순서 유지
    result = {}
    filled = {k: 0 for k in RATIOS}
    for g in order:
        # 모자란 장수 = 목표 - 지금. 같으면 평가 → 검증 → 학습 순
        name = max(["test", "val", "train"], key=lambda k: RATIOS[k] * total - filled[k])
        filled[name] += len(g)
        for f in g:
            result[f] = name
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="이미 있는 분할을 덮어씀")
    args = parser.parse_args()

    out = SPLITS / "model1.csv"
    if out.exists() and not args.force:
        print(f"이미 있음: {out} (다시 만들려면 --force)")
        return

    # 묶음은 클래스 폴더마다 따로 만든다. 같은 잎(같은 group)이 두 클래스에 걸치면 서로 다른 분할로 갈 수 있으니 막는다
    new_groups = read_new_groups()
    labels_of: dict = {}
    for label, d in enumerate(MODEL1_DIRS):
        for f in (DATA / "직접촬영" / d).glob("*.jpg"):
            if f.name in new_groups:
                labels_of.setdefault(new_groups[f.name], set()).add(label)
    mixed = sorted(g for g, s in labels_of.items() if len(s) > 1)
    if mixed:
        raise SystemExit(f"같은 잎 묶음에 라벨 0과 1이 섞여 있음(라벨이나 group을 고칠 것): {', '.join(mixed)}")

    rng = random.Random(SEED)
    rows = []
    for label, d in enumerate(MODEL1_DIRS):
        # 직접 촬영: 묶음 단위로 나눔. 묶음 번호는 클래스마다 따로 붙임
        files = sorted((DATA / "직접촬영" / d).glob("*.jpg"))
        groups = make_groups(files)
        split_of = assign(groups, rng)
        for gi, g in enumerate(groups):
            for f in g:
                rows.append([f.relative_to(DATA).as_posix(), label, "직접촬영", f"{label}-{gi:02d}", split_of[f]])
        # 웹: 학습에만
        for f in sorted((DATA / "웹" / d).glob("*.jpg")):
            rows.append([f.relative_to(DATA).as_posix(), label, "웹", f"web-{f.stem}", "train"])

    SPLITS.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(["path", "label", "source", "group", "split"])
        w.writerows(rows)

    # 분할별·클래스별·출처별 장수 요약
    print(f"저장: {out}")
    for s in ["train", "val", "test"]:
        parts = []
        for label in range(2):
            for src in ["직접촬영", "웹"]:
                n = sum(1 for r in rows if r[4] == s and r[1] == label and r[2] == src)
                if n:
                    parts.append(f"{label}/{src} {n}")
            ng = len({r[3] for r in rows if r[4] == s and r[1] == label and r[2] == "직접촬영"})
            parts.append(f"(라벨{label} 묶음 {ng})")
        print(s, " ".join(parts))


if __name__ == "__main__":
    main()
