"""겹쳐 보기(cascade) 전체 평가: 사진 → 초록잎 / 단풍 / 단풍 아님 / 애매함 (구체화 문서 8절 '겹쳐 보기 전체').

두 모델 어느 쪽의 학습·검증에도 쓰지 않은 직접 촬영 사진만 쓴다.
- 모델 1 평가 55장: 초록잎 23장은 정답 '초록잎'. 초록 아님 32장은 모델 2 라벨(수연 labels.csv)로 정답을 정한다.
  모델 2 학습·검증에 들어간 사진은 뺀다(새는 것 방지). 모델 2 라벨이 예외(X)인 사진도 뺀다.
- 모델 2 평가의 단풍 아님 직접 촬영 2장 (모델 1은 본 적 없는 사진)
- 수연 도전 사진 7장 (12-04, 초록 덤불 위 물든 잎, 정답 단풍 — R10. 어느 모델에도 안 씀)
'애매함'은 틀린 것도 맞힌 것도 아닌 따로 센다.

사용: python -I src/eval_cascade.py  → results/cascade_평가.md
"""
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cascade import Cascade  # noqa: E402
from common import DATA, HERE, ROOT  # noqa: E402
from dataset import read_split  # noqa: E402

KSY = ROOT / "sandbox" / "KimSuYeon125" / "KSY_모델2_라벨검토"
CLASSES = ["초록잎", "단풍", "단풍 아님"]


def cases():
    m1 = read_split("model1")
    m2 = read_split("model2")
    m2_seen = {Path(r["path"]).name for r in m2 if r["split"] in ("train", "val")}
    with open(KSY / "labels.csv", encoding="utf-8-sig") as f:
        m2_label = {r["filename"]: r["label"] for r in csv.DictReader(f)}
    out = []
    for r in m1:
        if r["split"] != "test" or r["source"] != "직접촬영":
            continue
        name = Path(r["path"]).name
        if r["label"] == "0":
            out.append((DATA / r["path"], "초록잎", "모델1 평가"))
        elif name in m2_seen:
            continue
        elif m2_label.get(name) == "단풍":
            out.append((DATA / r["path"], "단풍", "모델1 평가"))
    for r in m2:
        if r["split"] == "test" and r["label"] == "1" and r["source"] == "직접촬영":
            out.append(((DATA / r["path"]).resolve(), "단풍 아님", "모델2 평가"))
    for p in sorted((KSY / "도전" / "수연_도전사진_2026-12-04").glob("*.jpg")):
        out.append((p, "단풍", "수연 도전 7장"))
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    cas = Cascade()
    rows = []
    for path, truth, group in cases():
        r = cas(path)
        rows.append((group, path.name, truth, r["판정"], r["모델1"]["초록 아님"], (r["모델2"] or {}).get("단풍 아님")))
    lines = [f"# cascade 전체 평가 (모델 1 `{cas.run1}` 범위 {cas.band1}, 모델 2 `{cas.run2}` 범위 {cas.band2})", "",
             "두 모델 모두 학습·검증에 안 쓴 직접 촬영 사진. 애매함은 따로 센다.", "",
             "| 묶음 | 장수 | 맞힘 | 틀림 | 애매함 |", "|---|---|---|---|---|"]
    for g in ["모델1 평가", "모델2 평가", "수연 도전 7장", "전체"]:
        sel = [x for x in rows if g == "전체" or x[0] == g]
        ok = sum(x[2] == x[3] for x in sel)
        amb = sum(x[3] == "애매함" for x in sel)
        lines.append(f"| {g} | {len(sel)} | {ok} | {len(sel) - ok - amb} | {amb} |")
    cm = Counter((x[2], x[3]) for x in rows)
    lines += ["", "혼동표 (행 = 정답, 열 = 판정)", "", "| 정답 \ 판정 | " + " | ".join(CLASSES + ["애매함"]) + " |",
              "|---|---|---|---|---|"]
    for t in CLASSES:
        lines.append(f"| {t} | " + " | ".join(str(cm[(t, p)]) for p in CLASSES + ["애매함"]) + " |")
    lines += ["", "틀리거나 애매한 사진", "", "| 묶음 | 사진 | 정답 | 판정 | 초록 아님 확률 | 단풍 아님 확률 |", "|---|---|---|---|---|---|"]
    for g, n, t, p, p1, p2 in rows:
        if t != p:
            lines.append(f"| {g} | {n} | {t} | {p} | {p1:.2f} | {'-' if p2 is None else f'{p2:.2f}'} |")
    (HERE / "results" / "cascade_평가.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
