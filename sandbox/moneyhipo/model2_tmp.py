"""cascade(모델 1 → 모델 2)와 데모 앱이 돌아가는지 확인하기 위한 **임시** 모델 2.

최종 모델 2는 수연이 R10·R11 기준으로 정리한 라벨로 학습한다(조율_요청 R11). 이건 그 전까지 끼워 두는 자리용이다.
실험기록(docs/실험기록.csv)에는 남기지 않는다.

데이터 (수연 폴더 sandbox/KimSuYeon125/KSY_모델2_라벨검토/, 12-05 커밋):
- 단풍(0): labels.csv에서 라벨이 '단풍'인 직접 촬영 74장 (data/직접촬영/에 있는 원본 사용, 잎 묶음 group 유지)
- 단풍 아님(1): 단풍아님/직접촬영 12장 중 667을 뺀 11장(12-05 R10 답변: 667 제외, 653·664 포함) + 단풍아님/웹사진 39장(학습에만)
- 분할: 묶음 단위로 단풍 6:2:2, 직접 촬영 단풍 아님 11장은 7:2:2. 웹 사진은 학습에만 (팀 규칙)
결과: splits/model2_tmp.csv, runs/T2_tmp_effb0_feature/ (가중치)
사용: python -I sandbox/moneyhipo/model2_tmp.py
"""
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SPLITS  # noqa: E402
from train import make_cfg, run  # noqa: E402

KSY = Path("..") / "sandbox" / "KimSuYeon125" / "KSY_모델2_라벨검토"  # data/ 기준 상대 경로
ROOT_KSY = Path(__file__).resolve().parents[1] / "KimSuYeon125" / "KSY_모델2_라벨검토"
BORDER = {"1000038667"}  # R10 답변(12-05): 667은 빼고 653·664는 단풍 아님에 넣는다
RUN = "T2_tmp_effb0_feature"


def build_split():
    rng = random.Random(42)
    rows = []
    with open(ROOT_KSY / "labels.csv", encoding="utf-8-sig") as f:
        autumn = [r for r in csv.DictReader(f) if r["label"] == "단풍"]
    groups = sorted({r["group"] for r in autumn})
    rng.shuffle(groups)
    n = len(groups)
    part = {g: ("train" if i < round(n * 0.6) else "val" if i < round(n * 0.8) else "test") for i, g in enumerate(groups)}
    for r in autumn:
        rows.append({"path": r["path"], "label": 0, "source": "직접촬영", "group": r["group"], "split": part[r["group"]]})
    direct = sorted(p for p in (ROOT_KSY / "단풍아님" / "직접촬영").glob("*.jpg") if p.stem not in BORDER)
    rng.shuffle(direct)
    for i, p in enumerate(direct):
        sp = "train" if i < 7 else "val" if i < 9 else "test"
        rows.append({"path": (KSY / "단풍아님" / "직접촬영" / p.name).as_posix(), "label": 1, "source": "직접촬영",
                     "group": f"ksy-{p.stem}", "split": sp})
    for p in sorted((ROOT_KSY / "단풍아님" / "웹사진").glob("*.jpg")):
        rows.append({"path": (KSY / "단풍아님" / "웹사진" / p.name).as_posix(), "label": 1, "source": "웹",
                     "group": f"web-{p.stem}", "split": "train"})
    with open(SPLITS / "model2_tmp.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for sp in ("train", "val", "test"):
        c = [sum(1 for r in rows if r["split"] == sp and r["label"] == k) for k in (0, 1)]
        print(f"{sp}: 단풍 {c[0]}, 단풍 아님 {c[1]}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    build_split()
    cfg = make_cfg(name=RUN, exp="임시", model="efficientnet_b0", stage="feature", data="direct_web",
                   split="model2_tmp", nolog=True, epochs=60, patience=10)
    res = run(cfg)
    print(f"검증 macro F1 {res['best_val_f1']:.3f}, 평가 정확도 {res['test_acc']:.3f} (평가 {res['n_test']}장, 참고만)")


if __name__ == "__main__":
    main()
