"""최종 모델 2 (단풍 / 단풍 아님) 학습 — 조율 요청 R12 (나): 모델 1과 같은 공통 코드·같은 방식.

데이터 (수연 12-05 라벨, sandbox/KimSuYeon125/KSY_모델2_라벨검토/)
- 단풍(0): labels.csv에서 라벨이 '단풍'인 직접 촬영 74장 (원본은 data/직접촬영/, 잎 묶음 group 유지)
- 단풍 아님(1): 단풍아님/직접촬영 12장 중 667을 뺀 11장(R10) + 단풍아님/웹사진 39장
- 분할: 묶음 단위로 단풍 6:2:2, 직접 촬영 단풍 아님 11장은 7:2:2, 웹 사진은 학습에만(팀 규칙). 시드 42
  → 임시 모델 2(model2_tmp.py)와 같은 분할이다. 검증·평가의 단풍 아님이 2장씩뿐이라는 한계가 있다.

방식: 모델 1 최종(실험 N)과 같게 EfficientNet-B0, 특징 추출(1e-3) → 이어서 미세조정(1e-4),
최대 60 epoch·10번 참음, 검증 macro F1로 저장, 시드 42·7·123. 결과는 docs/실험기록.csv (대상 모델 2).
고르는 규칙: 검증 macro F1 평균이 높은 단계(특징 추출 / 미세조정). 같으면 검증 손실 평균이 낮은 단계
(가중치 저장 기준과 같은 규칙). 데모는 그 단계의 시드 42.
12-06 결과: 두 단계 모두 검증 macro F1 1.000(검증 단풍 아님 2장)이라 검증 손실로 골랐다(미세조정, 세 시드 모두 더 낮음).
구체화 문서 6절의 '차이가 없으면 단순한 특징 추출' 규칙을 따랐다면 특징 추출이다. 이 판단은 평가 결과를 본 뒤에 했다(보고서에 밝힘).
이미 학습한 실행(runs/<이름>/result.json이 있음)은 건너뛰고 요약만 다시 만든다.

사용: python -I src/model2.py
결과: splits/model2.csv, runs/M2_effb0_{feature,finetune}_s{시드}/, results/모델2_결과.md
"""
import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HERE, SPLITS  # noqa: E402
from model2_tmp import build_split  # noqa: E402
from common import RUNS  # noqa: E402
from train import make_cfg, run  # noqa: E402

SEEDS = [42, 7, 123]
SPLIT = "model2"
TAG = "model2(12-06, 단풍74·단풍아님 직접11+웹39)"


def make_split() -> None:
    """임시 모델 2와 같은 규칙으로 분할을 만든 뒤 model2.csv로 저장한다 (같은 시드라 내용도 같다)."""
    build_split()  # splits/model2_tmp.csv를 다시 씀
    src = SPLITS / "model2_tmp.csv"
    (SPLITS / f"{SPLIT}.csv").write_bytes(src.read_bytes())


def cached(name: str):
    """이미 학습한 실행이면 결과(dict)에 최고 시점의 검증 손실을 붙여 돌려준다. 없으면 None."""
    f = RUNS / name / "result.json"
    if not f.exists():
        return None
    return json.loads(f.read_text(encoding="utf-8"))


def best_val_loss(r: dict) -> float:
    """history.csv에서 최고 시점(best_epoch)의 검증 손실."""
    with open(RUNS / r["cfg"]["name"] / "history.csv", encoding="utf-8-sig") as fp:
        for row in csv.DictReader(fp):
            if int(row["epoch"]) == r["best_epoch"]:
                return float(row["val_loss"])
    raise ValueError(r["cfg"]["name"])


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    make_split()
    res = {"feature": [], "finetune": []}
    for s in SEEDS:
        base = dict(exp="모델2", target=2, model="efficientnet_b0", data="direct_web", split=SPLIT,
                    split_tag=TAG, epochs=60, patience=10, seed=s)
        f = cached(f"M2_effb0_feature_s{s}") or run(make_cfg(name=f"M2_effb0_feature_s{s}", stage="feature", **base),
                                                     show_bar=False)
        res["feature"].append(f)
        ft = cached(f"M2_effb0_finetune_s{s}") or run(
            make_cfg(name=f"M2_effb0_finetune_s{s}", stage="finetune", init=f"M2_effb0_feature_s{s}", **base),
            show_bar=False)
        res["finetune"].append(ft)
        print(f"시드 {s}: 특징 추출 검증 F1 {f['best_val_f1']:.3f} 평가 {f['test_acc']:.3f} / "
              f"미세조정 검증 F1 {ft['best_val_f1']:.3f} 평가 {ft['test_acc']:.3f}", flush=True)

    def ms(xs):
        return f"{statistics.mean(xs):.3f}±{statistics.pstdev(xs):.3f}"

    rows = []
    for stage, rs in res.items():
        rows.append((stage, ms([r["best_val_f1"] for r in rs]), ms([best_val_loss(r) for r in rs]), ms([r["test_acc"] for r in rs]),
                     ms([r["test_f1"] for r in rs]), " / ".join(str(r["test_cm"]) for r in rs)))
    vf = {st: statistics.mean(r["best_val_f1"] for r in rs) for st, rs in res.items()}
    vl = {st: statistics.mean(best_val_loss(r) for r in rs) for st, rs in res.items()}
    if vf["finetune"] != vf["feature"]:
        pick = max(vf, key=vf.get)
    else:
        pick = min(vl, key=vl.get)  # 검증 F1이 같으면 검증 손실이 낮은 쪽 (저장 기준과 같은 규칙)
    n = res["feature"][0]
    lines = [
        "# 최종 모델 2 결과 (단풍 / 단풍 아님, EfficientNet-B0, 시드 42·7·123)", "",
        f"학습 {n['n_train']}장(웹 39 포함) · 검증 {n['n_val']}장 · 평가 {n['n_test']}장 (검증·평가는 직접 촬영만).",
        "**검증·평가의 단풍 아님이 2장씩뿐이라 숫자는 참고용이다.** 1장이 평가 정확도 약 7%p.", "",
        "| 단계 | 검증 macro F1 | 검증 손실(최고 시점) | 평가 정확도 | 평가 macro F1 | 평가 혼동행렬(시드별, 행=정답 단풍/단풍 아님) |",
        "|---|---|---|---|---|---|",
        *[f"| {a} | {b} | {c} | {d} | {e} | {g} |" for a, b, c, d, e, g in rows], "",
        f"고른 단계: **{pick}** → 데모는 `M2_effb0_{pick}_s42`. 규칙: 검증 macro F1 평균이 높은 쪽, 같으면 검증 손실 평균이 낮은 쪽(가중치 저장 기준과 같은 규칙).",
        "두 단계 모두 검증 macro F1 1.000이라 검증 손실로 정했다. 구체화 문서 6절의 '차이가 없으면 단순한 특징 추출' 규칙이면 특징 추출이 된다.",
        "이 판단은 평가 결과를 본 뒤에 했다. 평가 단풍 아님이 2장뿐이라 두 단계의 평가 차이(단풍을 단풍 아님으로 본 장수)도 크게 믿기 어렵다.",
    ]
    out = HERE / "results" / "모델2_결과.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (HERE / "results" / "모델2_선택.json").write_text(
        json.dumps({"stage": pick, "demo_run": f"M2_effb0_{pick}_s42"}, ensure_ascii=False), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
