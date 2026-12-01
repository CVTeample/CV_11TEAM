"""평가 지표 계산과 실험 기록표(docs/실험기록.csv) 쓰기."""

import csv

import numpy as np

from common import LOG_CSV

# 실험 기록표 열 (구체화 문서 7절 '실행 기록' 항목 + 확인용 몇 칸)
LOG_COLUMNS = [
    "실행 이름", "실험", "대상 모델", "모델", "사전학습", "고정 범위", "데이터", "증강",
    "옵티마이저", "학습률", "epoch", "배치", "입력 크기", "시드",
    "최고 검증 정확도", "그 epoch", "평가 정확도", "평가 F1(초록 아님)", "평가 혼동행렬",
    "학습 시간(초)", "메모",
]


def confusion(y_true, y_pred, n: int = 2) -> np.ndarray:
    """혼동행렬: 행 = 정답, 열 = 예측."""
    m = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[int(t), int(p)] += 1
    return m


def report(y_true, y_pred, n: int = 2) -> dict:
    """정확도와 클래스별 정밀도·재현율·F1."""
    m = confusion(y_true, y_pred, n)
    out = {"acc": float(np.trace(m) / max(m.sum(), 1)), "cm": m}
    for c in range(n):
        tp = m[c, c]
        prec = tp / max(m[:, c].sum(), 1)
        rec = tp / max(m[c, :].sum(), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        out[c] = {"precision": float(prec), "recall": float(rec), "f1": float(f1), "support": int(m[c, :].sum())}
    return out


def cm_text(m: np.ndarray) -> str:
    """혼동행렬을 한 줄 글자로: [[a b] [c d]]."""
    return " ".join("[" + " ".join(str(v) for v in row) + "]" for row in m)


def append_log(row: dict) -> None:
    """실험 기록표에 한 줄 추가. 같은 '실행 이름'이 이미 있으면 그 줄을 바꾼다 (Excel용 utf-8-sig)."""
    rows = []
    if LOG_CSV.exists():
        with open(LOG_CSV, encoding="utf-8-sig") as fp:
            rows = [r for r in csv.DictReader(fp) if r["실행 이름"] != row["실행 이름"]]
    rows.append({k: row.get(k, "") for k in LOG_COLUMNS})
    LOG_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_CSV, "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=LOG_COLUMNS)
        w.writeheader()
        w.writerows(rows)
