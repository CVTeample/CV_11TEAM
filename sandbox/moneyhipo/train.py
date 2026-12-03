"""모델 1 학습 (구체화 문서 6절 학습 시작값).

- 검증 성능(정확도, 같으면 손실이 낮은 쪽)이 가장 좋은 시점의 가중치를 저장
- 검증 성능이 PATIENCE번 연속 나아지지 않으면 조기 종료
- 손실은 클래스 가중치를 준 교차 엔트로피 (학습 데이터 장수의 역수 비율)
- 학습이 끝나면 그 가중치로 평가 데이터를 한 번 재고, docs/실험기록.csv에 한 줄 남긴다

실행 예:
  python train.py --name C_resnet18_feature --exp C --model resnet18 --stage feature
  python train.py --name C_resnet18_finetune --exp C --model resnet18 --stage finetune --init C_resnet18_feature
"""

import argparse
import json
import random
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from common import RUNS, device, set_seed
from dataset import LeafDataset, build_transform, read_split, select
from metrics import append_log, cm_text, report
from models import build_model, set_stage

# [시작값] 구체화 문서 6절 표
DEFAULTS = {"batch": 16, "epochs": 30, "patience": 5, "lr_feature": 1e-3, "lr_finetune": 1e-4, "lr_all": 1e-3}
# 실험 H: SGD는 수업 11주 전이학습 설정(모멘텀 0.9)을 따른다
SGD_MOMENTUM = 0.9


def subsample(rows: list, frac: float, seed: int) -> list:
    """실험 G: 학습 데이터를 클래스마다 frac 비율만 남긴다. 같은 잎 묶음(group) 단위로 뺀다.

    묶음을 섞은 뒤 앞에서부터 담아, 담은 장수가 목표(클래스 장수 × frac)에 닿으면 멈춘다.
    """
    if frac >= 1.0:
        return rows
    rng = random.Random(seed)
    out = []
    for label in sorted({r["label"] for r in rows}):
        cls = [r for r in rows if r["label"] == label]
        groups: dict = {}
        for r in cls:
            groups.setdefault(r["group"], []).append(r)
        order = sorted(groups)
        rng.shuffle(order)
        target, kept = frac * len(cls), []
        for g in order:
            if len(kept) >= target:
                break
            kept += groups[g]
        out += kept
    return out


def freeze_bn_stats(model: nn.Module) -> None:
    """학습하지 않는(고정된) 배치정규화 층은 평가 모드로 둬서 ImageNet 통계를 그대로 쓴다."""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


@torch.no_grad()
def predict(model, loader, dev):
    """(정답, 예측, 초록 아님 확률, 평균 손실)을 돌려준다."""
    model.eval()
    ys, ps, probs, loss_sum, n = [], [], [], 0.0, 0
    ce = nn.CrossEntropyLoss(reduction="sum")
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        out = model(x)
        loss_sum += ce(out, y).item()
        n += len(y)
        pr = out.softmax(1)
        ys += y.tolist()
        ps += pr.argmax(1).tolist()
        probs += pr[:, 1].tolist()
    return ys, ps, probs, loss_sum / max(n, 1)


def run(cfg: dict, show_bar: bool = True) -> dict:
    """설정 하나로 학습·평가하고 결과(dict)를 돌려준다."""
    set_seed(cfg["seed"])
    dev = device()
    out_dir = RUNS / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_split("model1")
    train_rows = subsample(select(rows, "train", cfg["data"]), cfg["frac"], cfg["seed"])
    train_ds = LeafDataset(train_rows, build_transform(True, cfg["aug"]))
    # 검증·평가는 데모와 같은 직접 촬영 사진만
    val_ds = LeafDataset(select(rows, "val", "direct"), build_transform(False))
    test_ds = LeafDataset(select(rows, "test", "direct"), build_transform(False))
    g = torch.Generator().manual_seed(cfg["seed"])
    train_dl = DataLoader(train_ds, batch_size=cfg["batch"], shuffle=True, generator=g, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=64, num_workers=0)
    test_dl = DataLoader(test_ds, batch_size=64, num_workers=0)

    model = build_model(cfg["model"], pretrained=cfg["model"] != "smallcnn")
    if cfg.get("init"):
        # 2차 미세조정: 1차(특징 추출) 결과에서 이어서 학습
        model.load_state_dict(torch.load(RUNS / cfg["init"] / "best.pth", map_location="cpu"))
    params = set_stage(model, cfg["model"], cfg["stage"])
    model.to(dev)

    # 클래스 가중치: 장수가 적은 클래스의 손실을 크게
    counts = torch.bincount(torch.tensor(train_ds.labels()), minlength=2).float()
    weight = (counts.sum() / (2 * counts)).to(dev)
    criterion = nn.CrossEntropyLoss(weight=weight)
    if cfg["opt"] == "sgd":
        optimizer = torch.optim.SGD(params, lr=cfg["lr"], momentum=SGD_MOMENTUM)
    else:
        optimizer = torch.optim.Adam(params, lr=cfg["lr"])

    best = {"acc": -1, "loss": 1e9, "epoch": 0}
    history, bad = [], 0
    t0 = time.time()
    bar = tqdm(range(1, cfg["epochs"] + 1), desc=cfg["name"], disable=not show_bar, ncols=100)
    for epoch in bar:
        model.train()
        freeze_bn_stats(model)
        tr_loss, tr_n, tr_ok = 0.0, 0, 0
        for x, y in train_dl:
            x, y = x.to(dev), y.to(dev)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * len(y)
            tr_n += len(y)
            # 학습 정확도: 증강된 학습 사진에 대한 정답률 (검증 정확도와 벌어지면 과적합)
            tr_ok += (out.argmax(1) == y).sum().item()
        vy, vp, _, vloss = predict(model, val_dl, dev)
        vacc = report(vy, vp)["acc"]
        history.append({"epoch": epoch, "train_loss": tr_loss / tr_n, "train_acc": tr_ok / tr_n,
                        "val_loss": vloss, "val_acc": vacc})
        bar.set_postfix(val_acc=f"{vacc:.3f}", best=f"{max(best['acc'], vacc):.3f}")
        # 정확도가 오르거나, 같으면 손실이 줄었을 때를 '나아짐'으로 본다
        if vacc > best["acc"] or (vacc == best["acc"] and vloss < best["loss"]):
            best = {"acc": vacc, "loss": vloss, "epoch": epoch}
            torch.save(model.state_dict(), out_dir / "best.pth")
            bad = 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    seconds = time.time() - t0

    # 가장 좋았던 시점의 가중치로 평가 데이터를 한 번 잰다
    model.load_state_dict(torch.load(out_dir / "best.pth", map_location=dev))
    ty, tp, tprob, _ = predict(model, test_dl, dev)
    rep = report(ty, tp)

    result = {
        "cfg": cfg, "best_val_acc": best["acc"], "best_epoch": best["epoch"], "epochs_run": len(history),
        "test_acc": rep["acc"], "test_f1_1": rep[1]["f1"], "test_cm": rep["cm"].tolist(), "seconds": seconds,
        "n_train": len(train_ds), "n_val": len(val_ds), "n_test": len(test_ds),
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out_dir / "history.csv", "w", encoding="utf-8-sig") as fp:
        fp.write("epoch,train_loss,train_acc,val_loss,val_acc\n")
        for h in history:
            fp.write(f"{h['epoch']},{h['train_loss']:.4f},{h['train_acc']:.4f},{h['val_loss']:.4f},{h['val_acc']:.4f}\n")

    stage_name = {"feature": "몸통 고정(fc만)", "finetune": "마지막 블록+fc", "all": "전체"}[cfg["stage"]]
    append_log({
        "실행 이름": cfg["name"], "실험": cfg["exp"], "대상 모델": 1, "모델": cfg["model"],
        "사전학습": "ImageNet" if cfg["model"] != "smallcnn" else "없음", "고정 범위": stage_name,
        "데이터": {"direct": "직접촬영", "direct_web": "직접촬영+웹"}[cfg["data"]], "증강": cfg["aug"],
        "옵티마이저": "SGD(모멘텀 0.9)" if cfg["opt"] == "sgd" else "Adam", "학습률": cfg["lr"], "epoch": f"{len(history)}/{cfg['epochs']}", "배치": cfg["batch"],
        "입력 크기": 224, "시드": cfg["seed"], "최고 검증 정확도": f"{best['acc']:.3f}", "그 epoch": best["epoch"],
        "평가 정확도": f"{rep['acc']:.3f}", "평가 F1(초록 아님)": f"{rep[1]['f1']:.3f}",
        "평가 혼동행렬": cm_text(rep["cm"]), "학습 시간(초)": f"{seconds:.1f}",
        "메모": (f"{cfg['init']}에서 이어서; " if cfg.get("init") else "")
        + (f"학습 데이터 {cfg['frac']:.0%}만; " if cfg["frac"] < 1.0 else "")
        + f"학습 {len(train_ds)}장, 검증 {len(val_ds)}장, 평가 {len(test_ds)}장",
    })
    return result


def make_cfg(**kw) -> dict:
    """기본값을 채운 설정을 만든다."""
    cfg = {"seed": 42, "data": "direct_web", "aug": "basic", "batch": DEFAULTS["batch"],
           "epochs": DEFAULTS["epochs"], "patience": DEFAULTS["patience"], "init": None,
           "opt": "adam", "frac": 1.0}
    cfg.update({k: v for k, v in kw.items() if v is not None})
    if "lr" not in cfg or cfg["lr"] is None:
        cfg["lr"] = DEFAULTS["lr_" + cfg["stage"]]
    return cfg


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--exp", default="-")
    p.add_argument("--model", default="resnet18", choices=["resnet18", "vgg19_bn", "smallcnn"])
    p.add_argument("--stage", default="feature", choices=["feature", "finetune", "all"])
    p.add_argument("--init", default=None, help="이어서 학습할 실행 이름 (미세조정)")
    p.add_argument("--data", default="direct_web", choices=["direct", "direct_web"])
    p.add_argument("--aug", default="basic", choices=["none", "basic", "color"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--opt", default="adam", choices=["adam", "sgd"])
    p.add_argument("--frac", type=float, default=1.0, help="학습 데이터 비율 (실험 G)")
    a = p.parse_args()
    cfg = make_cfg(**vars(a))
    r = run(cfg)
    print(json.dumps({k: v for k, v in r.items() if k != "cfg"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
