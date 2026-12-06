"""모델 1 학습 (구체화 문서 6절 학습 시작값).

- 검증 성능(macro F1, 같으면 손실이 낮은 쪽)이 가장 좋은 시점의 가중치를 저장 (12-03 정확도 → macro F1)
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
from dataset import LeafDataset, read_split, select, transform_for
from metrics import append_log, cm_text, macro_f1, report
from models import build_model, remap_head, set_stage

# 구체화 문서 6절 표. epoch·참음은 12-03 실험 L 결과로 30·5 → 60·10으로 바꿈(검증 53장에서 5번 참음은 너무 일찍 멈춤)
DEFAULTS = {"batch": 16, "epochs": 60, "patience": 10, "lr_feature": 1e-3, "lr_finetune": 1e-4, "lr_all": 1e-3}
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

    rows = read_split(cfg.get("split", "model1"))  # 모델 2 임시 학습은 split="model2_tmp"
    train_rows = subsample(select(rows, "train", cfg["data"]), cfg["frac"], cfg["seed"])
    train_ds = LeafDataset(train_rows, transform_for(cfg, True))
    # 검증·평가는 데모와 같은 직접 촬영 사진만
    val_ds = LeafDataset(select(rows, "val", "direct"), transform_for(cfg, False))
    test_ds = LeafDataset(select(rows, "test", "direct"), transform_for(cfg, False))
    g = torch.Generator().manual_seed(cfg["seed"])
    train_dl = DataLoader(train_ds, batch_size=cfg["batch"], shuffle=True, generator=g, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=64, num_workers=0)
    test_dl = DataLoader(test_ds, batch_size=64, num_workers=0)

    model = build_model(cfg["model"], pretrained=cfg["model"] != "smallcnn", head_dropout=cfg.get("head_dropout", 0.0))
    if cfg.get("init"):
        # 2차 미세조정: 1차(특징 추출) 결과에서 이어서 학습 (드롭아웃을 새로 붙였으면 fc 이름만 맞춰 준다)
        state = torch.load(RUNS / cfg["init"] / "best.pth", map_location="cpu")
        model.load_state_dict(remap_head(state, model))
    params = set_stage(model, cfg["model"], cfg["stage"])
    model.to(dev)

    # 클래스 가중치: 장수가 적은 클래스의 손실을 크게
    counts = torch.bincount(torch.tensor(train_ds.labels()), minlength=2).float()
    weight = (counts.sum() / (2 * counts)).to(dev)
    criterion = nn.CrossEntropyLoss(weight=weight)
    # 가중치 감쇠(weight decay): 가중치가 커지지 않게 눌러 과적합을 줄인다 (실험 K, 기본 0)
    wd = cfg.get("wd", 0.0)
    if cfg["opt"] == "sgd":
        optimizer = torch.optim.SGD(params, lr=cfg["lr"], momentum=SGD_MOMENTUM, weight_decay=wd)
    else:
        optimizer = torch.optim.Adam(params, lr=cfg["lr"], weight_decay=wd)

    # 최고 시점 기준: 검증 macro F1 (두 클래스 F1의 평균). 클래스 장수가 달라 정확도보다 공정하다
    best = {"f1": -1, "acc": 0, "loss": 1e9, "epoch": 0}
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
        vrep = report(vy, vp)
        vacc, vf1 = vrep["acc"], macro_f1(vrep)
        history.append({"epoch": epoch, "train_loss": tr_loss / tr_n, "train_acc": tr_ok / tr_n,
                        "val_loss": vloss, "val_acc": vacc, "val_f1": vf1})
        bar.set_postfix(val_f1=f"{vf1:.3f}", best=f"{max(best['f1'], vf1):.3f}")
        # macro F1이 오르거나, 같으면 손실이 줄었을 때를 '나아짐'으로 본다 (조기 종료도 같은 기준)
        if vf1 > best["f1"] or (vf1 == best["f1"] and vloss < best["loss"]):
            best = {"f1": vf1, "acc": vacc, "loss": vloss, "epoch": epoch}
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
        "cfg": cfg, "best_val_f1": best["f1"], "best_val_acc": best["acc"], "best_epoch": best["epoch"],
        "epochs_run": len(history), "test_acc": rep["acc"], "test_f1": macro_f1(rep), "test_f1_1": rep[1]["f1"],
        "test_cm": rep["cm"].tolist(), "seconds": seconds,
        "n_train": len(train_ds), "n_val": len(val_ds), "n_test": len(test_ds),
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out_dir / "history.csv", "w", encoding="utf-8-sig") as fp:
        fp.write("epoch,train_loss,train_acc,val_loss,val_acc,val_f1\n")
        for h in history:
            fp.write(f"{h['epoch']},{h['train_loss']:.4f},{h['train_acc']:.4f},{h['val_loss']:.4f},"
                     f"{h['val_acc']:.4f},{h['val_f1']:.4f}\n")

    if cfg.get("nolog"):  # 임시 학습(예: cascade 확인용 모델 2)은 실험기록에 안 남긴다
        return result
    stage_name = {"feature": "몸통 고정(fc만)", "finetune": "마지막 블록+fc", "all": "전체"}[cfg["stage"]]
    append_log({
        "실행 이름": cfg["name"], "분할": cfg.get("split_tag"), "실험": cfg["exp"], "대상 모델": cfg.get("target", 1), "모델": cfg["model"],
        "사전학습": "ImageNet" if cfg["model"] != "smallcnn" else "없음", "고정 범위": stage_name,
        "데이터": {"direct": "직접촬영", "direct_web": "직접촬영+웹"}[cfg["data"]], "증강": cfg["aug"],
        "옵티마이저": "SGD(모멘텀 0.9)" if cfg["opt"] == "sgd" else "Adam", "학습률": cfg["lr"], "epoch": f"{len(history)}/{cfg['epochs']}", "배치": cfg["batch"],
        "입력 크기": 224, "시드": cfg["seed"], "최고 검증 macro F1": f"{best['f1']:.3f}",
        "최고 검증 정확도": f"{best['acc']:.3f}", "그 epoch": best["epoch"],
        "평가 정확도": f"{rep['acc']:.3f}", "평가 macro F1": f"{macro_f1(rep):.3f}",
        "평가 F1(초록 아님)": f"{rep[1]['f1']:.3f}",
        "평가 혼동행렬": cm_text(rep["cm"]), "학습 시간(초)": f"{seconds:.1f}",
        "메모": (f"{cfg['init']}에서 이어서; " if cfg.get("init") else "")
        + (f"학습 데이터 {cfg['frac']:.0%}만; " if cfg["frac"] < 1.0 else "")
        + ("흑백 입력; " if cfg.get("gray") else "")
        + (f"드롭아웃 {cfg['head_dropout']}; " if cfg.get("head_dropout") else "")
        + (f"가중치 감쇠 {cfg['wd']}; " if cfg.get("wd") else "")
        + ("전체 축소(자르기 없음); " if cfg.get("view") == "full" else "")
        + f"학습 {len(train_ds)}장, 검증 {len(val_ds)}장, 평가 {len(test_ds)}장",
    })
    return result


def make_cfg(**kw) -> dict:
    """기본값을 채운 설정을 만든다."""
    cfg = {"seed": 42, "data": "direct_web", "aug": "basic", "batch": DEFAULTS["batch"],
           "epochs": DEFAULTS["epochs"], "patience": DEFAULTS["patience"], "init": None,
           "opt": "adam", "frac": 1.0, "view": "crop", "gray": False, "head_dropout": 0.0, "wd": 0.0}
    cfg.update({k: v for k, v in kw.items() if v is not None})
    if "lr" not in cfg or cfg["lr"] is None:
        cfg["lr"] = DEFAULTS["lr_" + cfg["stage"]]
    return cfg


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--exp", default="-")
    p.add_argument("--model", default="resnet18",
                   choices=["resnet18", "vgg19_bn", "smallcnn", "mobilenet_v3_small", "efficientnet_b0"])
    p.add_argument("--head-dropout", dest="head_dropout", type=float, default=None, help="마지막 층 앞 드롭아웃 (실험 K)")
    p.add_argument("--wd", type=float, default=None, help="가중치 감쇠 (실험 K)")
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
    p.add_argument("--view", default="crop", choices=["crop", "full"], help="full = 자르지 않고 전체 축소 (실험 J)")
    p.add_argument("--gray", action="store_true", help="흑백 입력 (실험 I)")
    a = p.parse_args()
    cfg = make_cfg(**vars(a))
    r = run(cfg)
    print(json.dumps({k: v for k, v in r.items() if k != "cfg"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
