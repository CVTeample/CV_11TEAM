"""실험 O: 잎 마스크 활용 (모델 1). 입력 방식 3가지를 같은 조건에서 비교한다.

- rgb   : 원본 사진 (비교 기준)
- black : 마스크 밖(배경)을 검게 칠한 사진
- rgbm  : 원본 RGB + 마스크를 4번째 채널로 (첫 합성곱 층을 4채널로 바꾸고, 마스크 채널 가중치는 0에서 시작)

공정하게 비교하려고 세 방식 모두 '첫 합성곱 층'도 학습한다(4채널은 첫 층이 학습돼야 마스크를 쓸 수 있어서).
첫 층 학습률은 1e-4 [시작값] (사전학습 가중치를 크게 흔들지 않게).
- MobileNetV3-Small: 첫 층 + 마지막 층 (특징 추출에 첫 층만 추가)
- EfficientNet-B0: 1차(첫 층 + 마지막 층) → 2차 미세조정(첫 층 + 마지막 블록 + 마지막 층), 같은 방식·시드의 1차에서 이어서

데이터: 분할 v2, 직접 촬영만(웹 제외, 12-03 결정). 시드 42·7·123. 최대 60 epoch, 10번 참음, 검증 macro F1로 저장.
평가: 평가 55장 + 합성 도전(초록 배경 / 갈색 배경, build_synth.py). 마스크는 데모와 같이 GrabCut으로 만든 것(leaf_mask.py).
기존 실험 N 가중치(원본 파이프라인)도 합성 도전으로 같이 잰다(참고).

실행: python -I sandbox/moneyhipo/mask_exp.py
결과: runs/O_*/, docs/실험기록.csv(실험 O), sandbox/moneyhipo/results/실험O_마스크.csv·요약
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2
from torchvision.transforms.functional import pil_to_tensor
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import DATA, MEAN, RUNS, STD, device, load_image, set_seed  # noqa: E402
from dataset import LeafDataset, read_split, select, transform_for  # noqa: E402
from leaf_mask import blackout, load_mask  # noqa: E402
from metrics import append_log, cm_text, macro_f1, report  # noqa: E402
from models import build_model, set_stage  # noqa: E402
from train import freeze_bn_stats, predict  # noqa: E402

SEEDS = [42, 7, 123]
MODES = ["rgb", "black", "rgbm"]
EPOCHS, PATIENCE, BATCH = 60, 10, 16
LR = {"feature": 1e-3, "finetune": 1e-4}
LR_FIRST = 1e-4  # [시작값] 첫 합성곱 층 학습률
OUT = HERE / "results"
MODE_KO = {"rgb": "원본", "black": "배경 검게", "rgbm": "RGB+마스크 4채널"}
# 합성 도전 4종 (build_synth.py): 배경 초록/갈색 × 잎 크게(65%)/작게(40%)
SYN_KEYS = ["synth_green", "synth_green_small", "synth_brown", "synth_brown_small"]
SYN_KO = {"synth_green": "합성 초록배경", "synth_green_small": "합성 초록배경(작은 잎)",
          "synth_brown": "합성 갈색배경", "synth_brown_small": "합성 갈색배경(작은 잎)"}
# --smoke: 1 epoch·시드 하나로 코드가 도는지만 본다 (실험 기록에 안 남김)
SMOKE = "--smoke" in sys.argv
if SMOKE:
    EPOCHS, SEEDS = 1, [42]


# ---------- 데이터 ----------
class MaskLeafDataset(Dataset):
    """사진과 마스크를 함께 읽어 입력 방식(mode)에 맞는 텐서를 만든다. 뒤집기·회전·자르기는 사진과 마스크에 똑같이."""

    _cache: dict = {}

    def __init__(self, rows, mode: str, train: bool):
        self.rows, self.mode = rows, mode
        for r in rows:
            if r["path"] not in self._cache:
                img = load_image(DATA / r["path"])
                self._cache[r["path"]] = (img, load_mask(r["path"], img.size))
        # 기존 dataset.build_transform(basic, crop)과 같은 설정을 v2로 (마스크도 같이 변환)
        if train:
            geo = [v2.RandomResizedCrop(224, scale=(0.6, 1.0), antialias=True), v2.RandomHorizontalFlip(),
                   v2.RandomVerticalFlip(), v2.RandomRotation(20), v2.ColorJitter(brightness=0.1, contrast=0.1)]
        else:
            geo = [v2.Resize(256, antialias=True), v2.CenterCrop(224)]
        self.tf = v2.Compose(geo)
        self.norm = v2.Compose([v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img, m = self._cache[r["path"]]
        if self.mode == "black":
            img = blackout(img, m)
        x = tv_tensors.Image(pil_to_tensor(img))
        mk = tv_tensors.Mask((pil_to_tensor(m) > 127).to(torch.uint8))
        x, mk = self.tf(x, mk)  # ColorJitter는 사진에만 적용된다
        x = self.norm(x)
        if self.mode == "rgbm":
            x = torch.cat([x, mk.float() * 2 - 1], 0)  # 마스크 0/1 → -1/1
        return x, torch.tensor(int(r["label"]))

    def labels(self):
        return [int(r["label"]) for r in self.rows]


# ---------- 모델 ----------
def first_conv_parent(model, name):
    """(첫 합성곱을 가진 모듈, 속성 이름)."""
    if name in ("mobilenet_v3_small", "efficientnet_b0"):
        return model.features[0], "0"
    if name == "resnet18":
        return model, "conv1"
    raise ValueError(name)


def first_conv(model, name) -> nn.Conv2d:
    parent, attr = first_conv_parent(model, name)
    return parent[int(attr)] if attr.isdigit() else getattr(parent, attr)


def to_4ch(model, name):
    """첫 합성곱 층을 4채널 입력으로 바꾼다. RGB 가중치는 사전학습 값 복사, 마스크 채널은 0에서 시작."""
    parent, attr = first_conv_parent(model, name)
    old = first_conv(model, name)
    new = nn.Conv2d(4, old.out_channels, old.kernel_size, old.stride, old.padding, bias=old.bias is not None)
    with torch.no_grad():
        new.weight[:, :3] = old.weight
        new.weight[:, 3:] = 0
        if old.bias is not None:
            new.bias.copy_(old.bias)
    if attr.isdigit():
        parent[int(attr)] = new
    else:
        setattr(parent, attr, new)
    return model


def build(name, mode, stage, init=None):
    """모델을 만들고 학습할 파라미터 그룹(본래 범위 + 첫 층)을 돌려준다."""
    model = build_model(name)
    if mode == "rgbm":
        to_4ch(model, name)
    if init:
        model.load_state_dict(torch.load(RUNS / init / "best.pth", map_location="cpu"))
    params = set_stage(model, name, stage)
    fc = first_conv(model, name)
    for p in fc.parameters():
        p.requires_grad = True
    first_ids = {id(p) for p in fc.parameters()}
    rest = [p for p in params if id(p) not in first_ids]
    groups = [{"params": rest, "lr": LR[stage]}, {"params": list(fc.parameters()), "lr": LR_FIRST}]
    return model, groups


# ---------- 학습·평가 ----------
def evaluate(model, rows, mode, dev):
    dl = DataLoader(MaskLeafDataset(rows, mode, False), batch_size=64, num_workers=0)
    ys, ps, _, _ = predict(model, dl, dev)
    return report(ys, ps)


def run_one(name, model_name, mode, stage, seed, init, rows, synth, bar_pos=1):
    set_seed(seed)
    dev = device()
    out_dir = RUNS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    train_rows = select(rows, "train", "direct")
    val_rows, test_rows = select(rows, "val", "direct"), select(rows, "test", "direct")
    train_ds = MaskLeafDataset(train_rows, mode, True)
    g = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True, generator=g, num_workers=0)
    val_dl = DataLoader(MaskLeafDataset(val_rows, mode, False), batch_size=64, num_workers=0)

    model, groups = build(model_name, mode, stage, init)
    model.to(dev)
    counts = torch.bincount(torch.tensor(train_ds.labels()), minlength=2).float()
    criterion = nn.CrossEntropyLoss(weight=(counts.sum() / (2 * counts)).to(dev))
    optimizer = torch.optim.Adam(groups)

    best = {"f1": -1, "acc": 0, "loss": 1e9, "epoch": 0}
    bad, n_ep, t0 = 0, 0, time.time()
    bar = tqdm(range(1, EPOCHS + 1), desc=name[:38], ncols=100, position=bar_pos, leave=False)
    for epoch in bar:
        n_ep = epoch
        model.train()
        freeze_bn_stats(model)
        for x, y in train_dl:
            x, y = x.to(dev), y.to(dev)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        vy, vp, _, vloss = predict(model, val_dl, dev)
        vrep = report(vy, vp)
        vf1 = macro_f1(vrep)
        bar.set_postfix(val_f1=f"{vf1:.3f}", best=f"{max(best['f1'], vf1):.3f}")
        if vf1 > best["f1"] or (vf1 == best["f1"] and vloss < best["loss"]):
            best = {"f1": vf1, "acc": vrep["acc"], "loss": vloss, "epoch": epoch}
            torch.save(model.state_dict(), out_dir / "best.pth")
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    seconds = time.time() - t0
    model.load_state_dict(torch.load(out_dir / "best.pth", map_location=dev))
    test = evaluate(model, test_rows, mode, dev)
    syn = {k: evaluate(model, [r for r in synth if r["split"] == k], mode, dev) for k in SYN_KEYS}

    # 4채널이면 마스크 채널 가중치가 실제로 학습됐는지 크기를 남긴다(0이면 마스크를 안 쓴 것)
    mask_w = float(first_conv(model, model_name).weight[:, 3:].detach().abs().mean()) if mode == "rgbm" else None
    res = {"name": name, "model": model_name, "mode": mode, "stage": stage, "seed": seed,
           "val_f1": best["f1"], "val_acc": best["acc"], "best_epoch": best["epoch"], "epochs_run": n_ep,
           "test_acc": test["acc"], "test_f1": macro_f1(test), "test_cm": test["cm"].tolist(),
           **{f"{k[6:]}_acc": syn[k]["acc"] for k in SYN_KEYS},
           **{f"{k[6:]}_cm": syn[k]["cm"].tolist() for k in SYN_KEYS},
           "mask_w": mask_w, "seconds": seconds}
    (out_dir / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    if SMOKE:
        return res
    stage_ko = {"feature": "첫 층+fc", "finetune": "첫 층+마지막 블록+fc"}[stage]
    append_log({
        "실행 이름": name, "실험": "O", "대상 모델": 1, "모델": model_name, "사전학습": "ImageNet",
        "고정 범위": stage_ko, "데이터": "직접촬영", "증강": "basic", "옵티마이저": "Adam",
        "학습률": f"{LR[stage]} (첫 층 {LR_FIRST})", "epoch": f"{n_ep}/{EPOCHS}", "배치": BATCH, "입력 크기": 224,
        "시드": seed, "최고 검증 macro F1": f"{best['f1']:.3f}", "최고 검증 정확도": f"{best['acc']:.3f}",
        "그 epoch": best["epoch"], "평가 정확도": f"{test['acc']:.3f}", "평가 macro F1": f"{macro_f1(test):.3f}",
        "평가 F1(초록 아님)": f"{test[1]['f1']:.3f}", "평가 혼동행렬": cm_text(test["cm"]),
        "학습 시간(초)": f"{seconds:.1f}",
        "메모": f"입력 {MODE_KO[mode]}; 합성 정확도 " + ", ".join(f"{SYN_KO[k]} {syn[k]['acc']:.3f}" for k in SYN_KEYS)
        + (f"; {init}에서 이어서" if init else "") + f"; 학습 {len(train_rows)}장",
    })
    return res


def eval_old_runs(rows, synth, dev):
    """기존 실험 N 가중치(원본 파이프라인, 첫 층 고정)를 평가 55장·합성 도전으로 잰다(참고)."""
    out = []
    for base, model_name in (("N_mobilenetv3s_feature_direct_ep60", "mobilenet_v3_small"),
                             ("N_effb0_finetune_direct_ep60", "efficientnet_b0")):
        for seed in SEEDS:
            name = base if seed == 42 else f"{base}_s{seed}"
            if not (RUNS / name / "best.pth").exists():
                continue
            cfg = json.loads((RUNS / name / "config.json").read_text(encoding="utf-8"))
            model = build_model(model_name)
            model.load_state_dict(torch.load(RUNS / name / "best.pth", map_location="cpu"))
            model.to(dev)
            res = {"name": name, "model": model_name, "mode": "rgb(실험 N)", "seed": seed}
            for key, rs in [("test", select(rows, "test", "direct"))] + [
                    (k[6:], [r for r in synth if r["split"] == k]) for k in SYN_KEYS]:
                dl = DataLoader(LeafDataset(rs, transform_for(cfg, False)), batch_size=64, num_workers=0)
                ys, ps, _, _ = predict(model, dl, dev)
                res[f"{key}_acc"] = report(ys, ps)["acc"]
            out.append(res)
    return out


def summarize(results, old):
    """방식별 시드 3개 평균±표준편차 표."""
    lines = ["| 모델 | 입력 | 검증 F1 | 평가 정확도 | " + " | ".join(SYN_KO[k] for k in SYN_KEYS) + " | 마스크 채널 가중치 |",
             "|---|---|---|---|" + "---|" * len(SYN_KEYS) + "---|"]
    keys = sorted({(r["model"], r["stage"], r["mode"]) for r in results},
                  key=lambda k: (k[0], k[1], MODES.index(k[2])))

    def ms(vals):
        return f"{np.mean(vals):.3f}±{np.std(vals):.3f}"

    for mdl, stage, mode in keys:
        rs = [r for r in results if (r["model"], r["stage"], r["mode"]) == (mdl, stage, mode)]
        mw = ms([r["mask_w"] for r in rs]) if mode == "rgbm" else "-"
        syn_cols = " | ".join(ms([r[f"{k[6:]}_acc"] for r in rs]) for k in SYN_KEYS)
        lines.append(f"| {mdl} {stage} | {MODE_KO[mode]} | {ms([r['val_f1'] for r in rs])} | "
                     f"{ms([r['test_acc'] for r in rs])} | {syn_cols} | {mw} |")
    for mdl in sorted({r["model"] for r in old}):
        rs = [r for r in old if r["model"] == mdl]
        syn_cols = " | ".join(ms([r[f"{k[6:]}_acc"] for r in rs]) for k in SYN_KEYS)
        lines.append(f"| {mdl} (실험 N, 첫 층 고정) | 원본 | - | {ms([r['test_acc'] for r in rs])} | {syn_cols} | - |")
    return "\n".join(lines)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = read_split("model1")
    with open(HERE / "splits" / "synth.csv", encoding="utf-8-sig") as f:
        synth = list(csv.DictReader(f))
    plan = []
    for seed in SEEDS:
        sfx = "" if seed == 42 else f"_s{seed}"
        for mode in MODES:
            plan.append((f"O_mobilenetv3s_feature_{mode}{sfx}", "mobilenet_v3_small", mode, "feature", seed, None))
            plan.append((f"O_effb0_feature_{mode}{sfx}", "efficientnet_b0", mode, "feature", seed, None))
            plan.append((f"O_effb0_finetune_{mode}{sfx}", "efficientnet_b0", mode, "finetune", seed,
                         f"O_effb0_feature_{mode}{sfx}"))
    if SMOKE:
        plan = [(n.replace("O_", "O_smoke_"), m, md, st, sd, i and i.replace("O_", "O_smoke_")) for n, m, md, st, sd, i in plan]
    results = []
    for p in tqdm(plan, desc="실험 O 전체", ncols=100, position=0):
        # 이미 끝난 실행(result.json 있음)은 다시 학습하지 않는다 (중간에 멈춰 다시 돌릴 때, 기록 중복 방지)
        done = RUNS / p[0] / "result.json"
        if done.exists() and not SMOKE:
            results.append(json.loads(done.read_text(encoding="utf-8")))
            continue
        results.append(run_one(*p, rows, synth))
    old = eval_old_runs(rows, synth, device())
    if SMOKE:
        print(summarize(results, old))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "실험O_마스크.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    table = summarize(results, old)
    (OUT / "실험O_요약.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
