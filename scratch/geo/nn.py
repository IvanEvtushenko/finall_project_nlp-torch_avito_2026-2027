"""Табличная сеть на готовых матрицах mat_<тег>_*: прогноз клика для смеси с бустингом.

Запуск: python scratch/geo/nn.py <тег> [search варианты,через,запятую]
Без search: конфигурация FINAL на V, T3, TEST, среднее сидов SEEDS -> out/pred_<тег>_nn_{V,T3,TEST}.parquet.
С search: варианты VARIANTS на V и T3, AUC по эпохам -> out/nn_<тег>_search.json (TEST не трогается).

Вход: число тремя каналами (signed log1p со стандартизацией, эмпирический ранг, флаг пропуска),
колонки *_code — категории с эмбеддингами. Все преобразования оцениваются только по обучающим строкам фолда.
Число эпох фиксировано, ранней остановки по меткам проверки нет.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from torch import nn
from sklearn.metrics import roc_auc_score

torch.set_num_threads(3)
pa.set_cpu_count(3)
torch.backends.cuda.matmul.allow_tf32 = True
OUT = Path(os.environ.get("GEO_OUT", Path(__file__).resolve().parent / "out"))   # как в geo.py
DEV = "cuda"
T0 = time.time()

MIN_CNT = 20                  # категория реже этого в обучении -> общий код «редкое»
BATCH = 4096
SEEDS = (0, 1, 2, 3, 4, 5, 6, 7)
# a: MLP; b: + два cross-слоя DCN-V2; c: регуляризация
BASE = dict(emb=6, width=256, depth=2, cross=0, drop=0.1, wd=1e-5, lr=2e-3, epochs=3)
VARIANTS = {f"a{e}": dict(BASE, epochs=e) for e in (2, 3, 4, 6, 8)}
VARIANTS.update({f"b{e}": dict(BASE, cross=2, epochs=e) for e in (3, 4, 6, 8)})
VARIANTS.update({f"c{e}": dict(BASE, cross=2, drop=0.3, wd=0.05, epochs=e) for e in (4, 6, 8)})
VARIANTS.update({f"d{e}": dict(BASE, cross=2, rank=16, epochs=e) for e in (3, 4, 6)})          # cross низкого ранга
VARIANTS.update({f"r{e}": dict(BASE, drop=0.3, wd=0.05, epochs=e) for e in (4, 6)})            # MLP с регуляризацией
VARIANTS.update({"w4": dict(BASE, width=512, epochs=4), "n4": dict(BASE, width=128, epochs=4)})
VARIANTS.update({f"e{e}": dict(VARIANTS["d4"], drop=0.3, wd=0.05, epochs=e) for e in (4, 6)})  # cross + регуляризация
VARIANTS["k4"] = dict(VARIANTS["d4"], rank=32)
# под вдвое больший train (вариант «весь train»): шире, длиннее, крупнее эмбеддинги
VARIANTS.update({"dw4": dict(VARIANTS["d4"], width=512), "dw6": dict(VARIANTS["d4"], width=512, epochs=6),
                 "de4": dict(VARIANTS["d4"], emb=10), "d5": dict(VARIANTS["d4"], epochs=5),
                 "dd4": dict(VARIANTS["d4"], depth=3), "k6": dict(VARIANTS["d4"], rank=32, epochs=6)})
FOLDS = os.environ.get("GEO_FOLDS", "V,V8,TEST").split(",")
FINAL = "d4"                  # MLP + два cross-слоя ранга 16, 4 эпохи: лучший на V и T3


def log(*args):
    print(f"[{time.time() - T0:6.1f}s]", *args, flush=True)


def load(tag, fold):
    """Тензоры фолда на GPU: числа (float16, 3 канала), коды категорий (int64), метки."""
    tr = pd.read_parquet(OUT / f"mat_{tag}_{fold}_train.parquet")
    ev = pd.read_parquet(OUT / f"mat_{tag}_{fold}_eval.parquet")
    feats = [c for c in tr.columns if c != "y"]
    cats = [c for c in feats if c.endswith("_code")]
    nums = [c for c in feats if c not in cats]
    D = dict(cats=cats, nums=nums, meta=ev[["rid", "row_id"]].copy(), y_ev=ev["y"].to_numpy(np.float64))
    # числа: каналы считаются на GPU по столбцу, статистики только по train
    A = [torch.from_numpy(d[nums].to_numpy(np.float32)).to(DEV) for d in (tr, ev)]
    X = [torch.zeros((a.shape[0], 3 * len(nums)), dtype=torch.float16, device=DEV) for a in A]
    for j in range(len(nums)):
        col = [a[:, j] for a in A]
        v = col[0][~torch.isnan(col[0])]
        if v.numel() == 0:
            mu, sd, srt = 0.0, 1.0, None
        else:
            s = torch.sign(v) * torch.log1p(v.abs())
            mu, sd = s.mean(), s.std().clamp_min(1e-6) if v.numel() > 1 else 1.0
            srt = torch.sort(v).values
        for x, out in zip(col, X):
            m = torch.isnan(x)
            val = ((torch.sign(x) * torch.log1p(x.abs()) - mu) / sd).clamp(-5, 5)
            if srt is None:
                rnk = torch.zeros_like(x)
            else:
                xs = torch.where(m, torch.zeros_like(x), x)
                lo, hi = torch.searchsorted(srt, xs), torch.searchsorted(srt, xs, right=True)
                rnk = (lo + hi).float() / srt.numel() - 1.0       # [-1, 1], ничьи по середине
            out[:, 3 * j] = torch.where(m, 0.0, val).half()
            out[:, 3 * j + 1] = torch.where(m, 0.0, rnk).half()
            out[:, 3 * j + 2] = m.half()
    del A
    # категории: 0 = пропуск, 1 = редкое или новое, 2.. = частые в train
    C, cards = [np.zeros((len(d), len(cats)), np.int64) for d in (tr, ev)], []
    for j, c in enumerate(cats):
        x = tr[c].to_numpy(np.float64)
        vals, cnt = np.unique(x[~np.isnan(x)], return_counts=True)
        keep = vals[cnt >= MIN_CNT]
        cards.append(len(keep) + 2)
        for d, Cd in zip((tr, ev), C):
            z = d[c].to_numpy(np.float64)
            if len(keep):
                i = np.clip(np.searchsorted(keep, z), 0, len(keep) - 1)
                code = np.where(keep[i] == z, i + 2, 1)
            else:
                code = np.ones(len(z), np.int64)
            Cd[:, j] = np.where(np.isnan(z), 0, code)
    D.update(x_tr=X[0], x_ev=X[1], c_tr=torch.from_numpy(C[0]).to(DEV), c_ev=torch.from_numpy(C[1]).to(DEV),
             y_tr=torch.from_numpy(tr["y"].to_numpy(np.float32)).to(DEV), cards=cards)
    log(fold, "train", tuple(X[0].shape), "eval", tuple(X[1].shape), "чисел", len(nums), "категорий", len(cats),
        "размеры словарей", cards)
    return D


class Net(nn.Module):
    def __init__(self, p, cards, emb, width, depth, cross, drop, rank=0, **_):
        super().__init__()
        self.embs = nn.ModuleList(nn.Embedding(k, min(emb, k)) for k in cards)
        d = p + sum(min(emb, k) for k in cards)
        # DCN-V2: x0 * (W x + b) + x; при rank > 0 матрица W низкого ранга U V^T
        lin = lambda: nn.Sequential(nn.Linear(d, rank, bias=False), nn.Linear(rank, d)) if rank else nn.Linear(d, d)
        self.cross = nn.ModuleList(lin() for _ in range(cross))
        for m in self.cross.modules():
            if isinstance(m, nn.Linear) and m.bias is not None:      # выход слоя мал на старте
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)
        layers, h = [], d
        for i in range(depth):
            w = max(width >> i, 32)
            layers += [nn.Linear(h, w), nn.SiLU(), nn.Dropout(drop)]
            h = w
        self.mlp = nn.Sequential(*layers, nn.Linear(h, 1))

    def forward(self, x, c):
        x0 = torch.cat([x] + [e(c[:, j]) for j, e in enumerate(self.embs)], 1)
        x = x0
        for cr in self.cross:
            x = x0 * cr(x) + x
        return self.mlp(x).squeeze(1)


@torch.no_grad()
def predict(net, x, c):
    net.eval()
    out = [torch.sigmoid(net(x[i:i + 65536].float(), c[i:i + 65536]).float()) for i in range(0, len(x), 65536)]
    return torch.cat(out).cpu().numpy().astype(np.float32)


def train(D, cfg, seed):
    """Обучить одну сеть; вернуть прогноз на eval и AUC по эпохам (если есть метки)."""
    torch.manual_seed(seed)
    net = Net(D["x_tr"].shape[1], D["cards"], **cfg).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    n, E = len(D["y_tr"]), cfg["epochs"]
    steps = math.ceil(n / BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps * E, pct_start=0.1)
    lossf = nn.BCEWithLogitsLoss()
    has_y = not np.isnan(D["y_ev"]).any()
    curve = []
    for ep in range(E):
        net.train()
        perm = torch.randperm(n, device=DEV)
        for i in range(steps):
            b = perm[i * BATCH:(i + 1) * BATCH]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = net(D["x_tr"][b].float(), D["c_tr"][b])
            loss = lossf(z.float(), D["y_tr"][b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        if has_y:
            p = predict(net, D["x_ev"], D["c_ev"])
            curve.append(round(float(roc_auc_score(D["y_ev"], p)), 5))
    return predict(net, D["x_ev"], D["c_ev"]), curve


def main():
    tag = sys.argv[1]
    search = len(sys.argv) > 2 and sys.argv[2] == "search"
    if search:
        names = sys.argv[3].split(",") if len(sys.argv) > 3 else list(VARIANTS)
        seeds = SEEDS[:int(sys.argv[4])] if len(sys.argv) > 4 else SEEDS[:1]
        path = OUT / f"nn_{tag}_search.json"
        res = json.loads(path.read_text()) if path.exists() else {}
        for fold in [f for f in FOLDS if f != "TEST"]:
            D = load(tag, fold)
            for name in names:
                ps = []
                for s in seeds:
                    t = time.time()
                    p, curve = train(D, VARIANTS[name], s)
                    ps.append(p)
                    sec = round(time.time() - t, 1)
                    res[f"{name}/{fold}/s{s}"] = dict(curve=curve, sec=sec)
                    log(name, fold, "сид", s, "AUC по эпохам", curve, f"{sec}s")
                if len(ps) > 1:
                    one = round(float(np.mean([res[f"{name}/{fold}/s{s}"]["curve"][-1] for s in seeds])), 5)
                    a = round(float(roc_auc_score(D["y_ev"], np.mean(ps, 0))), 5)
                    res[f"{name}/{fold}/mean{len(ps)}"] = dict(one_seed=one, seeds_avg=a)
                    log(name, fold, f"AUC одного сида в среднем {one}, AUC среднего {len(ps)} сидов {a}")
                path.write_text(json.dumps(res, indent=1))
            del D
            torch.cuda.empty_cache()
        return
    cfg = VARIANTS[FINAL]
    log("итоговая конфигурация", FINAL, cfg, "сиды", SEEDS)
    for fold in FOLDS:
        D = load(tag, fold)
        ps = []
        for s in SEEDS:
            t = time.time()
            p, curve = train(D, cfg, s)
            ps.append(p)
            log(fold, "сид", s, "AUC по эпохам", curve, f"{time.time() - t:.1f}s")
        p = np.mean(ps, 0).astype(np.float32)
        if not np.isnan(D["y_ev"]).any():
            log(fold, "AUC среднего", len(ps), "сидов", round(float(roc_auc_score(D["y_ev"], p)), 5))
        out = D["meta"].assign(p=p)
        out.to_parquet(OUT / f"pred_{tag}_nn_{fold}.parquet", index=False)
        log("сохранено", OUT / f"pred_{tag}_nn_{fold}.parquet", out.shape)
        del D
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
