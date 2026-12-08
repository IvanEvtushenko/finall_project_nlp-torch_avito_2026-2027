"""Аддитивные модели по корзинам: наивный Байес (сумма сглаженных лог-шансов по корзинам) и GAM (логистическая
регрессия на one-hot корзин всех колонок, кусочно-постоянные функции, обучение совместное).

Корзины: числа — квантили train (до 32 корзин) + корзина пропуска; категории — значения с частотой >= 50 в train,
редкие в одну корзину, пропуск отдельно. Всё считается только по строкам train.
Сначала обучение на train до минуты 2400 и AUC на хвосте train (блок [2400, 2880)), затем на всём train -> окна.
Запуск (процессор): OMP_NUM_THREADS=3 python scratch/div/local/gam.py
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

torch.set_num_threads(3)
D = Path(__file__).resolve().parent
C = D / "cache"
N4 = 729270
import os
V2 = os.environ.get("GAM_V2") == "1"       # v2: 64 корзины, категории от 20 строк, пары 12 главных признаков LightGBM
NB = 64 if V2 else 32
MINC = 20 if V2 else 50
NPAIR, NBP = (12, 8) if V2 else (0, 8)
SUF = "2" if V2 else ""
t0 = time.time()
feats = (C / "feats.txt").read_text().split("\n")
ytr = np.load(C / "y_train.npy").astype(np.float32)
X = {s: np.load(C / f"X_{s}.npy", mmap_mode="r") for s in ("train", "V8", "V", "TEST")}


def binize(fit_rows):
    """Индексы корзин [n, p] для всех наборов; корзины по строкам train fit_rows."""
    idx = {s: np.zeros((len(x), len(feats)), np.int32) for s, x in X.items()}
    off = 0
    for j, c in enumerate(feats):
        col = {s: np.asarray(x[:, j], np.float64) for s, x in X.items()}
        f = col["train"][fit_rows]
        f = f[~np.isnan(f)]
        if c.endswith("_code"):
            v, n = np.unique(f, return_counts=True)
            keep = v[n >= MINC]
            for s, z in col.items():
                if len(keep):
                    i = np.clip(np.searchsorted(keep, z), 0, len(keep) - 1)
                    b = np.where(keep[i] == z, i + 2, 1)
                else:
                    b = np.ones(len(z), np.int64)
                idx[s][:, j] = off + np.where(np.isnan(z), 0, b)
            off += len(keep) + 2
        else:
            e = np.unique(np.quantile(f, np.linspace(0, 1, NB + 1)[1:-1])) if len(f) else np.array([])
            for s, z in col.items():
                b = np.searchsorted(e, z, side="right") + 1
                idx[s][:, j] = off + np.where(np.isnan(z), 0, b)
            off += len(e) + 2
    if NPAIR:                                   # пары: грубые корзины (NBP квантилей + пропуск), все пары top-NPAIR
        import lightgbm as lgb
        m = lgb.Booster(model_file=str(D.parents[2] / "data/strict/stages/lgb/25025d1d5341/models/seed0.txt"))
        g = m.feature_importance("gain")
        top = [j for j in np.argsort(-g) if not feats[j].endswith("_code")][:NPAIR]
        cb = {}
        for j in top:
            f = np.asarray(X["train"][:, j], np.float64)[fit_rows]
            e = np.unique(np.quantile(f[~np.isnan(f)], np.linspace(0, 1, NBP + 1)[1:-1]))
            cb[j] = {s: np.where(np.isnan(z := np.asarray(x[:, j], np.float64)), 0, np.searchsorted(e, z, side="right") + 1)
                     for s, x in X.items()}
        extra = {s: [] for s in X}
        for a_ in range(len(top)):
            for b_ in range(a_ + 1, len(top)):
                for s in X:
                    extra[s].append(off + cb[top[a_]][s] * (NBP + 2) + cb[top[b_]][s])
                off += (NBP + 2) ** 2
        idx = {s: np.concatenate([idx[s], np.stack(extra[s], 1).astype(np.int32)], 1) for s in X}
    return idx, off


def nb_score(tr_idx, y, n_bins, others, a=100.0):
    p0 = y.mean()
    pos = np.bincount(tr_idx.ravel(), weights=np.repeat(y, tr_idx.shape[1]), minlength=n_bins)
    cnt = np.bincount(tr_idx.ravel(), minlength=n_bins)
    lo = np.log((pos + a * p0) / (cnt - pos + a * (1 - p0))) - np.log(p0 / (1 - p0))
    return [lo[o].sum(1) for o in others]


def fit_gam(tr_idx, y, n_bins, others, seed, epochs=3, wd=1e-6, lr=0.05, bs=8192):
    torch.manual_seed(seed)
    w = torch.zeros(n_bins, requires_grad=True)
    b = torch.tensor([np.log(y.mean() / (1 - y.mean()))], dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=lr)
    T = torch.from_numpy(tr_idx.astype(np.int64))
    Y = torch.from_numpy(y)
    n = len(Y)
    steps = epochs * ((n + bs - 1) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    lf = torch.nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            r = perm[i:i + bs]
            z = w[T[r]].sum(1) + b
            loss = lf(z, Y[r]) + wd * (w ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
    with torch.no_grad():
        return [(w[torch.from_numpy(o.astype(np.int64))].sum(1) + b).numpy() for o in others]


# 1) выбор на хвосте train
idx, nb = binize(np.arange(N4))
tri, tai = idx["train"][:N4], idx["train"][N4:]
yt = ytr[N4:]
print("корзин", nb, round(time.time() - t0), "с", flush=True)
print("NB хвост AUC", round(roc_auc_score(yt, nb_score(tri, ytr[:N4], nb, [tai])[0]), 5), flush=True)
for wd in (1e-7, 1e-6):
    z = fit_gam(tri, ytr[:N4], nb, [tai], 0, wd=wd)[0]
    print(f"GAM wd={wd} хвост AUC", round(roc_auc_score(yt, z), 5), round(time.time() - t0), "с", flush=True)

# 2) всё train -> окна (корзины заново по всему train)
idx, nb = binize(np.arange(len(ytr)))
ev = [idx[s] for s in ("V8", "V", "TEST")]
meta = {s: pd.read_parquet(C / f"meta_{s}.parquet") for s in ("V8", "V", "TEST")}
nbs = nb_score(idx["train"], ytr, nb, ev)
od = D / f"nb{SUF}"
od.mkdir(exist_ok=True)
for s, p in zip(("V8", "V", "TEST"), nbs):
    meta[s].assign(p=p.astype(np.float32)).to_parquet(od / f"pred_{s}.parquet", index=False)
WD = float(__import__("os").environ.get("GAM_WD", "1e-6"))
outs = [fit_gam(idx["train"], ytr, nb, ev, s, wd=WD) for s in (0, 1, 2)]
od = D / f"gam{SUF}"
od.mkdir(exist_ok=True)
for k, s in enumerate(("V8", "V", "TEST")):
    p = 1 / (1 + np.exp(-np.mean([o[k] for o in outs], 0)))
    meta[s].assign(p=p.astype(np.float32)).to_parquet(od / f"pred_{s}.parquet", index=False)
print("готово", round(time.time() - t0), "с", flush=True)
