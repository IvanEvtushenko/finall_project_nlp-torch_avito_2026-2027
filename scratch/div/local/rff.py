"""Ядерная логистическая регрессия на случайных признаках Фурье (гауссово ядро) поверх пространства kNN.

z(x) = sqrt(2/D) cos(W x + b), W ~ N(0, 1/h^2), h — медиана попарных расстояний по 2000 строкам train;
поверх z — логистическая регрессия (AdamW, фиксировано EPOCHS эпох, без ранней остановки).
Сначала обучение на train до минуты 2400 и AUC на хвосте train, затем на всём train, сиды 0..2 (разные W, b) -> окна.
Запуск: scratch/div/gpu.sh python scratch/div/local/rff.py lgb40 <папка>
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

torch.set_num_threads(3)
D_ = Path(__file__).resolve().parent
C = D_ / "cache"
SP, OUTN = sys.argv[1], sys.argv[2]
N4 = 729270
NF, EPOCHS, BS, LR, WD = 4096, 3, 4096, 3e-3, 1e-4
dev = __import__("os").environ.get("DEV", "cuda")
t0 = time.time()
ytr = np.load(C / "y_train.npy").astype(np.float32)
Xtr = np.load(C / f"{SP}_train.npy").astype(np.float32)
mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6   # стандартизация только по train
prep = lambda a: torch.from_numpy((a.astype(np.float32) - mu) / sd).to(dev)
Xall = prep(Xtr)
Yall = torch.from_numpy(ytr).to(dev)
g = torch.Generator(device="cpu").manual_seed(123)
s = Xall[torch.randperm(len(Xall), generator=g)[:2000].to(dev)]
h = float(torch.cdist(s, s).median())


def fit(X, Y, seed, evals):
    torch.manual_seed(seed)
    W = torch.randn(X.shape[1], NF, device=dev) / h
    b = torch.rand(NF, device=dev) * 2 * math.pi
    feat = lambda x: torch.cos(x @ W + b) * math.sqrt(2 / NF)
    lin = torch.nn.Linear(NF, 1).to(dev)
    torch.nn.init.zeros_(lin.weight)
    lin.bias.data.fill_(math.log(float(Y.mean()) / (1 - float(Y.mean()))))
    opt = torch.optim.AdamW(lin.parameters(), lr=LR, weight_decay=WD)
    n = len(Y)
    steps = EPOCHS * math.ceil(n / BS)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1)
    lf = torch.nn.BCEWithLogitsLoss()
    for _ in range(EPOCHS):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, BS):
            r = perm[i:i + BS]
            loss = lf(lin(feat(X[r])).squeeze(1), Y[r])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
    with torch.no_grad():
        return [torch.cat([lin(feat(e[i:i + 65536])).squeeze(1) for i in range(0, len(e), 65536)]).cpu().numpy()
                for e in evals]


z = fit(Xall[:N4], Yall[:N4], 0, [Xall[N4:]])[0]
print(SP, f"h={h:.3f}", "RFF хвост train AUC", round(roc_auc_score(ytr[N4:], z), 5), round(time.time() - t0), "с", flush=True)
W8 = ("V8", "V", "TEST")
ev = [prep(np.load(C / f"{SP}_{w}.npy")) for w in W8]
outs = [fit(Xall, Yall, s_, ev) for s_ in (0, 1, 2)]
od = D_ / OUTN
od.mkdir(exist_ok=True)
for k, w in enumerate(W8):
    p = np.mean([1 / (1 + np.exp(-o[k])) for o in outs], 0)
    pd.read_parquet(C / f"meta_{w}.parquet").assign(p=p.astype(np.float32)).to_parquet(od / f"pred_{w}.parquet", index=False)
print("готово", round(time.time() - t0), "с", flush=True)
