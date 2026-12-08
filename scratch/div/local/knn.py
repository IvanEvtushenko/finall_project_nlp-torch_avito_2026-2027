"""kNN по меткам train на карте: для каждой строки-запроса k ближайших строк train (евклидово расстояние) и
средняя метка соседей. Простой kNN без надстройки, метки только из train.

Память соседей (пул) по окнам — с той же границей меток, что у признаков матриц:
  tail (хвост train, блок [2400, 2880), для выбора k) — пул: строки train до минуты 2400 (первые 729 270 строк);
  V8 (окно с отступом, метки в признаках до 2400)    — пул: строки train до минуты 2400;
  V, TEST (метки в признаках до 2880)                — пул: весь train.
Варианты прогноза из одного поиска: среднее по k ∈ K и гауссово ядро с шириной по расстоянию до 50-го и 200-го соседа.
Запуск: scratch/div/gpu.sh python scratch/div/local/knn.py <пространство, например emb0>
Пишет cache/knn_<пространство>_<набор>.npy (n × число вариантов, float32) и печатает AUC вариантов на хвосте train.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

torch.set_num_threads(3)
C = Path(__file__).resolve().parent / "cache"
SP = sys.argv[1]
N4 = 729270                       # строки train до минуты 2400 (границы блоков сверены по колонке hour)
K = [20, 50, 100, 200, 500, 1000]
KMAX = 1000
VARS = [f"u{k}" for k in K] + ["g50", "g200"]
dev = "cuda"
t0 = time.time()

ytr = np.load(C / "y_train.npy").astype(np.float32)
Xtr = np.load(C / f"{SP}_train.npy").astype(np.float32)
y_lab = ytr
RESID = __import__("os").environ.get("RESID") == "1"
if RESID:   # цель соседей — остаток сети этого сида на строках train: y - p_nn (p_nn из последнего слоя поверх SP)
    ck = torch.load(Path(__file__).resolve().parents[3] / f"data/strict/stages/nn/9bb6208b0a88/models/seed{SP[3:]}.pt",
                    map_location="cpu")
    w, b = ck["state"]["mlp.6.weight"].float().numpy()[0], float(ck["state"]["mlp.6.bias"])
    ytr = (ytr - 1 / (1 + np.exp(-(Xtr @ w + b)))).astype(np.float32)
    print("остаток сети: среднее", round(float(ytr.mean()), 5), flush=True)
    SP_OUT = SP + "r"
else:
    SP_OUT = SP
mu = Xtr.mean(0, keepdims=True)                  # центр только по train
sd = float(Xtr.std()) or 1.0
prep = lambda a: torch.from_numpy(((a.astype(np.float32) - mu) / sd).astype(np.float16)).to(dev)
P_all = prep(Xtr)
y_all = torch.from_numpy(ytr).to(dev)
p0 = float(ytr.mean())


@torch.no_grad()
def search(Q, P, yp, B=256):
    pn = (P.float() ** 2).sum(1)
    out = torch.empty((len(Q), len(VARS)), dtype=torch.float32)
    for i in range(0, len(Q), B):
        q = Q[i:i + B]
        d = pn[None, :] - 2 * (q @ P.T).float()          # |q|^2 одинаков по строке, для порядка не нужен
        dv, ix = torch.topk(d, KMAX, dim=1, largest=False, sorted=True)
        dv = (dv + (q.float() ** 2).sum(1, keepdim=True)).clamp_min(0)
        yl = yp[ix]
        cs = yl.cumsum(1)
        cols = [cs[:, k - 1] / k for k in K]
        for m in (50, 200):
            h2 = dv[:, m - 1:m].clamp_min(1e-6)
            w = torch.exp(-dv / h2)
            cols.append(((w * yl).sum(1) + 5 * p0) / (w.sum(1) + 5))
        out[i:i + B] = torch.stack(cols, 1).cpu()
    return out.numpy()


# хвост train: выбор k, пул — первые четыре блока
res = search(P_all[N4:], P_all[:N4], y_all[:N4])
yt = y_lab[N4:]
print(SP, "хвост train, AUC вариантов:", {v: round(roc_auc_score(yt, res[:, j]), 5) for j, v in enumerate(VARS)},
      round(time.time() - t0), "с", flush=True)
np.save(C / f"knn_{SP_OUT}_tail.npy", res)
for w, (P, yp) in {"V8": (P_all[:N4], y_all[:N4]), "V": (P_all, y_all), "TEST": (P_all, y_all)}.items():
    Q = prep(np.load(C / f"{SP}_{w}.npy"))
    np.save(C / f"knn_{SP_OUT}_{w}.npy", search(Q, P, yp))
    del Q
    print(SP, w, round(time.time() - t0), "с", flush=True)
