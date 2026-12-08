"""Соседи внутри того же объявления: из строк train с тем же объявлением (пул с той же границей, что в knn.py)
берутся m ближайших в пространстве предпоследнего слоя сети, их средняя метка сжимается к прогнозу общего kNN.
Это оценка «объявление × контекст», которой у деревьев нет в явном виде (у них доля кликов объявления в целом).

Порядок строк mat_train восстановлен в cache/rid_train.npy (блоки по порядку, rid по возрастанию, без сессий,
начатых до границы блока; совпадение колонок price, hour, history_count, seller_reviews — 100 %).
Варианты: all20 — все строки объявления, сжатие a=20 (доля кликов объявления без контекста, для сравнения);
t{m}a{a} — m ближайших, сжатие a.
Запуск: scratch/div/gpu.sh python scratch/div/local/iknn.py emb0
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

torch.set_num_threads(3)
C = Path(__file__).resolve().parent / "cache"
ROOT = Path(__file__).resolve().parents[3]
SP = sys.argv[1]
N4 = 729270
VARS = ["all20", "t20a10", "t50a10", "t100a20", "t20a30"]
dev = "cuda"
t0 = time.time()
item = pd.read_parquet(ROOT / "data/strict/cache/base.parquet", columns=["i"]).i.values
rid_tr = np.load(C / "rid_train.npy")
i_tr = item[rid_tr]
ytr = np.load(C / "y_train.npy").astype(np.float32)
E_tr = np.load(C / f"{SP}_train.npy").astype(np.float32)
mu = E_tr.mean(0, keepdims=True)
sd = float(E_tr.std())
prep = lambda a: torch.from_numpy(((a.astype(np.float32) - mu) / sd)).to(dev)
G_tr = prep(E_tr)
Y_tr = torch.from_numpy(ytr).to(dev)


@torch.no_grad()
def run(q_rows_E, q_item, prior, pool_n):
    """q_rows_E — тензор запросов; pool — первые pool_n строк train."""
    pi = i_tr[:pool_n]
    order = np.argsort(pi, kind="stable")
    ps = pi[order]
    uniq, start = np.unique(ps, return_index=True)
    end = np.r_[start[1:], len(ps)]
    seg = {int(u): (int(s), int(e)) for u, s, e in zip(uniq, start, end)}
    order_t = torch.from_numpy(order).to(dev)
    out = np.tile(prior[:, None], (1, len(VARS))).astype(np.float32)
    qo = np.argsort(q_item, kind="stable")
    qu, qs = np.unique(q_item[qo], return_index=True)
    qe = np.r_[qs[1:], len(qo)]
    for u, s, e in zip(qu, qs, qe):
        if int(u) not in seg:
            continue
        a, b = seg[int(u)]
        pidx = order_t[a:b]
        P, yp = G_tr[pidx], Y_tr[pidx]
        qidx = qo[s:e]
        pr = torch.from_numpy(prior[qidx]).to(dev)
        n = b - a
        for c0 in range(0, len(qidx), 2048):
            qi = qidx[c0:c0 + 2048]
            Q = q_rows_E[torch.from_numpy(qi).to(dev)]
            p_ = pr[c0:c0 + 2048]
            cols = [(yp.sum() + 20 * p_) / (n + 20)]
            d = torch.cdist(Q, P)
            for m, sh in ((20, 10), (50, 10), (100, 20), (20, 30)):
                k = min(m, n)
                ix = torch.topk(d, k, dim=1, largest=False).indices
                cols.append((yp[ix].sum(1) + sh * p_) / (k + sh))
            out[qi] = torch.stack([c.expand(len(qi)) if c.dim() == 0 else c for c in cols], 1).cpu().numpy()
    return out


KCOL = 5  # u1000 в выходе knn.py
prior = np.load(C / f"knn_{SP}_tail.npy")[:, KCOL]
res = run(G_tr[N4:], i_tr[N4:], prior, N4)
yt = ytr[N4:]
print(SP, "хвост: общий kNN u1000", round(roc_auc_score(yt, prior), 5), "| внутри объявления:",
      {v: round(roc_auc_score(yt, res[:, j]), 5) for j, v in enumerate(VARS)}, round(time.time() - t0), "с", flush=True)
np.save(C / f"iknn_{SP}_tail.npy", res)
for w, pool_n in (("V8", N4), ("V", len(ytr)), ("TEST", len(ytr))):
    rid = pd.read_parquet(C / f"meta_{w}.parquet").rid.values
    prior = np.load(C / f"knn_{SP}_{w}.npy")[:, KCOL]
    res = run(prep(np.load(C / f"{SP}_{w}.npy")), item[rid], prior, pool_n)
    np.save(C / f"iknn_{SP}_{w}.npy", res)
    print(SP, w, round(time.time() - t0), "с", flush=True)
