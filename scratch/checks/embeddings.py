"""Замер: сколько AUC добавляют эмбеддинги текста и фото к наборам B и C.

Три способа (близость кандидата к истории, сжатые эмбеддинги объявления, доля кликов соседей) и все вместе.
Запуск: python scratch/checks/embeddings.py (кеш стенда должен быть собран; для поиска соседей нужен torch).
"""
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch
from sklearn.decomposition import PCA
import lab

t0 = time.time()
def log(*a): print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)

N = lab.N_ITEMS
T = np.asarray(lab.text_emb(), dtype=np.float32); I = np.asarray(lab.img_emb(), dtype=np.float32)
T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
inorm = np.linalg.norm(I, axis=1, keepdims=True); I /= inorm + 1e-9
has_img = inorm[:, 0] > 0

allrows = lab.base(["u", "i", "t"])
b = allrows[(allrows.t >= 960) & (allrows.t < 3840)]          # блоки T1, T2, T3, V

# ---- 1. близость кандидата к истории пользователя (совпадение с самим собой исключено)
h = lab.hist()[["u", "h_i", "rank"]]
p = b.reset_index()[["rid", "u", "i"]].merge(h, on="u")
self_match = (p.i == p.h_i).values
ci, hi = p.i.values, p.h_i.values
ts = np.empty(len(p), np.float32); im = np.empty(len(p), np.float32)
for s in range(0, len(p), 200000):
    e = slice(s, s + 200000)
    ts[e] = np.einsum("ij,ij->i", T[ci[e]], T[hi[e]]); im[e] = np.einsum("ij,ij->i", I[ci[e]], I[hi[e]])
im[~(has_img[ci] & has_img[hi])] = np.nan
H0 = pd.DataFrame({"in_hist": pd.Series(self_match.astype("float32")).groupby(p.rid.values).max(),
                   "in_hist_rank": p["rank"].where(self_match).groupby(p.rid.values).min()}).reindex(b.index)
H0["in_hist"] = H0.in_hist.fillna(0)
q = p[~self_match].assign(ts=ts[~self_match], im=im[~self_match])
q["w"] = 1.0 / q["rank"]; q["tsw"] = q.ts * q.w; q["imw"] = q.im * q.w; q["wi"] = q.w.where(q.im.notna())
g = q.groupby("rid")
HE = pd.DataFrame({"hs_t_max": g.ts.max(), "hs_t_mean": g.ts.mean(), "hs_i_max": g.im.max(), "hs_i_mean": g.im.mean(),
                   "hs_t_w": g.tsw.sum() / g.w.sum(), "hs_i_w": g.imw.sum() / g.wi.sum()})
l3 = q[q["rank"] <= 3].groupby("rid"); HE["hs_t_last3"] = l3.ts.mean(); HE["hs_i_last3"] = l3.im.mean()
HE = HE.reindex(b.index)
log("близость к истории: пар", len(p), "строк с признаком", int(HE.hs_t_max.notna().sum()), "из", len(b))

# ---- 2. сжатые эмбеддинги объявления
pt = PCA(16, svd_solver="randomized", random_state=0).fit(T); pi = PCA(16, svd_solver="randomized", random_state=0).fit(I[has_img])
Z = np.hstack([pt.transform(T), pi.transform(I)]).astype(np.float32)
PC = pd.DataFrame(Z[b.i.values], index=b.index, columns=[f"pc_t{j}" for j in range(16)] + [f"pc_i{j}" for j in range(16)])
log("PCA: доля дисперсии текст", round(float(pt.explained_variance_ratio_.sum()), 3), "фото", round(float(pi.explained_variance_ratio_.sum()), 3))

# ---- 3. доля кликов соседей по эмбеддингу (сам товар исключён), соседи среди объявлений из строк
dev = "mps" if torch.backends.mps.is_available() else "cpu"
cand = np.unique(allrows.i.values); K = 20
def neighbours(E):
    Ec = torch.from_numpy(E[cand]).to(dev); idx = []; sim = []
    for s in range(0, len(cand), 2048):
        v, ix = torch.topk(torch.from_numpy(E[cand[s:s + 2048]]).to(dev) @ Ec.T, K + 1, dim=1)
        ix = ix.cpu().numpy(); v = v.cpu().numpy()
        own = np.arange(s, s + len(ix))[:, None]
        keep = ix != own                                   # убираем сам товар
        keep[np.arange(len(ix)), np.where(keep.all(1), K, 0)] &= ~keep.all(1)   # если себя не нашли, срезаем последнего
        order = np.argsort(~keep, axis=1, kind="stable")[:, :K]
        idx.append(np.take_along_axis(ix, order, 1)); sim.append(np.take_along_axis(v, order, 1))
    return cand[np.vstack(idx)], np.vstack(sim)
nb_t, sim_t = neighbours(T); nb_i, sim_i = neighbours(I)
pos = pd.Series(np.arange(len(cand)), index=cand)
log("соседи посчитаны на", dev, "; средняя близость 20 соседей: текст", round(float(sim_t.mean()), 3), "фото", round(float(sim_i[has_img[cand]].mean()), 3))

def knn_block(name):
    past = lab.labelled(name, ["i"]); rows = lab.rows(name, ["i"])
    clk = np.bincount(past.i.values, weights=past.clicked.values, minlength=N); n = np.bincount(past.i.values, minlength=N).astype(float)
    r = pos.reindex(rows.i.values).values.astype(int); out = {}
    for tag, nb, sm in (("t", nb_t, sim_t), ("i", nb_i, sim_i)):
        c = clk[nb[r]].sum(1); m = n[nb[r]].sum(1)
        out[f"knn_{tag}_ctr"] = (c + 0.095 * 20) / (m + 20); out[f"knn_{tag}_n"] = np.log1p(m); out[f"knn_{tag}_sim"] = sm[r].mean(1)
    d = pd.DataFrame(out, index=rows.index).astype("float32")
    d.loc[~has_img[rows.i.values], ["knn_i_ctr", "knn_i_n", "knn_i_sim"]] = np.nan
    return d
KNN = pd.concat([knn_block(x) for x in ("T1", "T2", "T3", "V")])
log("признаки готовы")

res = {}
for nm, df in [("история без эмбеддингов (кандидат уже в истории)", H0), ("близость к истории", HE), ("сжатые эмбеддинги объявления", PC), ("доля кликов соседей", KNN)]:
    res[nm] = lab.evaluate(df, folds=("V",), sets=("B", "C"), seeds=(0, 1), label=nm)
ALL = pd.concat([HE, PC, KNN.reindex(b.index)], axis=1)
res["все эмбеддинги"] = lab.evaluate(ALL, folds=("V", "T3"), sets=("B", "C"), seeds=(0, 1), label="все эмбеддинги")

# срезы на val, набор B, сид 0
Xtr, ytr, Xte, yte = lab.load_xy("V", "B", ALL)
pnew, _ = lab.fit_predict(Xtr, ytr, Xte, seed=0); pold = lab.base_pred("V", "B").reindex(Xte.index).values
for nm, m in [("есть история", (Xte.history_count > 0).values), ("нет истории", (Xte.history_count == 0).values),
              ("холодное объявление", (Xte.item_n_ph == 0).values), ("объявление с прошлым", (Xte.item_n_ph > 0).values)]:
    print(f"срез {nm:22s} доля {m.mean():.3f}: B {lab.auc(yte[m], pold[m]):.4f} -> {lab.auc(yte[m], pnew[m]):.4f} ({lab.auc(yte[m], pnew[m]) - lab.auc(yte[m], pold[m]):+.4f})")
log("всё")
