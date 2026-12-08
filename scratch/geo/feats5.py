"""Кластеры объявлений по векторам текста и фото как ключи: доля кликов «таких же товаров» и интерес устройства к ним.

Объявление за два дня набирает мало меток, а одинаковых товаров в данных много. Кластер k-means по вектору собирает
их в один ключ. Кластеры строятся по векторам без меток; доли кликов считаются по меткам до начала блока, счётчики
показов — по строго более ранним минутам, как во всех остальных семействах.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA

import geo

K_TEXT, K_IMG = 2000, 1000
ALPHA = {"tc": 50, "ic": 50, "utc": 3, "uic": 3}


def clusters(a=None):
    """Номер кластера каждого объявления по тексту и по фото (строка = код объявления).

    Центры строятся только по объявлениям, показанным в train (минуты до 2880); остальные объявления относятся
    к ближайшему центру. Так в кластеры не попадает ничего из val и test."""
    path = geo.OUT / "clusters_train.npz"
    if path.exists():
        z = np.load(path)
        return z["tc"], z["ic"]
    seen = np.unique(a.i.values[a.t.values < 2880])
    out = []
    for file, k in (("text.npy", K_TEXT), ("img.npy", K_IMG)):
        E = np.load(geo.CACHE / file).astype(np.float32)
        E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-6)
        km = MiniBatchKMeans(n_clusters=k, batch_size=8192, n_init=1, max_iter=60, random_state=0).fit(E[seen])
        out.append(km.predict(E).astype(np.int32))
        geo.log(file, "кластеров", k, "объявлений train", len(seen), "из", len(E))
    np.savez(path, tc=out[0], ic=out[1])
    return out[0], out[1]


def content_pca(a, dims=16):
    """Главные компоненты вектора текста и фото кандидата: вход для нейросети."""
    path = geo.OUT / f"pca{dims}.parquet"
    if path.exists():
        return pd.read_parquet(path).set_index("rid")
    F = {}
    for name, file in (("txt", "text.npy"), ("img", "img.npy")):
        E = np.load(geo.CACHE / file).astype(np.float32)
        Z = PCA(dims, random_state=0).fit_transform(E)[a.i.values]
        for d in range(dims):
            F[f"e_{name}{d}"] = Z[:, d]
    out = pd.DataFrame(F, index=a.rid.values).astype("float32")
    out.index.name = "rid"
    out.reset_index().to_parquet(path, index=False)
    return out


def cluster_keys(D):
    if not hasattr(D, "_ck"):
        a = D.a
        tc, ic = clusters(a)
        t = a.t.values
        ctc, cic = tc[a.i.values], ic[a.i.values]
        D._ck = {"tc": geo.Key(ctc, t), "ic": geo.Key(cic, t),
                 "utc": geo.Key(geo.code(a.u.values, ctc), t), "uic": geo.Key(geo.code(a.u.values, cic), t)}
    return D._ck


def cluster_feats(D, blocks):
    """Доли кликов по кластерам (метки до начала блока) и прошлые показы устройству объявлений того же кластера."""
    a = D.a
    keys = cluster_keys(D)
    t_all = a.t.values
    ones = np.ones(len(a))
    parts = []
    for b0, b1, cut in geo.norm(blocks):
        path = geo.OUT / f"clu2_{geo.tag(b0, b1, cut)}.parquet"
        if path.exists():
            parts.append(pd.read_parquet(path).set_index("rid"))
            continue
        rows = np.flatnonzero((t_all >= b0) & (t_all < b1))
        t = t_all[rows]
        elig = a.y.notna().values & (t_all < cut) & (a.s_end.values < cut)
        nv = elig.astype(np.float64)
        yv = np.where(elig, a.y.fillna(0).values, 0.0)
        prior = yv.sum() / max(nv.sum(), 1)
        F = {}
        for nm, K in keys.items():
            n = K.wsum(K.cs(nv), 0, cut, rows)
            c = K.wsum(K.cs(yv), 0, cut, rows)
            F[f"k_{nm}_n"] = n
            F[f"k_{nm}_ctr"] = (c + prior * ALPHA[nm]) / (n + ALPHA[nm])
            c1 = K.cs(ones)
            F[f"k_{nm}_before"] = K.wsum(c1, 0, t, rows)                      # показы из строго более ранних минут
            if nm in ("utc", "uic"):
                F[f"k_{nm}_clk"] = c
                F[f"k_{nm}_dt_prev"] = t - K.last_t(K.last(ones), t, rows)
                F[f"k_{nm}_since_clk"] = t - K.last_t(K.last(yv > 0), cut, rows)
            else:
                F[f"k_{nm}_w60"] = K.wsum(c1, t - 60, t, rows)
        f = pd.DataFrame(F, index=a.rid.values[rows]).astype("float32")
        f.index.name = "rid"
        f.reset_index().to_parquet(path, index=False)
        parts.append(f)
    return pd.concat(parts)
