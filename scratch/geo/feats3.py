"""Третья очередь признаков: граф совместных просмотров объявлений по выданным историям устройств.

graph_feats считается для блока [b0, b1):
  - граф строится только по историям устройств, чья первая минута в ленте < b0;
  - история самого устройства строки известна всегда (по ней ищем связи кандидата);
  - в связях «история устройства -> кандидат» вклад самого устройства в граф вычитается;
  - метки соседей берутся как в geo.label_feats: y известна, t < b0, сессия закончилась до b0.
Показы ленты здесь не используются.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

import geo

HALF = 48.0     # полураспад веса давности просмотра, часы
ALPHA = 20.0    # сглаживание доли кликов соседей (как у ключа i в geo.LAB)
PERS = ("g_sum", "g_max", "g_nnz", "g_mean", "g_wsum", "g_wmax", "g_psum")
ITEM = ("g_pop", "g_pop_share", "g_nb", "g_nb_n", "g_nb_ctr", "g_nb_lift")


def graph_base(D):
    """Пары (устройство, объявление) истории без повторов и первая минута устройства в ленте."""
    if hasattr(D, "_gb"):
        return D._gb
    a = D.a
    H = pd.read_parquet(geo.CACHE / "hist.parquet", columns=["u", "h_i", "hours"])
    P = H.groupby(["u", "h_i"], sort=True).hours.min().reset_index()      # отсортировано по u
    NU = int(max(a.u.max(), P.u.max())) + 1
    NI = int(max(a.i.max(), P.h_i.max())) + 1
    fmin = np.full(NU, np.iinfo(np.int32).max, dtype=np.int64)
    g = a.groupby("u").t.min()
    fmin[g.index.values] = g.values
    pu, ph = P.u.values.astype(np.int64), P.h_i.values.astype(np.int64)
    ptr = np.concatenate([[0], np.cumsum(np.bincount(pu, minlength=NU))])
    w = 0.5 ** (P.hours.values / HALF)
    D._gb = dict(pu=pu, ph=ph, w=w, ptr=ptr, fmin=fmin, NU=NU, NI=NI)
    return D._gb


def block_graph(gb, b0):
    """Счётчики совместных просмотров C = MᵀM по устройствам с первой минутой < b0."""
    keep = gb["fmin"][gb["pu"]] < b0
    M = sp.csr_matrix((np.ones(keep.sum(), dtype=np.float64), (gb["pu"][keep], gb["ph"][keep])),
                      shape=(gb["NU"], gb["NI"]))
    C = (M.T @ M).tocsr()
    C.sort_indices()
    deg = C.diagonal()
    ndev = int(np.unique(gb["pu"][keep]).size)
    return C, deg, ndev


def lookup(C, NI, r, c):
    """Значения C[r, c] для массивов пар (0, если связи нет)."""
    rows = np.repeat(np.arange(C.shape[0], dtype=np.int64), np.diff(C.indptr))
    keys = rows * NI + C.indices.astype(np.int64)
    q = r * NI + c
    pos = np.minimum(np.searchsorted(keys, q), len(keys) - 1)
    return np.where(keys[pos] == q, C.data[pos], 0.0)


def one_block(D, gb, b0, b1, cut=None, pool=None):
    cut = b0 if cut is None else cut
    a = D.a
    NI = gb["NI"]
    t_all = a.t.values
    rows = np.flatnonzero((t_all >= b0) & (t_all < b1))
    C, deg, ndev = block_graph(gb, b0)
    F = {}

    # ---- объявление без персонализации: популярность и доля кликов соседей по графу (косинус, без диагонали)
    W = C.tocoo()
    off = W.row != W.col
    cosv = W.data[off] / np.sqrt(deg[W.row[off]] * deg[W.col[off]])
    W = sp.csr_matrix((cosv, (W.row[off], W.col[off])), shape=C.shape)
    elig = a.y.notna().values & (t_all < cut) & (a.s_end.values < cut)
    if pool is not None:      # доли кликов соседей «вне фолда», как в geo.label_feats
        elig = a.y.notna().values & (t_all < pool) & ~((t_all >= b0 - 60) & (t_all < b1 + 60))
    ii = a.i.values[elig]
    n_i = np.bincount(ii, minlength=NI).astype(np.float64)
    c_i = np.bincount(ii, weights=a.y.values[elig].astype(np.float64), minlength=NI)
    prior = c_i.sum() / max(n_i.sum(), 1)
    nb_n, nb_c = W @ n_i, W @ c_i
    ri = a.i.values[rows].astype(np.int64)
    F["g_pop"] = np.log1p(deg[ri])
    F["g_pop_share"] = deg[ri] / max(ndev, 1)
    F["g_nb"] = np.log1p(np.diff(W.indptr)[ri])
    F["g_nb_n"] = np.log1p(nb_n[ri])
    F["g_nb_ctr"] = (nb_c[ri] + prior * ALPHA) / (nb_n[ri] + ALPHA)
    F["g_nb_lift"] = F["g_nb_ctr"] / max(prior, 1e-6)

    # ---- персональные: связи кандидата с объявлениями истории устройства строки
    ru = a.u.values[rows].astype(np.int64)
    pair = geo.code(ru, ri)
    first = np.unique(pair, return_index=True)[1]          # pair уже плотный 0..n-1
    pu, pi = ru[first], ri[first]
    ptr = gb["ptr"]
    k = ptr[pu + 1] - ptr[pu]                               # длина истории (без повторов)
    pidx = np.repeat(np.arange(len(pu)), k)
    hpos = np.repeat(ptr[pu], k) + (np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k))
    h, w = gb["ph"][hpos], gb["w"][hpos]
    cand = pi[pidx]
    inc = (gb["fmin"][pu] < b0).astype(np.float64)          # устройство строки само вошло в граф
    in_h = np.bincount(pidx, weights=(h == cand), minlength=len(pu)) > 0
    s = inc * in_h                                          # его вклад в связи кандидата
    other = h != cand
    pidx, h, w, cand = pidx[other], h[other], w[other], cand[other]
    co = lookup(C, NI, cand, h) - s[pidx]                   # совместные просмотры без самого устройства
    di = np.maximum(deg[cand] - s[pidx], 1)
    dh = np.maximum(deg[h] - inc[pidx], 1)
    cos = np.where(co > 0, co / np.sqrt(di * dh), 0.0)
    cond = np.where(co > 0, co / dh, 0.0)                   # доля смотревших h, смотревших и кандидата
    n = len(pu)
    kk = np.bincount(pidx, minlength=n).astype(np.float64)
    gmax = np.zeros(n)
    np.maximum.at(gmax, pidx, cos)
    gwmax = np.zeros(n)
    np.maximum.at(gwmax, pidx, cos * w)
    P = {
        "g_sum": np.bincount(pidx, weights=cos, minlength=n),
        "g_max": gmax,
        "g_nnz": np.bincount(pidx, weights=(co > 0), minlength=n),
        "g_wsum": np.bincount(pidx, weights=cos * w, minlength=n),
        "g_wmax": gwmax,
        "g_psum": np.bincount(pidx, weights=cond, minlength=n),
    }
    P["g_mean"] = np.where(kk > 0, P["g_sum"] / np.maximum(kk, 1), np.nan)
    has = k > 0
    for c in PERS:
        F[c] = np.where(has, P[c], np.nan)[pair]
    out = pd.DataFrame(F, index=a.rid.values[rows]).astype("float32")
    out.index.name = "rid"
    geo.log(f"  graph {b0}: устройств в графе {ndev}, связей {C.nnz}, строк {len(rows)}, с историей {has[pair].mean():.3f}")
    return out


def graph_feats(D, blocks):
    gb = graph_base(D)
    parts = []
    for b0, b1, cut, pool in geo.norm4(blocks):
        path = geo.OUT / f"graph_{geo.tag(b0, b1, cut, pool)}.parquet"
        if path.exists():
            parts.append(pd.read_parquet(path).set_index("rid"))
            continue
        f = one_block(D, gb, b0, b1, cut, pool)
        f.reset_index().to_parquet(path, index=False)
        parts.append(f)
    return pd.concat(parts)


# ----------------------------------------------------------------- граф совместных кликов до b0
CLK = ("k_sum", "k_max", "k_nnz", "k_nclk", "k_pop", "k_nb")


def coclick_block(D, b0, b1):
    """Кто кликал одно, кликал другое: клики только из меток, известных к b0 (как в geo.label_feats)."""
    a = D.a
    NI = int(a.i.max()) + 1
    NU = int(a.u.max()) + 1
    t_all = a.t.values
    rows = np.flatnonzero((t_all >= b0) & (t_all < b1))
    elig = a.y.notna().values & (t_all < b0) & (a.s_end.values < b0)
    clk = elig & (a.y.values == 1)
    P = pd.DataFrame({"u": a.u.values[clk], "i": a.i.values[clk]}).drop_duplicates().sort_values(["u", "i"])
    pu, ph = P.u.values.astype(np.int64), P.i.values.astype(np.int64)
    ptr = np.concatenate([[0], np.cumsum(np.bincount(pu, minlength=NU))])
    K = sp.csr_matrix((np.ones(len(pu)), (pu, ph)), shape=(NU, NI))
    C = (K.T @ K).tocsr()
    C.sort_indices()
    deg = C.diagonal()
    F = {}
    ri = a.i.values[rows].astype(np.int64)
    ru = a.u.values[rows].astype(np.int64)
    F["k_pop"] = np.log1p(deg[ri])
    F["k_nb"] = np.log1p(np.diff(C.indptr)[ri] - (deg[ri] > 0))
    pair = geo.code(ru, ri)
    first = np.unique(pair, return_index=True)[1]
    qu, qi = ru[first], ri[first]
    k = ptr[qu + 1] - ptr[qu]                               # сколько разных объявлений устройство кликнуло до b0
    pidx = np.repeat(np.arange(len(qu)), k)
    hpos = np.repeat(ptr[qu], k) + (np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k))
    h = ph[hpos]
    cand = qi[pidx]
    n = len(qu)
    s = (np.bincount(pidx, weights=(h == cand), minlength=n) > 0).astype(np.float64)   # само кликало кандидата
    other = h != cand
    pidx, h, cand = pidx[other], h[other], cand[other]
    co = lookup(C, NI, cand, h) - s[pidx]                   # без вклада самого устройства
    assert (co >= 0).all()
    di = np.maximum(deg[cand] - s[pidx], 1)
    dh = np.maximum(deg[h] - 1, 1)
    cos = np.where(co > 0, co / np.sqrt(di * dh), 0.0)
    kmax = np.zeros(n)
    np.maximum.at(kmax, pidx, cos)
    Pf = {"k_sum": np.bincount(pidx, weights=cos, minlength=n), "k_max": kmax,
          "k_nnz": np.bincount(pidx, weights=(co > 0), minlength=n)}
    has = k > 0
    for c in ("k_sum", "k_max", "k_nnz"):
        F[c] = np.where(has, Pf[c], np.nan)[pair]
    F["k_nclk"] = k[pair].astype(np.float64)
    out = pd.DataFrame(F, index=a.rid.values[rows])[list(CLK)].astype("float32")
    out.index.name = "rid"
    geo.log(f"  coclick {b0}: кликов {len(pu)}, связей {C.nnz}, строк {len(rows)}, с кликами {has[pair].mean():.3f}")
    return out


def coclick_feats(D, blocks):
    parts = []
    for b0, b1 in blocks:
        path = geo.OUT / f"coclick_{b0}_{b1}.parquet"
        if path.exists():
            parts.append(pd.read_parquet(path).set_index("rid"))
            continue
        f = coclick_block(D, b0, b1)
        f.reset_index().to_parquet(path, index=False)
        parts.append(f)
    return pd.concat(parts)
