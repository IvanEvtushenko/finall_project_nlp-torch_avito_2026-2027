"""Признаки по прошлым меткам, вторая очередь. Строгая геометрия: блок (b0, b1, cut), метки только у строк
t' < cut, чья сессия закончилась до cut; cut <= b0 <= t и cut <= 2880 (метки val не используются).

Группы (каждая — функция fn(D, blocks) -> DataFrame по rid в порядке строк блоков):
  g1_hier   — доля кликов объявления, сглаженная к уровню выше: категория -> подкатегория -> бренд x подкатегория -> объявление;
  g2_first  — доли кликов объявления и устройства только по первым показам пары (у прошлой строки пары раньше не было);
  g3_req    — доля кликов объявления в прошлых запросах из одной строки и из нескольких (размер запроса прошлой строки);
  g4_hour   — объявление и подкатегория в те же 8 часов суток накануне, подкатегория x час суток;
  g5_dev    — устройство по сессиям, последняя размеченная сессия, устройство x ценовая корзина (и x подкатегория);
  g6_seller — псевдо-продавец (рейтинг, отзывы, профи) и бренд x ценовая корзина;
  g7_decay  — доли кликов объявления и устройства с затуханием по возрасту метки (полураспад 6 и 24 ч).
Размер запроса и признак «первый показ пары» берутся только у прошлых строк с меткой (t' < cut <= t);
у текущей строки не используются ни её запрос, ни строки её минуты.
"""
import numpy as np
import pandas as pd

import geo

TB = geo.TB
LN2 = np.log(2.0)
END_TRAIN = 2 * geo.DAY


# ----------------------------------------------------------------- ключи (без меток, от блока не зависят)
def _prep(D):
    if hasattr(D, "_f7"):
        return D._f7
    a = D.a
    t = a.t.values
    pbin = np.floor(np.log2(a.price.clip(lower=1).fillna(1).values)).astype(np.int64)
    sub_raw, brand_raw = a.subcategory_code.values, a.brand_code.values
    P = {}
    P["req_n"] = a.groupby("r").rid.transform("size").values               # только у прошлых строк
    P["first"] = (D.S["ui_before"].reindex(a.rid.values).values == 0)      # у прошлой строки: пары раньше не было
    P["single"] = P["req_n"] == 1
    K = {"i": D.keys["i"], "u": D.keys["u"], "sub": D.keys["sub"]}
    K["cat"] = geo.Key(geo.code(a.cat.values), t)
    K["bs"] = geo.Key(geo.code(brand_raw, sub_raw), t)
    K["sub_hour"] = geo.Key(geo.code(sub_raw, a.hour.values), t)
    K["u_pbin"] = geo.Key(geo.code(a.u.values, pbin), t)
    K["u_sub_pbin"] = geo.Key(geo.code(a.u.values, sub_raw, pbin), t)
    K["seller"] = geo.Key(geo.code(a.seller_rating.fillna(-1).round(2).values, a.seller_reviews.fillna(-1).values,
                                   a.seller_is_pro.fillna(-1).values), t)
    K["brand_pbin"] = geo.Key(geo.code(brand_raw, a.cat.values, pbin), t)
    # сессии: устройство, конец, число строк, клики (клики берутся только у сессий, закончившихся до cut)
    ss = a.assign(y0=a.y.fillna(0), lab=a.y.notna()).groupby("s").agg(
        u=("u", "first"), s_end=("s_end", "first"), n=("rid", "size"), clk=("y0", "sum"), lab=("lab", "all")).reset_index()
    P["ss"] = ss
    K["sess"] = geo.Key(ss.u.values, ss.s_end.values)
    D._f7 = (K, P)
    return D._f7


def _elig(a, cut):
    assert cut <= END_TRAIN, "метки val не используются"
    t_all = a.t.values
    elig = a.y.notna().values & (t_all < cut) & (a.s_end.values < cut)
    nv = elig.astype(np.float64)
    yv = np.where(elig, a.y.fillna(0).values, 0.0)
    return elig, nv, yv


def _sums(K, nv, yv, lo, hi, rows):
    return K.wsum(K.cs(nv), lo, hi, rows), K.wsum(K.cs(yv), lo, hi, rows)


def _blockwise(prefix, one):
    def fn(D, blocks):
        a = D.a
        t_all = a.t.values
        parts = []
        for b0, b1, cut in geo.norm(blocks):
            assert cut <= b0
            path = geo.OUT / f"f7{prefix}_{geo.tag(b0, b1, cut)}.parquet"
            if path.exists():
                parts.append(pd.read_parquet(path).set_index("rid"))
                continue
            rows = np.flatnonzero((t_all >= b0) & (t_all < b1))
            F = one(D, rows, cut, *_elig(a, cut))
            f = pd.DataFrame(F, index=a.rid.values[rows]).astype("float32")
            f.index.name = "rid"
            f.reset_index().to_parquet(path, index=False)
            parts.append(f)
        return pd.concat(parts)
    fn.__name__ = prefix
    return fn


# ----------------------------------------------------------------- группы
def _g1(D, rows, cut, elig, nv, yv):
    K, _ = _prep(D)
    prior = yv.sum() / max(nv.sum(), 1)
    lev = {nm: _sums(K[nm], nv, yv, 0, cut, rows) for nm in ("cat", "sub", "bs", "i")}
    F = {}
    for alpha in (5, 20, 50):
        p = np.full(len(rows), prior)
        for nm in ("cat", "sub", "bs", "i"):
            n, c = lev[nm]
            if nm == "i":
                p_bs = p
            p = (c + p * alpha) / (n + alpha)
        F[f"g1_i_a{alpha}"] = p
        if alpha == 20:
            F["g1_bs_a20"] = p_bs
            F["g1_i_rel20"] = p / np.maximum(p_bs, 1e-6)
    F["g1_bs_n"] = lev["bs"][0]
    return F


def _g2(D, rows, cut, elig, nv, yv):
    K, P = _prep(D)
    f = P["first"].astype(np.float64)
    nf, yf = nv * f, yv * f
    prior = yf.sum() / max(nf.sum(), 1)
    F = {}
    for nm, alpha in (("i", 20), ("u", 5)):
        n, c = _sums(K[nm], nf, yf, 0, cut, rows)
        F[f"g2_{nm}_first_n"] = n
        F[f"g2_{nm}_first_ctr"] = (c + prior * alpha) / (n + alpha)
    return F


def _g3(D, rows, cut, elig, nv, yv):
    K, P = _prep(D)
    F = {}
    for name, m in (("single", P["single"]), ("multi", ~P["single"])):
        ns, ys = nv * m, yv * m
        prior = ys.sum() / max(ns.sum(), 1)
        n, c = _sums(K["i"], ns, ys, 0, cut, rows)
        F[f"g3_i_{name}_n"] = n
        F[f"g3_i_{name}_ctr"] = (c + prior * 20) / (n + 20)
    return F


def _g4(D, rows, cut, elig, nv, yv):
    K, _ = _prep(D)
    t = D.a.t.values[rows]
    prior = yv.sum() / max(nv.sum(), 1)
    lo = (t // geo.BLOCK) * geo.BLOCK - geo.DAY                 # те же 8 часов суток накануне
    hi = np.minimum(lo + geo.BLOCK, cut)
    F = {}
    n, c = _sums(K["i"], nv, yv, lo, hi, rows)
    F["g4_i_yd_n"] = n
    F["g4_i_yd_ctr"] = (c + prior * 20) / (n + 20)
    n, c = _sums(K["sub"], nv, yv, lo, hi, rows)
    F["g4_sub_yd_ctr"] = (c + prior * 100) / (n + 100)
    n, c = _sums(K["sub_hour"], nv, yv, 0, cut, rows)
    F["g4_subhour_ctr"] = (c + prior * 100) / (n + 100)
    n2, c2 = _sums(K["sub"], nv, yv, 0, cut, rows)
    F["g4_subhour_lift"] = F["g4_subhour_ctr"] / ((c2 + prior * 100) / (n2 + 100))
    return F


def _g5(D, rows, cut, elig, nv, yv):
    K, P = _prep(D)
    a = D.a
    t = a.t.values[rows]
    ss, Ks = P["ss"], K["sess"]
    ok = ss.lab.values & (ss.s_end.values < cut)
    hit = ok & (ss.clk.values > 0)
    c_ok, c_hit = Ks.cs(ok), Ks.cs(hit)
    ur = a.u.values[rows].astype(np.int64)
    p1 = np.searchsorted(Ks.sorted, ur * TB + cut, side="left")     # сессии устройства с концом < cut
    p0 = np.searchsorted(Ks.sorted, ur * TB, side="left")
    n_s, h_s = c_ok[p1] - c_ok[p0], c_hit[p1] - c_hit[p0]
    ps = hit.sum() / max(ok.sum(), 1)
    F = {"g5_u_sess_n": n_s, "g5_u_sess_clk": h_s, "g5_u_sess_share": (h_s + ps * 2) / (n_s + 2)}
    j = Ks.order[np.maximum(p1 - 1, 0)]
    has = (p1 > p0) & ok[j]
    F["g5_u_last_clk"] = np.where(has, ss.clk.values[j], np.nan)
    F["g5_u_last_n"] = np.where(has, ss.n.values[j], np.nan)
    F["g5_u_last_age"] = np.where(has, t - ss.s_end.values[j], np.nan)
    prior = yv.sum() / max(nv.sum(), 1)
    for nm, alpha in (("u_pbin", 5), ("u_sub_pbin", 3)):
        n, c = _sums(K[nm], nv, yv, 0, cut, rows)
        F[f"g5_{nm}_n"] = n
        F[f"g5_{nm}_ctr"] = (c + prior * alpha) / (n + alpha)
    return F


def _g6(D, rows, cut, elig, nv, yv):
    K, _ = _prep(D)
    prior = yv.sum() / max(nv.sum(), 1)
    F = {}
    for nm, alpha in (("seller", 30), ("brand_pbin", 60)):
        n, c = _sums(K[nm], nv, yv, 0, cut, rows)
        F[f"g6_{nm}_n"] = n
        F[f"g6_{nm}_ctr"] = (c + prior * alpha) / (n + alpha)
    return F


def _g7(D, rows, cut, elig, nv, yv):
    K, _ = _prep(D)
    t_all = D.a.t.values
    prior = yv.sum() / max(nv.sum(), 1)
    F = {}
    for h in (360, 1440):
        w = np.where(elig, np.exp(-LN2 * (cut - t_all) / h), 0.0)       # возраст метки от границы cut
        for nm, alpha in (("i", 20), ("u", 5)):
            n, c = _sums(K[nm], nv * w, yv * w, 0, cut, rows)
            F[f"g7_{nm}_d{h // 60}_ctr"] = (c + prior * alpha) / (n + alpha)
            if h == 360:
                F[f"g7_{nm}_d{h // 60}_n"] = n
    return F


g1_hier = _blockwise("g1", _g1)
g2_first = _blockwise("g2", _g2)
g3_req = _blockwise("g3", _g3)
g4_hour = _blockwise("g4", _g4)
g5_dev = _blockwise("g5", _g5)
g6_seller = _blockwise("g6", _g6)
g7_decay = _blockwise("g7", _g7)
GROUPS = {"g1": g1_hier, "g2": g2_first, "g3": g3_req, "g4": g4_hour, "g5": g5_dev, "g6": g6_seller, "g7": g7_decay}
RAW = {"g1": _g1, "g2": _g2, "g3": _g3, "g4": _g4, "g5": _g5, "g6": _g6, "g7": _g7}


def audit(D, block=(3360, 3840, 2400)):
    """Проверка правил: метки строк с t' >= cut или сессией после cut перемешаны — признаки не должны измениться."""
    a = D.a
    b0, b1, cut = block
    rows = np.flatnonzero((a.t.values >= b0) & (a.t.values < b1))
    ref = {g: fn(D, rows, cut, *_elig(a, cut)) for g, fn in RAW.items()}
    y = a.y.values.copy()
    bad = ~((a.t.values < cut) & (a.s_end.values < cut)) & a.y.notna().values
    rng = np.random.default_rng(0)
    y2 = y.copy()
    y2[bad] = rng.integers(0, 2, bad.sum()).astype(y.dtype)
    a["y"] = y2
    if hasattr(D, "_f7"):
        del D._f7                                                       # клики сессий пересчитать на испорченных метках
    try:
        for g, fn in RAW.items():
            F = fn(D, rows, cut, *_elig(a, cut))
            for k, v in F.items():
                assert np.allclose(v, ref[g][k], equal_nan=True), (g, k)
    finally:
        a["y"] = y
        del D._f7
    geo.log("аудит меток после cut: признаки не изменились, строк перемешано", int(bad.sum()))
