"""Вторая очередь признаков: выданная история просмотров, контекстные доли кликов, «чистые» доли по первым показам.

history_feats: от блока не зависят (история выдана до начала train и одинакова во всех строках устройства).
context_feats: считаются для блока по меткам до его начала, как и всё в geo.label_feats.
"""
import numpy as np
import pandas as pd

import geo


# ----------------------------------------------------------------- история просмотров
def history_feats(a):
    path = geo.OUT / "hist_feats.parquet"
    if path.exists():
        return pd.read_parquet(path).set_index("rid")
    H = pd.read_parquet(geo.CACHE / "hist.parquet")
    H = H.rename(columns={"category_code": "hcat", "subcategory_code": "hsub", "brand_code": "hbrand"})
    H["lp"] = np.log1p(H.price.clip(lower=0).fillna(0))
    F = pd.DataFrame(index=a.rid.values)
    row = a[["u", "i", "category_code", "subcategory_code", "brand_code"]].copy()
    row["lp"] = np.log1p(a.price.clip(lower=0).fillna(0)).values

    gu = H.groupby("u")
    stat = gu.agg(h_items=("h_i", "nunique"), h_min_hours=("hours", "min"), h_max_hours=("hours", "max"),
                  h_lp_med=("lp", "median"), h_cats=("hcat", "nunique"), h_subs=("hsub", "nunique"))
    for c in stat.columns:
        F[c] = stat[c].reindex(row.u.values).values
    F["h_price_vs_all"] = row.lp.values - F.h_lp_med.values
    n_all = gu.size().reindex(row.u.values).values

    def by(keys_h, keys_r, name):
        g = H.groupby(["u"] + keys_h).agg(n=("h_i", "size"), last=("hours", "min"), lp=("lp", "median"),
                                           r=("rank", "min")).reset_index()
        g.columns = ["u"] + keys_r + ["n", "last", "lp", "r"]
        m = row[["u"] + keys_r + ["lp"]].merge(g, on=["u"] + keys_r, how="left", suffixes=("", "_h"))
        F[f"h_{name}_n"] = m.n.fillna(0).values
        F[f"h_{name}_share"] = F[f"h_{name}_n"].values / np.where(np.isnan(n_all), np.nan, np.maximum(n_all, 1))
        F[f"h_{name}_last"] = m["last"].values
        F[f"h_{name}_rank"] = m.r.values
        F[f"h_{name}_price"] = (m.lp - m.lp_h).values

    by(["h_i"], ["i"], "item")
    by(["hcat"], ["category_code"], "cat")
    by(["hsub"], ["subcategory_code"], "sub")
    by(["hbrand", "hcat"], ["brand_code", "category_code"], "brand")

    # близость кандидата к истории по векторам текста и фото
    users = np.sort(H.u.unique())
    upos = pd.Series(np.arange(len(users)), index=users)
    H["k"] = H.groupby("u").cumcount()
    Hk = H[H.k < 30]
    idx = np.full((len(users), 30), -1, dtype=np.int64)
    idx[upos.reindex(Hk.u.values).values, Hk.k.values] = Hk.h_i.values
    rows = np.flatnonzero(row.u.isin(users).values)
    ru = upos.reindex(row.u.values[rows]).values
    ri = row.i.values[rows]
    for name, file in (("txt", "text.npy"), ("img", "img.npy")):
        E = np.load(geo.CACHE / file).astype(np.float32)
        E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-6)
        smean = np.full(len(row), np.nan, dtype=np.float32)
        smax = smean.copy()
        stop3 = smean.copy()
        slast = smean.copy()
        for lo in range(0, len(rows), 20000):
            sl = slice(lo, lo + 20000)
            hi = idx[ru[sl]]                                            # (n, 30)
            mask = (hi >= 0) & (hi != ri[sl, None])                      # сам кандидат в близости не участвует
            sims = np.einsum("nkd,nd->nk", E[np.maximum(hi, 0)], E[ri[sl]])
            sims = np.where(mask, sims, np.nan)
            any_ = mask.any(1)
            with np.errstate(all="ignore"):
                smean[rows[sl]] = np.where(any_, np.nanmean(sims, 1), np.nan)
                smax[rows[sl]] = np.where(any_, np.nanmax(np.where(mask, sims, -9), 1), np.nan)
                top = np.sort(np.where(mask, sims, -9), 1)[:, -3:]
                stop3[rows[sl]] = np.where(any_, np.nanmean(np.where(top > -9, top, np.nan), 1), np.nan)
                slast[rows[sl]] = np.where(mask[:, 0], sims[:, 0], np.nan)
        F[f"h_{name}_mean"], F[f"h_{name}_max"], F[f"h_{name}_top3"], F[f"h_{name}_last"] = smean, smax, stop3, slast
        del E
    F = F.astype("float32")
    F.index.name = "rid"
    F.reset_index().to_parquet(path, index=False)
    return F


# ----------------------------------------------------------------- контекстные доли кликов для блока
CONTEXT = {
    "place": (("shape", "pstate", "cat"), 120),
    "i_shape": (("i", "shape"), 24),
    "i_state": (("i", "pstate"), 28),
    "u_shape": (("u", "shape"), 16),
    "u_state": (("u", "pstate"), 16),
    "intent": (("sub", "pbin", "shape", "pstate"), 65),
    "newness": (("cat", "shape", "hband", "dband", "pstate"), 80),
    "sub_pbin": (("sub", "pbin"), 100),
    "brand_pbin": (("brand", "pbin"), 60),
    "seller": (("seller",), 30),
    "seller_cat": (("seller", "cat"), 40),
    "hour_cat": (("hod", "cat"), 300),
    "i_first": (("i", "first"), 20),
    "u_first": (("u", "first"), 5),
}


def context_cols(D):
    """Дискретные состояния строки, по которым считаются доли. Все они известны в момент показа."""
    a, S = D.a, D.S
    c = pd.DataFrame(index=a.rid.values)
    c["i"], c["u"], c["cat"], c["sub"], c["brand"] = a.i.values, a.u.values, a.cat.values, a["sub"].values, a.brand.values
    c["shape"] = np.minimum(S.req_n.values, 4).astype(np.int8)
    ub, dt = S.ui_before.values, S.ui_dt_prev.values
    c["pstate"] = np.select([ub == 0, dt <= geo.ECHO, dt <= 60], [0, 1, 2], default=3).astype(np.int8)
    c["first"] = (ub == 0).astype(np.int8)
    c["pbin"] = np.floor(np.log2(a.price.clip(lower=1).fillna(1).values)).astype(np.int16)
    c["hband"] = np.minimum(np.ceil(np.log2(1 + a.history_count.values)), 4).astype(np.int8)
    c["dband"] = np.minimum(np.ceil(np.log2(1 + S.u_before.values)), 4).astype(np.int8)
    c["hod"] = (a.hour.values // 2).astype(np.int8)
    c["seller"] = geo.code(a.seller_rating.fillna(-1).round(2).values, a.seller_reviews.fillna(-1).values,
                           a.seller_is_pro.fillna(-1).values)
    return c


def context_keys(D):
    if not hasattr(D, "_ctx"):
        c = context_cols(D)
        t = D.a.t.values
        D._ctx = {name: geo.Key(geo.code(*[c[k].values for k in cols]), t) for name, (cols, _) in CONTEXT.items()}
    return D._ctx


def context_feats(D, blocks, rule="full"):
    """Сглаженные доли кликов по контекстным ключам, метки только до начала блока."""
    a = D.a
    keys = context_keys(D)
    t_all = a.t.values
    parts = []
    for b0, b1 in blocks:
        path = geo.OUT / f"ctx_{rule}_{b0}_{b1}.parquet"
        if path.exists():
            parts.append(pd.read_parquet(path).set_index("rid"))
            continue
        rows = np.flatnonzero((t_all >= b0) & (t_all < b1))
        elig = a.y.notna().values & (t_all < b0) & (a.s_end.values < b0)
        nv = elig.astype(np.float64)
        yv = np.where(elig, a.y.fillna(0).values, 0.0)
        prior = yv.sum() / max(nv.sum(), 1)
        F = {}
        for name, (_, alpha) in CONTEXT.items():
            K = keys[name]
            n = K.wsum(K.cs(nv), 0, b0, rows)
            c = K.wsum(K.cs(yv), 0, b0, rows)
            F[f"cx_{name}_ctr"] = (c + prior * alpha) / (n + alpha)
            F[f"cx_{name}_n"] = np.log1p(n)
        f = pd.DataFrame(F, index=a.rid.values[rows]).astype("float32")
        f.index.name = "rid"
        f.reset_index().to_parquet(path, index=False)
        parts.append(f)
    return pd.concat(parts)
