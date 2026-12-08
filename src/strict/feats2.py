"""Семейство H: выданная история просмотров.

history_feats от блока не зависят (история выдана до начала train и одинакова во всех строках устройства).
Перенесено из scratch/geo/feats2.py без изменения логики; контекстные доли (context_feats) в итог не входят и не перенесены.
"""
import numpy as np
import pandas as pd

from . import geo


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
