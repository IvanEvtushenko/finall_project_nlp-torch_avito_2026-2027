"""Суррогат на уровне устройства: прогноз его доли кликов по профилю без меток.

То же, что feats8 для объявлений. У половины строк test устройства не было в train, меток у него нет вовсе, и модель
клика знает о нём только счётчики текущей строки. Здесь цель задана на уровне устройства: доля кликов по его
размеченным показам до границы cut (вес — число показов), а входы — профиль без меток: выданная история (сжатые
векторы, категории, цены), что и как ему показывали в ленте, как часто у него были следы клика. Прогноз для
устройства делает модель, не видевшая его собственных меток (разбиение по устройствам).

Правила: метки только до cut и только из сессий, закончившихся до cut; профиль для обучения считается по ленте
до cut, для прогноза — по ленте до начала блока; строки той же минуты не используются.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

import feats8
import geo
import harness
import proxy

ROUNDS = 300
PARAMS = dict(objective="binary:logistic", tree_method="hist", device="cuda", eta=0.05, max_depth=6, min_child_weight=20,
              subsample=0.8, colsample_bytree=0.6, reg_lambda=20.0, max_bin=128, nthread=3, seed=0)
PCS = 12


def user_static(D):
    """Профиль по выданной истории: одна строка на устройство (NaN, если истории нет)."""
    if hasattr(D, "_ustat"):
        return D._ustat
    a = D.a
    nu = int(a.u.max()) + 1
    H = pd.read_parquet(geo.CACHE / "hist.parquet")
    T = feats8.item_table(D)
    comp = [f"txt{d}" for d in range(PCS)] + [f"img{d}" for d in range(PCS)]
    Z = T[comp].values[H.h_i.values]
    g = pd.DataFrame(Z, columns=[f"h_{c}" for c in comp]).groupby(H.u.values).mean()
    stat = H.assign(lp=np.log1p(H.price.clip(lower=0).fillna(0))).groupby("u").agg(
        h_n=("h_i", "size"), h_items=("h_i", "nunique"), h_min_hours=("hours", "min"), h_span=("hours", "max"),
        h_lp=("lp", "mean"), h_lp_sd=("lp", "std"), h_cats=("category_code", "nunique"), h_subs=("subcategory_code", "nunique"))
    cat = pd.crosstab(H.u.values, H.category_code.values, normalize="index")
    cat.columns = [f"h_cat{int(c)}" for c in cat.columns]
    D._ustat = g.join(stat).join(cat).reindex(np.arange(nu))
    return D._ustat


def user_stats(D, T):
    """Что и как показывали устройству в ленте до минуты T, без меток."""
    a = D.a
    Y = proxy.targets(D)
    nu = int(a.u.max()) + 1
    t, uu = a.t.values, a.u.values
    past = t < T
    ripe = t <= T - (geo.ECHO + 1)
    n = np.bincount(uu[past], minlength=nu).astype(np.float64)
    nr = np.bincount(uu[ripe], minlength=nu).astype(np.float64)

    def share(flag, mask, den):
        return np.where(den > 0, np.bincount(uu[mask], weights=flag[mask], minlength=nu) / np.maximum(den, 1), np.nan)

    lp = np.log1p(a.price.clip(lower=0).fillna(0).values)
    first_s = ~pd.Series(a.s.values).duplicated().values
    first_ui = ~pd.Series(a.ui.values).duplicated().values
    S = {
        "us_logn": np.log1p(n), "us_echo": share(Y["echo"], ripe, nr), "us_any": share(Y["any"], ripe, nr),
        "us_again60": share(Y["again60"], t <= T - 61, np.bincount(uu[t <= T - 61], minlength=nu).astype(np.float64)),
        "us_single": share(Y["single"], past, n), "us_ge3": share(Y["ge3"], past, n),
        "us_next5": share(Y["next5"], t <= T - 6, np.bincount(uu[t <= T - 6], minlength=nu).astype(np.float64)),
        "us_sessions": np.bincount(uu[past & first_s], minlength=nu) / np.maximum(n, 1),
        "us_pairs": np.bincount(uu[past & first_ui], minlength=nu) / np.maximum(n, 1),
        "us_lp": share(lp, past, n),
        "us_hour": share((a.hour.values >= 16).astype(float), past, n),
    }
    for c in range(4):
        S[f"us_cat{c}"] = share((a.cat.values == c).astype(float), past, n)
    S = pd.DataFrame(S)
    S.loc[n == 0] = np.nan
    return S


def fit_predict(Xtr, ytr, wtr, Xte):
    import xgboost as xgb
    with harness.gpu_slot():
        dtr = xgb.QuantileDMatrix(Xtr, ytr, weight=wtr, max_bin=128)
        m = xgb.train(PARAMS, dtr, num_boost_round=ROUNDS)
        return [m.predict(xgb.QuantileDMatrix(X, ref=dtr, max_bin=128)) for X in Xte]


def user_feats(D, blocks):
    a = D.a
    US = user_static(D).values
    nu = len(US)
    t_all = a.t.values
    parts = []
    for b0, b1, cut in geo.norm(blocks):
        path = geo.OUT / f"userctr_{geo.tag(b0, b1, cut)}.parquet"
        if path.exists():
            parts.append(pd.read_parquet(path).set_index("rid"))
            continue
        rows = np.flatnonzero((t_all >= b0) & (t_all < b1))
        elig = a.y.notna().values & (t_all < cut) & (a.s_end.values < cut)
        uu = a.u.values[elig]
        n = np.bincount(uu, minlength=nu).astype(np.float64)
        c = np.bincount(uu, weights=a.y.values[elig].astype(np.float64), minlength=nu)
        prior = c.sum() / max(n.sum(), 1)
        known = np.flatnonzero(n > 0)
        Xfit = np.hstack([US, user_stats(D, cut).values]).astype(np.float32)
        Xnow = np.hstack([US, user_stats(D, b0).values]).astype(np.float32)
        pred = np.zeros(nu)
        cold = np.zeros(nu)
        for k, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(known)):
            p_te, p_all = fit_predict(Xfit[known[tr]], c[known[tr]] / n[known[tr]], n[known[tr]], [Xnow[known[te]], Xnow])
            pred[known[te]] = p_te
            cold += p_all / 5
        pred[n == 0] = cold[n == 0]
        ru = a.u.values[rows]
        F = {"up_pred": pred[ru], "up_lift": pred[ru] / max(prior, 1e-6)}
        for alpha in (2, 5, 20):
            F[f"up_shrunk{alpha}"] = (c[ru] + alpha * pred[ru]) / (n[ru] + alpha)
        F["up_resid"] = (c[ru] + 5 * prior) / (n[ru] + 5) - pred[ru]
        f = pd.DataFrame(F, index=a.rid.values[rows]).astype("float32")
        f.index.name = "rid"
        f.reset_index().to_parquet(path, index=False)
        w = n[known]
        corr = np.corrcoef(pred[known][w >= 10], (c[known] / n[known])[w >= 10])[0, 1]
        geo.log(f"  устройства, граница {cut}: с метками {len(known)}, корреляция прогноза с долей кликов "
                f"(от 10 показов, n = {int((w >= 10).sum())}) {corr:.3f}")
        parts.append(f)
    return pd.concat(parts)


if __name__ == "__main__":
    D = harness.data()
    harness.measure(D, "+доля кликов устройства по профилю", block_feats=[user_feats])
