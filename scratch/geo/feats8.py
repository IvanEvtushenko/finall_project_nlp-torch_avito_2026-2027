"""Суррогат на уровне объявления: прогноз его доли кликов по содержимому (векторы текста и фото, атрибуты).

Модель клика учится на строках, где у объявления часто всего несколько меток. Здесь цель задана прямо на уровне
объявления: доля кликов по всем его размеченным показам до границы cut, вес — число показов. Прогноз для каждого
объявления делает модель, не видевшая его собственной доли (разбиение по объявлениям), поэтому это чистая оценка
«по содержимому», одинаковая по смыслу для обучающих строк и для test.

Правила: метки только до cut блока и только из сессий, закончившихся до cut; главные компоненты векторов
считаются по объявлениям, показанным в train; строки той же минуты не используются.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold

import geo

DIMS = 32
PARAMS = dict(objective="cross_entropy", learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.5,
              lambda_l2=10.0, verbose=-1, num_threads=8, seed=0)


def item_table(D):
    """Содержимое объявления: главные компоненты векторов и атрибуты из первой его строки в ленте."""
    if hasattr(D, "_items"):
        return D._items
    a = D.a
    seen = np.unique(a.i.values[a.t.values < 2880])
    cols = {}
    for name, file in (("txt", "text.npy"), ("img", "img.npy")):
        E = np.load(geo.CACHE / file).astype(np.float32)
        pca = PCA(DIMS, random_state=0).fit(E[seen])
        Z = pca.transform(E)
        for d in range(DIMS):
            cols[f"{name}{d}"] = Z[:, d]
        cols[f"{name}_norm"] = np.linalg.norm(E, axis=1)
    T = pd.DataFrame(cols)
    first = pd.DataFrame({"i": a.i.values}).assign(**{c: D.Af[c].values for c in D.A if c not in ("hour", "history_count")})
    first = first.drop_duplicates("i").set_index("i")
    T = T.join(first)                      # объявления, которых нет в ленте (только в историях), остаются с NaN
    D._items = T
    return T


def content_feats(D, blocks, rounds=300):
    a = D.a
    T = item_table(D)
    t_all = a.t.values
    n_items = len(T)
    parts = []
    for b0, b1, cut in geo.norm(blocks):
        path = geo.OUT / f"content_{geo.tag(b0, b1, cut)}.parquet"
        if path.exists():
            parts.append(pd.read_parquet(path).set_index("rid"))
            continue
        rows = np.flatnonzero((t_all >= b0) & (t_all < b1))
        elig = a.y.notna().values & (t_all < cut) & (a.s_end.values < cut)
        ii = a.i.values[elig]
        n = np.bincount(ii, minlength=n_items).astype(np.float64)
        c = np.bincount(ii, weights=a.y.values[elig].astype(np.float64), minlength=n_items)
        prior = c.sum() / max(n.sum(), 1)
        known = np.flatnonzero(n > 0)
        pred = np.zeros(n_items)
        cold = np.zeros(n_items)
        X = T.values
        for k, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(known)):
            m = lgb.train(PARAMS, lgb.Dataset(X[known[tr]], c[known[tr]] / n[known[tr]], weight=n[known[tr]]), rounds)
            pred[known[te]] = m.predict(X[known[te]])
            cold += m.predict(X) / 5
        pred[n == 0] = cold[n == 0]
        ri = a.i.values[rows]
        F = {"ic_pred": pred[ri], "ic_lift": pred[ri] / max(prior, 1e-6)}
        for alpha in (5, 20, 80):
            F[f"ic_shrunk{alpha}"] = (c[ri] + alpha * pred[ri]) / (n[ri] + alpha)
        own = (c[ri] + 20 * prior) / (n[ri] + 20)
        F["ic_resid"] = own - pred[ri]
        f = pd.DataFrame(F, index=a.rid.values[rows]).astype("float32")
        f.index.name = "rid"
        f.reset_index().to_parquet(path, index=False)
        w = n[known]
        corr = np.corrcoef(pred[known][w >= 50], (c[known] / n[known])[w >= 50])[0, 1]
        geo.log(f"  содержимое, граница {cut}: объявлений с метками {len(known)}, корреляция прогноза с долей кликов "
                f"(от 50 показов) {corr:.3f}")
        parts.append(f)
    return pd.concat(parts)


def item_stats(D, T):
    """Показатели объявления без меток по ленте до минуты T: доли следов клика, одиночных запросов, охват."""
    import feats3
    import proxy
    a = D.a
    Y = proxy.targets(D)
    n_items = len(item_table(D))
    t = a.t.values
    ii = a.i.values
    past = t < T
    ripe = t <= T - (geo.ECHO + 1)                      # окно повтора закрылось до T
    n = np.bincount(ii[past], minlength=n_items).astype(np.float64)
    nr = np.bincount(ii[ripe], minlength=n_items).astype(np.float64)
    first = ~pd.Series(a.ui.values).duplicated().values  # первый показ пары: число разных устройств у объявления
    users = np.bincount(ii[past & first], minlength=n_items).astype(np.float64)
    gb = feats3.graph_base(D)
    inc = gb["fmin"][gb["pu"]] < T
    pop = np.bincount(gb["ph"][inc], minlength=n_items).astype(np.float64)[:n_items]
    ndev = max(int(np.unique(gb["pu"][inc]).size), 1)
    S = {
        "st_echo": np.where(nr > 0, np.bincount(ii[ripe], weights=Y["echo"][ripe], minlength=n_items) / np.maximum(nr, 1), np.nan),
        "st_any": np.where(nr > 0, np.bincount(ii[ripe], weights=Y["any"][ripe], minlength=n_items) / np.maximum(nr, 1), np.nan),
        "st_single": np.where(n > 0, np.bincount(ii[past], weights=Y["single"][past], minlength=n_items) / np.maximum(n, 1), np.nan),
        "st_users": np.where(n > 0, users / np.maximum(n, 1), np.nan),
        "st_rate": n / max(T / 60.0, 1.0),
        "st_pop": pop / ndev,
        "st_logn": np.log1p(nr),
    }
    return pd.DataFrame(S)


def content_feats2(D, blocks, rounds=400):
    """Как content_feats, но модель объявления видит ещё его показатели без меток: при обучении — на момент cut
    (тот же период, что и цель), при прогнозе — на начало блока (свежее, включает ленту после cut)."""
    a = D.a
    T = item_table(D)
    t_all = a.t.values
    n_items = len(T)
    parts = []
    for b0, b1, cut in geo.norm(blocks):
        path = geo.OUT / f"content2_{geo.tag(b0, b1, cut)}.parquet"
        if path.exists():
            parts.append(pd.read_parquet(path).set_index("rid"))
            continue
        rows = np.flatnonzero((t_all >= b0) & (t_all < b1))
        elig = a.y.notna().values & (t_all < cut) & (a.s_end.values < cut)
        ii = a.i.values[elig]
        n = np.bincount(ii, minlength=n_items).astype(np.float64)
        c = np.bincount(ii, weights=a.y.values[elig].astype(np.float64), minlength=n_items)
        prior = c.sum() / max(n.sum(), 1)
        known = np.flatnonzero(n > 0)
        Xfit = np.hstack([T.values, item_stats(D, cut).values])
        Xnow = np.hstack([T.values, item_stats(D, b0).values])
        pred = np.zeros(n_items)
        cold = np.zeros(n_items)
        for k, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(known)):
            m = lgb.train(PARAMS, lgb.Dataset(Xfit[known[tr]], c[known[tr]] / n[known[tr]], weight=n[known[tr]]), rounds)
            pred[known[te]] = m.predict(Xnow[known[te]])
            cold += m.predict(Xnow) / 5
        pred[n == 0] = cold[n == 0]
        ri = a.i.values[rows]
        F = {"ic2_pred": pred[ri], "ic2_lift": pred[ri] / max(prior, 1e-6)}
        for alpha in (5, 20, 80):
            F[f"ic2_shrunk{alpha}"] = (c[ri] + alpha * pred[ri]) / (n[ri] + alpha)
        F["ic2_resid"] = (c[ri] + 20 * prior) / (n[ri] + 20) - pred[ri]
        f = pd.DataFrame(F, index=a.rid.values[rows]).astype("float32")
        f.index.name = "rid"
        f.reset_index().to_parquet(path, index=False)
        w = n[known]
        corr = np.corrcoef(pred[known][w >= 50], (c[known] / n[known])[w >= 50])[0, 1]
        geo.log(f"  содержимое и показатели, граница {cut}: объявлений с метками {len(known)}, корреляция прогноза "
                f"с долей кликов (от 50 показов) {corr:.3f}")
        parts.append(f)
    return pd.concat(parts)


def content_feats3(D, blocks, rounds=400):
    """Та же цель на уровне объявления, но модель видит полные векторы текста и фото (896 чисел), а не 64 главные
    компоненты. Считается на карте."""
    import xgboost as xgb
    import harness
    a = D.a
    T = item_table(D)
    attrs = T[[c for c in T.columns if not (c[:3] in ("txt", "img") and c[3:].isdigit())]].values.astype(np.float32)
    if not hasattr(D, "_raw_vec"):
        parts_ = []
        for file in ("text.npy", "img.npy"):
            E = np.load(geo.CACHE / file).astype(np.float32)
            parts_.append(E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-6))
        D._raw_vec = np.hstack(parts_)
    X = np.hstack([D._raw_vec, attrs])
    params = dict(objective="binary:logistic", tree_method="hist", device="cuda", eta=0.05, max_depth=6, min_child_weight=5,
                  subsample=0.8, colsample_bytree=0.3, reg_lambda=10.0, max_bin=64, nthread=3, seed=0)
    t_all = a.t.values
    n_items = len(T)
    parts = []
    for b0, b1, cut in geo.norm(blocks):
        path = geo.OUT / f"content3_{geo.tag(b0, b1, cut)}.parquet"
        if path.exists():
            parts.append(pd.read_parquet(path).set_index("rid"))
            continue
        rows = np.flatnonzero((t_all >= b0) & (t_all < b1))
        elig = a.y.notna().values & (t_all < cut) & (a.s_end.values < cut)
        ii = a.i.values[elig]
        n = np.bincount(ii, minlength=n_items).astype(np.float64)
        c = np.bincount(ii, weights=a.y.values[elig].astype(np.float64), minlength=n_items)
        prior = c.sum() / max(n.sum(), 1)
        known = np.flatnonzero(n > 0)
        pred = np.zeros(n_items)
        cold = np.zeros(n_items)
        with harness.gpu_slot():
            for k, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(known)):
                dtr = xgb.QuantileDMatrix(X[known[tr]], c[known[tr]] / n[known[tr]], weight=n[known[tr]], max_bin=64)
                m = xgb.train(params, dtr, num_boost_round=rounds)
                pred[known[te]] = m.predict(xgb.QuantileDMatrix(X[known[te]], ref=dtr, max_bin=64))
                cold += m.predict(xgb.QuantileDMatrix(X, ref=dtr, max_bin=64)) / 5
        pred[n == 0] = cold[n == 0]
        ri = a.i.values[rows]
        F = {"ic3_pred": pred[ri], "ic3_lift": pred[ri] / max(prior, 1e-6)}
        for alpha in (5, 20, 80):
            F[f"ic3_shrunk{alpha}"] = (c[ri] + alpha * pred[ri]) / (n[ri] + alpha)
        F["ic3_resid"] = (c[ri] + 20 * prior) / (n[ri] + 20) - pred[ri]
        f = pd.DataFrame(F, index=a.rid.values[rows]).astype("float32")
        f.index.name = "rid"
        f.reset_index().to_parquet(path, index=False)
        w = n[known]
        corr = np.corrcoef(pred[known][w >= 50], (c[known] / n[known])[w >= 50])[0, 1]
        geo.log(f"  полные векторы, граница {cut}: корреляция прогноза с долей кликов (от 50 показов) {corr:.3f}")
        parts.append(f)
    return pd.concat(parts)


if __name__ == "__main__":
    import sys
    import harness
    D = harness.data()
    if "v3" in sys.argv:
        harness.measure(D, "+объявление: полные векторы", block_feats=[content_feats3])
        harness.measure(D, "+объявление: компоненты и полные векторы", block_feats=[content_feats, content_feats3], folds=("V8", "E16"))
    elif "v2" in sys.argv:
        harness.measure(D, "+объявление: содержимое и показатели", block_feats=[content_feats2])
        harness.measure(D, "+объявление: оба варианта", block_feats=[content_feats, content_feats2], folds=("V8", "E16"))
    else:
        harness.measure(D, "+доля кликов объявления по содержимому", block_feats=[content_feats])
