"""Суррогат на уровне объявления: прогноз его доли кликов по содержимому (векторы текста и фото, атрибуты).

Модель клика учится на строках, где у объявления часто всего несколько меток. Здесь цель задана прямо на уровне
объявления: доля кликов по всем его размеченным показам до границы cut, вес — число показов. Прогноз для каждого
объявления делает модель, не видевшая его собственной доли (разбиение по объявлениям), поэтому это чистая оценка
«по содержимому», одинаковая по смыслу для обучающих строк и для test.

Правила: метки только до cut блока и только из сессий, закончившихся до cut; главные компоненты векторов
считаются по объявлениям, показанным в train; строки той же минуты не используются.
Перенесено из scratch/geo/feats8.py; варианты content_feats2/3 в итог не входят и не перенесены.
Отличие от scratch/geo: конец сессии для доступности меток берётся по строкам до начала блока (geo.ended_before).
Число потоков PARAMS["num_threads"] выставляет pipeline.configure.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold

from . import geo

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
        elig = a.y.notna().values & (t_all < cut) & geo.ended_before(a, cut, b0)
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
