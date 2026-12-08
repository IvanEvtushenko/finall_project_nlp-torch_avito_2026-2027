"""Учитель: оценка клика у ПРОШЛЫХ строк по тому, что случилось в следующие W минут после них.

Зачем. Внутри блока без меток (как в test) о кликах пользователя и объявления ничего не известно. Но у строки,
показанной больше W минут назад, уже видно её ближайшее продолжение: повторили ли пару, был ли новый запрос сессии.
Учитель по этим следам оценивает вероятность клика, а текущая строка получает суммы этих оценок по прошлому
устройства, сессии, объявления и пары.

Утечки нет: для строки в минуту t используются только оценки строк с t' <= t - W - 1, а каждая такая оценка смотрит
на показы не позже t' + W <= t - 1. Будущее самой строки и её минута не используются.
Учитель обучается перекрёстно по устройствам, поэтому оценка строки не видела её собственной метки.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import geo
import run

W = 5


def lookahead(D, w=W):
    """Признаки продолжения строки в окне (t, t + w]. Только для прошлых строк, в модель клика не идут."""
    a, keys, S = D.a, D.keys, D.S
    t = a.t.values
    ones = np.ones(len(a))
    F = {}
    for nm in ("ui", "u", "s", "uc"):
        K = keys[nm]
        c1 = K.cs(ones)
        nxt = K.next_t(t + 1)
        F[f"la_{nm}_gap"] = np.where((nxt - t) <= w, nxt - t, np.nan)
        F[f"la_{nm}_n"] = K.wsum(c1, t + 1, t + 1 + w)
        F[f"la_{nm}_same"] = K.wsum(c1, t, t + 1)
    # запросы сессии в окне и в ту же минуту
    rq = a.drop_duplicates("r")[["r", "s", "t"]]
    Kr = geo.Key(rq.s.values, rq.t.values)
    cr = Kr.cs(np.ones(len(rq)))
    nxt_r = pd.Series(Kr.wsum(cr, rq.t.values + 1, rq.t.values + 1 + w), index=rq.r.values)
    same_r = pd.Series(Kr.wsum(cr, rq.t.values, rq.t.values + 1), index=rq.r.values)
    F["la_s_req_n"] = nxt_r.reindex(a.r.values).values
    F["la_s_req_same"] = same_r.reindex(a.r.values).values
    # повторили ли позже соседа по запросу (тогда кликнули скорее его)
    rep = pd.Series((F["la_ui_n"] > 0).astype(float))
    g = rep.groupby(a.r.values)
    F["la_req_rep_others"] = (g.transform("sum") - rep).values
    # размер запроса, в котором пару показали снова
    req_n = pd.Series(S.req_n.values, index=a.rid.values)
    nx = a[["ui", "t"]].assign(req_n=req_n.values).groupby(["ui", "t"], sort=True).req_n.agg(["min", "max"]).reset_index()
    nx[["nmin", "nmax", "nt"]] = nx.groupby("ui", sort=False)[["min", "max", "t"]].shift(-1)
    j = a[["ui", "t"]].merge(nx[["ui", "t", "nmin", "nmax", "nt"]], on=["ui", "t"], how="left", sort=False)
    ok = (j.nt - j.t).values <= w
    F["la_ui_next_rmin"] = np.where(ok, j.nmin.values, np.nan)
    F["la_ui_next_rmax"] = np.where(ok, j.nmax.values, np.nan)
    out = pd.DataFrame(F, index=a.rid.values).astype("float32")
    out.index.name = "rid"
    return out


def fit_gpu(Xtr, ytr, rounds, seed):
    """XGBoost на GPU (процессор занят другими прогонами). Возвращает функцию прогноза."""
    import xgboost as xgb
    params = dict(objective="binary:logistic", tree_method="hist", device="cuda", eta=0.05, max_depth=7, min_child_weight=40,
                  subsample=0.8, colsample_bytree=0.5, reg_lambda=20.0, max_bin=256, nthread=3, seed=seed)
    dtr = xgb.QuantileDMatrix(Xtr, ytr, max_bin=256)
    m = xgb.train(params, dtr, num_boost_round=rounds)
    return lambda X: m.predict(xgb.QuantileDMatrix(X, ref=dtr))


def teacher_scores(D, w=W, folds=5, rounds=400, gpu=False, rich=False, cut=None):
    """Оценка клика для каждой строки ленты по её продолжению. У размеченных строк оценка вне фолда по устройствам.

    rich: учитель дополнительно видит то же, что знала бы модель в момент той строки: метки до начала её блока
    и выданную историю (D.extra["H"] должна быть подключена).
    cut: учить учителя только на метках строк с t < cut (строгий замер на проверочном окне, которое начинается в cut).
    Без cut учитель видит все метки train и val: так он обучается для прогноза на test."""
    path = geo.OUT / f"teacher_w{w}{'_rich' if rich else ''}{'' if cut is None else f'_cut{cut}'}.parquet"
    if path.exists():
        return pd.read_parquet(path).set_index("rid").p
    a = D.a
    LA = lookahead(D, w)
    parts = [a[D.A].reset_index(drop=True), D.S.reset_index(drop=True), LA.reset_index(drop=True)]
    if rich:
        L = geo.build_labels(a, D.keys, geo.layout(0, 3840)).drop(columns=["b0", "lab_hours", "lab_prior"])
        parts += [L.reindex(a.rid.values).reset_index(drop=True), D.extra["H"].reindex(a.rid.values).reset_index(drop=True)]
    X = pd.concat(parts, axis=1)
    y = a.y.values
    known = ~np.isnan(y) if cut is None else (~np.isnan(y) & (a.t.values < cut))
    lab = np.flatnonzero(known)
    unl = np.flatnonzero(~known)
    p = np.zeros(len(a), dtype=np.float64)
    for k, (tr, te) in enumerate(GroupKFold(folds).split(lab, groups=a.u.values[lab])):
        if gpu:
            predict = fit_gpu(X.iloc[lab[tr]], y[lab[tr]], rounds, k)
        else:
            predict = run.fit(X.iloc[lab[tr]], y[lab[tr]], X.iloc[lab[te][:10]], rounds=rounds, seed=k)[1].predict
        p[lab[te]] = predict(X.iloc[lab[te]])
        p[unl] += predict(X.iloc[unl]) / folds
        geo.log(f"  учитель w={w} фолд {k}: AUC {run.auc(y[lab[te]], p[lab[te]]):.4f}")
    geo.log(f"учитель w={w}: AUC вне фолда {run.auc(y[lab], p[lab]):.4f}")
    pd.DataFrame({"rid": a.rid.values, "p": p.astype("float32")}).to_parquet(path, index=False)
    return pd.Series(p, index=a.rid.values)


def teacher_feats(D, w=W, gpu=False, rich=False, cut=None):
    """Суммы оценок учителя по прошлым «созревшим» строкам ключа: t' <= t - w - 1."""
    path = geo.OUT / f"teacher_feats_w{w}{'_rich' if rich else ''}{'' if cut is None else f'_cut{cut}'}.parquet"
    if path.exists():
        return pd.read_parquet(path).set_index("rid")
    a, keys = D.a, D.keys
    p = teacher_scores(D, w, gpu=gpu, rich=rich, cut=cut).values.astype(np.float64)
    t = a.t.values
    hi = t - w                      # строки с t' < t - w, то есть t' <= t - w - 1
    ones = np.ones(len(a))
    F = {}
    for nm, windows in (("u", (None, 60, geo.BLOCK)), ("s", (None,)), ("i", (None, 60, geo.BLOCK)), ("ui", (None,)),
                        ("uc", (None,)), ("us", (None,)), ("sub", (60,)), ("brand", (geo.BLOCK,))):
        K = keys[nm]
        cp, c1 = K.cs(p), K.cs(ones)
        for win in windows:
            lo = 0 if win is None else hi - win
            n = K.wsum(c1, lo, hi)
            s = K.wsum(cp, lo, hi)
            tag = "" if win is None else f"_w{win}"
            F[f"tp_{nm}{tag}_sum"] = s
            F[f"tp_{nm}{tag}_mean"] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    for nm in ("u", "s", "ui"):
        K = keys[nm]
        # оценка последней созревшей строки ключа и её давность
        last = K.last(ones)
        pos = K.pos(hi) - 1
        j = np.where(pos >= 0, last[np.maximum(pos, 0)], -1)
        jj = np.maximum(j, 0)
        ok = (j >= 0) & (K.ks[jj] == K.key)
        F[f"tp_{nm}_last"] = np.where(ok, p[K.order[jj]], np.nan)
        # максимум оценки по прошлому ключа приближаем числом строк с высокой оценкой
        F[f"tp_{nm}_hot"] = K.wsum(K.cs(p > 0.3), 0, hi)
    out = pd.DataFrame(F, index=a.rid.values).astype("float32")
    out.index.name = "rid"
    out.reset_index().to_parquet(path, index=False)
    return out


HYB = (("u", 5), ("uc", 5), ("us", 5), ("ub", 5), ("ui", 2))


def hybrid_feats(D, blocks, w=W):
    """«Сколько кликов у устройства к этой минуте»: метки до начала блока плюс оценки учителя внутри блока.

    Замер потолка показал, что весь запас качества лежит в кликах устройства внутри блока. Меток там нет, поэтому
    вместо них берётся оценка учителя у созревших строк блока: b0 <= t' <= t - w - 1."""
    a, keys = D.a, D.keys
    p = teacher_scores(D, w, gpu=True, rich=True).values.astype(np.float64)
    t_all = a.t.values
    ones = np.ones(len(a))
    parts = []
    for b0, b1 in blocks:
        path = geo.OUT / f"hyb_{b0}_{b1}.parquet"
        if path.exists():
            parts.append(pd.read_parquet(path).set_index("rid"))
            continue
        rows = np.flatnonzero((t_all >= b0) & (t_all < b1))
        t = t_all[rows]
        hi = np.maximum(t - w, b0)
        elig = a.y.notna().values & (t_all < b0) & (a.s_end.values < b0)
        nv = elig.astype(np.float64)
        yv = np.where(elig, a.y.fillna(0).values, 0.0)
        prior = yv.sum() / max(nv.sum(), 1)
        F = {}
        for nm, alpha in HYB:
            K = keys[nm]
            n0, c0 = K.wsum(K.cs(nv), 0, b0, rows), K.wsum(K.cs(yv), 0, b0, rows)
            n1, s1 = K.wsum(K.cs(ones), b0, hi, rows), K.wsum(K.cs(p), b0, hi, rows)
            F[f"hy_{nm}_in"] = s1
            F[f"hy_{nm}_in_n"] = n1
            F[f"hy_{nm}_clk"] = c0 + s1
            F[f"hy_{nm}_ctr"] = (c0 + s1 + prior * alpha) / (n0 + n1 + alpha)
            F[f"hy_{nm}_in_ctr"] = (s1 + prior * alpha) / (n1 + alpha)
        f = pd.DataFrame(F, index=a.rid.values[rows]).astype("float32")
        f.index.name = "rid"
        f.reset_index().to_parquet(path, index=False)
        parts.append(f)
    return pd.concat(parts)


def block_teacher_feats(D, blocks, w=W, rounds=300):
    """Учитель блока: обучен только на метках до начала блока (как и метки прошлого), оценивает строки внутри блока.

    Общий учитель (teacher_scores) учится на всех метках train и val, поэтому в обучающих строках его оценки несут
    сведения о кликах того же периода у других устройств, а в test таких сведений нет: на проверке с учителем,
    обученным только на метках до окна, прирост пропал (exp_strict.py). Здесь у каждой строки, обучающей и тестовой,
    одна и та же картина: учитель не видел ни одной метки её блока.
    Признаки: суммы оценок по созревшим строкам блока, b0 <= t' <= t - w - 1."""
    a, keys = D.a, D.keys
    t_all = a.t.values
    ones = np.ones(len(a))
    X = None
    parts = []
    for b0, b1 in blocks:
        path = geo.OUT / f"tblock_w{w}_{b0}_{b1}.parquet"
        if path.exists():
            parts.append(pd.read_parquet(path).set_index("rid"))
            continue
        if X is None:
            LA = lookahead(D, w)
            X = pd.concat([a[D.A].reset_index(drop=True), D.S.reset_index(drop=True), LA.reset_index(drop=True)], axis=1)
        rows = np.flatnonzero((t_all >= b0) & (t_all < b1))
        train = np.flatnonzero(a.y.notna().values & (t_all < b0) & (a.s_end.values < b0))
        predict = fit_gpu(X.iloc[train], a.y.values[train], rounds, 0)
        p = np.zeros(len(a))
        p[rows] = predict(X.iloc[rows])
        inblock = np.zeros(len(a))
        inblock[rows] = 1.0
        t = t_all[rows]
        hi = np.maximum(t - w, b0)
        F = {}
        for nm in ("u", "s", "ui", "uc", "us", "i"):
            K = keys[nm]
            n = K.wsum(K.cs(inblock), b0, hi, rows)
            s = K.wsum(K.cs(p), b0, hi, rows)
            F[f"tb_{nm}_sum"] = s
            F[f"tb_{nm}_n"] = n
            F[f"tb_{nm}_mean"] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
        K = keys["u"]
        F["tb_u_hot"] = K.wsum(K.cs(p > 0.3), b0, hi, rows)
        F["tb_u_since_hot"] = t - K.last_t(K.last(p > 0.3), hi, rows)
        f = pd.DataFrame(F, index=a.rid.values[rows]).astype("float32")
        f.index.name = "rid"
        f.reset_index().to_parquet(path, index=False)
        geo.log(f"  учитель блока {b0}: обучающих строк {len(train)}, строк блока {len(rows)}")
        parts.append(f)
    return pd.concat(parts)
