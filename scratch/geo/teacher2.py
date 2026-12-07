"""Учитель для зоны без меток в строгой постановке (геометрия g2).

Блок (b0, b1, cut): метки известны только у строк с t' < cut из сессий, закончившихся до cut. Между cut и текущей
минутой t (16–24 часа) меток нет, но показы видны. У прошлой строки зоны, показанной больше W минут назад, видно её
продолжение (повтор пары, новые запросы сессии, размер запросов). Учитель по полям строки, её признакам ленты,
составу её собственного запроса и этому продолжению оценивает вероятность клика.

Правила:
  1) оценка строки t' смотрит на показы не позже t' + W; в признаки строки t берутся оценки строк с t' <= t - W - 1,
     то есть показы не позже t - 1. Модель учителя видит показы не позже cut + W <= b0 <= t;
  2) минута t текущей строки и её запрос не используются; собственный запрос и минута ПРОШЛОЙ строки t' < t — можно;
  3) учитель учится только на elig = метка известна & t' < cut & s_end < cut, cut <= 2880 (проверяется assert):
     меток val нет ни в учителе, ни в признаках.

Колонки: tz{W}_* — суммы оценок учителя, fz_* — те же суммы по сырому флагу «пару повторили за 1–ECHO минут».
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import geo
import harness

KEYS = ("u", "s", "ui", "uc", "us", "i")
HOT = 0.3
TRAIN_END = 2880


def lookahead(D, w):
    """Продолжение строки в окне (t', t' + w] и состав её запроса. Только для прошлых строк."""
    a, keys = D.a, D.keys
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
    rq = a.drop_duplicates("r")[["r", "s", "t"]]
    Kr = geo.Key(rq.s.values, rq.t.values)
    cr = Kr.cs(np.ones(len(rq)))
    F["la_s_req_n"] = pd.Series(Kr.wsum(cr, rq.t.values + 1, rq.t.values + 1 + w), index=rq.r.values).reindex(a.r.values).values
    F["la_s_req_same"] = pd.Series(Kr.wsum(cr, rq.t.values, rq.t.values + 1), index=rq.r.values).reindex(a.r.values).values
    rep = pd.Series((F["la_ui_n"] > 0).astype(float))
    F["la_req_rep_others"] = (rep.groupby(a.r.values).transform("sum") - rep).values
    req_n = a.groupby("r", sort=False).rid.transform("size").values          # размер собственного запроса строки
    nx = a[["ui", "t"]].assign(req_n=req_n).groupby(["ui", "t"], sort=True).req_n.agg(["min", "max"]).reset_index()
    nx[["nmin", "nmax", "nt"]] = nx.groupby("ui", sort=False)[["min", "max", "t"]].shift(-1)
    j = a[["ui", "t"]].merge(nx[["ui", "t", "nmin", "nmax", "nt"]], on=["ui", "t"], how="left", sort=False)
    ok = (j.nt - j.t).values <= w
    F["la_ui_next_rmin"] = np.where(ok, j.nmin.values, np.nan)
    F["la_ui_next_rmax"] = np.where(ok, j.nmax.values, np.nan)
    # размер запросов сессии в окне
    rs = rq.assign(n=a.groupby("r").size().reindex(rq.r.values).values)
    Ks = geo.Key(rs.s.values, rs.t.values)
    F["la_s_req_rows"] = pd.Series(Ks.wsum(Ks.cs(rs.n.values), rs.t.values + 1, rs.t.values + 1 + w), index=rs.r.values).reindex(a.r.values).values
    out = pd.DataFrame(F, index=a.rid.values).astype("float32")
    out.index.name = "rid"
    return out


def echo_flag(D):
    """Пару повторили через 1..ECHO минут (то же, что в geo.stream)."""
    t = D.a.t.values
    nxt = D.keys["ui"].next_t(t + 1)
    return ((nxt - t) <= geo.ECHO).astype(np.float64)


_X = {}


def teacher_matrix(D, w):
    if w not in _X:
        full = pd.read_parquet(geo.OUT / "stream.parquet").set_index("rid")
        req = full[[c for c in full.columns if c.startswith("req_")]].reindex(D.a.rid.values)
        _X.clear()
        _X[w] = pd.concat([D.a[D.A].reset_index(drop=True), D.S.reset_index(drop=True), req.reset_index(drop=True),
                           lookahead(D, w).reset_index(drop=True)], axis=1)
    return _X[w]


def fit_teacher(X, y, rounds=300, seed=0):
    import xgboost as xgb
    params = dict(objective="binary:logistic", tree_method="hist", device="cuda", eta=0.05, max_depth=7, min_child_weight=40,
                  subsample=0.8, colsample_bytree=0.5, reg_lambda=20.0, max_bin=256, nthread=3, seed=seed)
    dtr = xgb.QuantileDMatrix(X, y, max_bin=256)
    m = xgb.train(params, dtr, num_boost_round=rounds)
    return lambda Z: m.predict(xgb.QuantileDMatrix(Z, ref=dtr))


def block_scores(D, b0, b1, cut, w):
    """Оценки учителя у строк cut <= t' < b1 (0 у остальных) и отчёт об AUC на отложенных устройствах до cut."""
    path = geo.OUT / f"tz2_p_w{w}_{geo.tag(b0, b1, cut)}.parquet"
    a = D.a
    t_all = a.t.values
    zone = np.flatnonzero((t_all >= cut) & (t_all < b1))
    p = np.zeros(len(a))
    if path.exists():
        f = pd.read_parquet(path)
        p[f.rid.values] = f.p.values
        return p
    assert cut <= TRAIN_END
    elig = a.y.notna().values & (t_all < cut) & (a.s_end.values < cut) & (t_all < TRAIN_END)
    hold = (a.u.values % 5) == 0
    tr, ho = np.flatnonzero(elig & ~hold), np.flatnonzero(elig & hold)
    X = teacher_matrix(D, w)
    with harness.gpu_slot():
        predict = fit_teacher(X.iloc[tr], a.y.values[tr])
        p_ho = predict(X.iloc[ho])
        p[zone] = predict(X.iloc[zone])
    y_ho = a.y.values[ho]
    auc = roc_auc_score(y_ho, p_ho)
    auc_flag = roc_auc_score(y_ho, echo_flag(D)[ho])
    geo.log(f"учитель2 w={w} блок {geo.tag(b0, b1, cut)}: обучение {len(tr)}, отложено {len(ho)}, AUC учителя {auc:.4f}, "
            f"AUC флага {auc_flag:.4f}, строк зоны {len(zone)}, средняя оценка зоны {p[zone].mean():.4f}")
    with open(geo.OUT / "teacher2.log", "a") as fh:
        fh.write(f"w={w} {geo.tag(b0, b1, cut)} n_tr={len(tr)} n_ho={len(ho)} auc_teacher={auc:.5f} auc_flag={auc_flag:.5f}\n")
    pd.DataFrame({"rid": a.rid.values[zone], "p": p[zone].astype("float32")}).to_parquet(path, index=False)
    return p


def zone_block(D, b0, b1, cut, w, p, flag):
    """Признаки строк блока по оценкам (p) и флагу у созревших строк зоны: cut <= t' <= t - w - 1."""
    a, keys = D.a, D.keys
    t_all = a.t.values
    rows = np.flatnonzero((t_all >= b0) & (t_all < b1))
    t = t_all[rows]
    hi = t - w                                    # t' < t - w  <=>  t' <= t - w - 1
    assert (hi > cut).all()
    inzone = ((t_all >= cut) & (t_all < b1)).astype(np.float64)
    pz, fzv = p * inzone, flag * inzone
    pre = f"tz{w}"
    F = {}
    for nm in KEYS:
        K = keys[nm]
        n = K.wsum(K.cs(inzone), cut, hi, rows)
        s = K.wsum(K.cs(pz), cut, hi, rows)
        e = K.wsum(K.cs(fzv), cut, hi, rows)
        F[f"{pre}_{nm}_sum"] = s
        F[f"{pre}_{nm}_n"] = n
        F[f"{pre}_{nm}_mean"] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
        F[f"fz_{nm}_sum"] = e
        F[f"fz_{nm}_n"] = n
        F[f"fz_{nm}_mean"] = np.where(n > 0, e / np.maximum(n, 1), np.nan)
    K = keys["u"]
    last = K.last(inzone > 0)
    pos = K.pos(hi, rows) - 1
    j = np.where(pos >= 0, last[np.maximum(pos, 0)], -1)
    jj = np.maximum(j, 0)
    ok = (j >= 0) & (K.ks[jj] == K.key[rows])
    F[f"{pre}_u_last"] = np.where(ok, pz[K.order[jj]], np.nan)
    F[f"{pre}_u_last_age"] = np.where(ok, t - K.ts[jj], np.nan)
    F[f"{pre}_u_hot"] = K.wsum(K.cs(pz > HOT), cut, hi, rows)
    F["fz_u_last"] = np.where(ok, fzv[K.order[jj]], np.nan)
    F["fz_u_since"] = t - K.last_t(K.last(fzv > 0), hi, rows)
    out = pd.DataFrame(F, index=a.rid.values[rows]).astype("float32")
    out.index.name = "rid"
    return out


def zone_all(D, blocks, w=5):
    parts = []
    flag = None
    for b0, b1, cut in geo.norm(blocks):
        path = geo.OUT / f"tz2_w{w}_{geo.tag(b0, b1, cut)}.parquet"
        if path.exists():
            parts.append(pd.read_parquet(path).set_index("rid"))
            continue
        flag = echo_flag(D) if flag is None else flag
        p = block_scores(D, b0, b1, cut, w)
        f = zone_block(D, b0, b1, cut, w, p, flag)
        f.reset_index().to_parquet(path, index=False)
        parts.append(f)
    return pd.concat(parts)


def zone_teacher_feats(D, blocks, w=5):
    """Признаки учителя (tz{w}_*) для строк блоков в порядке geo.build_labels."""
    f = zone_all(D, blocks, w)
    return f[[c for c in f.columns if c.startswith(f"tz{w}_")]]


def zone_flag_feats(D, blocks):
    """Те же суммы по сырому флагу повтора пары (fz_*), созревание как у W=5."""
    f = zone_all(D, blocks, 5)
    return f[[c for c in f.columns if c.startswith("fz_")]]


def selfcheck(D, block, w=5, n=200, seed=0):
    """Прямой перебор для n случайных строк блока: tz_u_sum, tz_ui_n, fz_s_sum, tz_u_last_age, la_ui_n у строк зоны."""
    a = D.a
    b0, b1, cut = geo.norm([block])[0]
    f = zone_all(D, [block], w)
    p = block_scores(D, b0, b1, cut, w)
    flag = echo_flag(D)
    t_all, u, s, ui = a.t.values, a.u.values, a.s.values, a.ui.values
    rng = np.random.default_rng(seed)
    rows = rng.choice(np.flatnonzero((t_all >= b0) & (t_all < b1)), n, replace=False)
    bad = 0
    for r in rows:
        t = t_all[r]
        z = (t_all >= cut) & (t_all <= t - w - 1)
        mu, mui, ms = z & (u == u[r]), z & (ui == ui[r]), z & (s == s[r])
        exp = {f"tz{w}_u_sum": p[mu].sum(), f"tz{w}_ui_n": mui.sum(), "fz_s_sum": flag[ms].sum(),
               f"tz{w}_u_last_age": (t - t_all[mu].max()) if mu.any() else np.nan}
        for c, v in exp.items():
            got = f.at[r, c]
            if not (np.isclose(got, v, rtol=1e-4, atol=1e-3) or (np.isnan(got) and np.isnan(v))):
                bad += 1
                geo.log(f"  НЕ СОШЛОСЬ rid={r} {c}: {got} vs {v}")
    # продолжение строки зоны смотрит не дальше t' + w
    la = lookahead(D, w)
    zr = rng.choice(np.flatnonzero((t_all >= cut) & (t_all < b1)), n, replace=False)
    for r in zr:
        v = ((ui == ui[r]) & (t_all > t_all[r]) & (t_all <= t_all[r] + w)).sum()
        if la.at[r, "la_ui_n"] != v:
            bad += 1
            geo.log(f"  НЕ СОШЛОСЬ la_ui_n rid={r}: {la.at[r, 'la_ui_n']} vs {v}")
    geo.log(f"самопроверка {geo.tag(b0, b1, cut)} w={w}: {n} строк блока и {n} строк зоны, расхождений {bad}")
    return bad
