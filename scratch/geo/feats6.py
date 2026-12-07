"""Шестая очередь: версии накопленных счётчиков, которые не растут с длиной истории.

Зачем. Обучающие блоки (1440..2880, граница меток 480..1440) видят ленту за 24–48 ч и метки за 8–24 ч,
test (3840..4320, граница 2880) — ленту за 64–72 ч и метки за 48 ч. Все суммы «с начала данных» в test больше,
чем видела модель (см. exp_drift.py). Здесь те же величины в окне фиксированной длины, доли и нормировки.

Правила:
  1) показы — только строки с t' < t (Key.wsum(cs, t - w, t)); суррогаты клика прошлых строк — как в geo.stream;
  2) строк той же минуты нет: окно кончается на t (не включая), суррогат повтора — только у строк с t' < t - ECHO;
  3) метки — только y известна, t' < cut, сессия кончилась до cut (как geo.label_feats); cut у test = 2880,
     у обучающих блоков 480..1440, у V8 2400. Метки val нигде здесь не участвуют для обучающих строк.

drift_feats(D, blocks) — функция для harness (block_feats). DRIFT — колонки базы, которые дрейфуют.
Запуск: python scratch/geo/feats6.py  — замер вариантов add / repl / drop на V8, E16, V.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geo

DAY, BLOCK, ECHO = geo.DAY, geo.BLOCK, geo.ECHO

# колонки базы с суммами «с начала данных» (лента, метки, граф)
_K8 = ("i", "u", "ui", "uc", "us", "ub", "brand", "sub")
DRIFT = (
    ["u_before", "ui_before", "uc_before", "us_before", "ub_before", "i_before",
     "u_age", "u_sess_before", "u_rows_per_sess", "u_echo", "i_echo", "uc_echo", "u_dup", "i_dup", "uc_dup"]
    + [f"{k}_{s}" for k in _K8 for s in ("n", "clk", "ctr")]          # суммы меток и доли с prior границы при n = 0
    + ["ui_noclk", "i_ctr24", "u_ctr24", "brand_ctr24", "sub_ctr24", "i_ctr8", "u_ctr8",
       "i_n_ph", "u_n_ph", "brand_n_ph", "sub_n_ph", "brand_n24", "sub_n24"]
    + [f"{k}_since_{s}" for k in ("u", "ui", "uc", "us", "i") for s in ("clk", "lab")]
    + ["g_pop", "g_nb", "g_nb_n"]
)
# доли кликов с prior своей границы при n = 0 (ui_ctr — главный признак различения train и V8); *_lift их заменяют
CTR = [f"{k}_ctr" for k in _K8] + ["i_ctr24", "u_ctr24", "brand_ctr24", "sub_ctr24", "i_ctr8", "u_ctr8"]


# ----------------------------------------------------------------- лента: окна до текущей минуты
def stream_win(D):
    if hasattr(D, "_sw"):
        return D._sw
    path = geo.OUT / "drift_stream.parquet"
    if path.exists():
        D._sw = pd.read_parquet(path).set_index("rid")
        return D._sw
    a, keys = D.a, D.keys
    t = a.t.values
    ones = np.ones(len(a))
    c1 = {nm: keys[nm].cs(ones) for nm in ("u", "ui", "uc", "us", "ub", "i")}
    F = {}
    for nm, ws in (("u", (DAY,)), ("ui", (BLOCK, DAY)), ("uc", (BLOCK, DAY)), ("us", (DAY,)), ("ub", (DAY,))):
        for w in ws:
            F[f"{nm}_w{w}"] = keys[nm].wsum(c1[nm], t - w, t)
    # суррогаты клика прошлых строк (как в geo.stream), но в окне суток
    Kui = keys["ui"]
    nxt = Kui.next_t(t + 1)
    echo = ((nxt - t) <= ECHO).astype(float)
    same_min = Kui.wsum(c1["ui"], t, t + 1)
    req_item_dup = a.groupby(["r", "i"], sort=False).rid.transform("size").values
    dup = (same_min > req_item_dup).astype(float)
    for nm in ("u", "i", "uc"):
        K = keys[nm]
        mat = K.wsum(c1[nm], t - DAY, t - ECHO)
        e = K.wsum(K.cs(echo), t - DAY, t - ECHO)
        d = K.wsum(K.cs(dup), t - DAY, t)
        n = K.wsum(c1[nm], t - DAY, t)
        F[f"{nm}_echo24"] = e
        F[f"{nm}_echo24_share"] = np.where(mat > 0, e / np.maximum(mat, 1), np.nan)
        F[f"{nm}_dup24"] = d
        F[f"{nm}_dup24_share"] = np.where(n > 0, d / np.maximum(n, 1), np.nan)
    # устройство: возраст и сессии в окне суток
    first = a.groupby("u").t.transform("min").values
    F["u_age24"] = np.minimum(t - first, DAY).astype(float)
    ss = a.drop_duplicates("s")[["s", "u", "s_start"]]
    Ks = geo.Key(ss.u.values, ss.s_start.values)
    cs = Ks.cs(np.ones(len(ss)))
    sess24 = pd.Series(Ks.wsum(cs, ss.s_start.values - DAY, ss.s_start.values), index=ss.s.values)
    F["u_sess24"] = sess24.reindex(a.s.values).values
    s_before = keys["s"].wsum(keys["s"].cs(ones), 0, t)
    F["u_rows_per_sess24"] = F["u_w1440"] / np.maximum(F["u_sess24"] + (s_before > 0), 1)
    # нормировка на длину накопленной истории: показов в час
    i_before = keys["i"].wsum(c1["i"], 0, t)
    F["i_before_ph"] = i_before / np.maximum(t, 60) * 60.0
    u_before = keys["u"].wsum(c1["u"], 0, t)
    F["u_before_ph"] = u_before / np.maximum(t - first, 60) * 60.0
    out = pd.DataFrame(F, index=a.rid.values).astype("float32")
    out.index.name = "rid"
    out.reset_index().to_parquet(path, index=False)
    D._sw = out
    return out


# ----------------------------------------------------------------- метки: окна до границы cut
def lab_win(D, b0, b1, cut):
    path = geo.OUT / f"drift_lab_{geo.tag(b0, b1, cut)}.parquet"
    if path.exists():
        return pd.read_parquet(path).set_index("rid")
    a, keys = D.a, D.keys
    t_all = a.t.values
    rows = np.flatnonzero((t_all >= b0) & (t_all < b1))
    t = t_all[rows]
    elig = a.y.notna().values & (t_all < cut) & (a.s_end.values < cut)
    nv = elig.astype(np.float64)
    yv = np.where(elig, a.y.fillna(0).values, 0.0)
    prior = yv.sum() / max(nv.sum(), 1)
    alpha = dict(geo.LAB)
    t_lab = t_all[elig]
    F = {}
    for nm in ("i", "u", "ui", "uc", "us", "ub", "brand", "sub"):
        K = keys[nm]
        cn, cy = K.cs(nv), K.cs(yv)
        for w, tag in ((cut + 1, ""), (DAY, "24"), (BLOCK, "8")):
            n = K.wsum(cn, cut - w, cut, rows)
            c = K.wsum(cy, cut - w, cut, rows)
            # доля кликов относительно общей доли: у *_ctr при n = 0 значение = prior, а prior свой у каждой границы
            if tag:                                    # {nm}_lift по всей истории уже есть в базе
                F[f"{nm}_lift{tag}"] = (c + prior * alpha[nm]) / (n + alpha[nm]) / max(prior, 1e-6)
            if nm in ("i", "brand", "sub"):            # доля строк ключа среди всех известных меток окна
                tot = max(int(((t_lab >= cut - w) & (t_lab < cut)).sum()), 1)
                F[f"{nm}_nsh{tag}"] = n / tot * 1e4
            if nm in ("i", "u") and tag:               # n24, n8 уже есть в базе
                F[f"{nm}_clk{tag}"] = c
            elif nm in ("ui", "uc", "us", "ub") and tag:
                F[f"{nm}_n{tag}"] = n
                F[f"{nm}_clk{tag}"] = c
        if nm in ("u", "ui", "uc", "us", "i"):        # давность последнего клика и метки, только в окне суток
            for kind, m in (("clk", yv > 0), ("lab", elig)):
                lt = K.last_t(K.last(m), cut, rows)
                F[f"{nm}_since_{kind}24"] = np.where(lt >= cut - DAY, t - lt, np.nan)
    F["ui_noclk24"] = F["ui_n24"] - F["ui_clk24"]
    # граф: нормировка на число устройств в графе и на число известных меток
    import feats3
    gb = feats3.graph_base(D)
    ndev = int(np.unique(gb["pu"][gb["fmin"][gb["pu"]] < b0]).size)
    g = feats3.graph_feats(D, [(b0, b1, cut)])
    F["g_nb_rel"] = np.expm1(g.g_nb.values) / max(ndev, 1) * 1e4
    F["g_nb_n_rel"] = np.expm1(g.g_nb_n.values) / max(nv.sum(), 1) * 1e4
    out = pd.DataFrame(F, index=a.rid.values[rows]).astype("float32")
    out.index.name = "rid"
    out.reset_index().to_parquet(path, index=False)
    return out


def drift_feats(D, blocks):
    sw = stream_win(D)
    parts = []
    for b0, b1, cut in geo.norm(blocks):
        lw = lab_win(D, b0, b1, cut)
        parts.append(pd.concat([sw.loc[lw.index], lw], axis=1))
    return pd.concat(parts)


# ----------------------------------------------------------------- замер
def main():
    import gbm_gpu
    import harness
    D = harness.data()
    variants = os.environ.get("F6_VARIANTS", "add,repl,drop,base").split(",")
    folds = os.environ.get("F6_FOLDS", "V8,E16,V").split(",")
    path = geo.OUT / "feats6.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    mats = {}
    for fold in folds:     # сначала все матрицы на процессоре, потом одно занятие карты на все обучения
        Xtr, ytr, _, Xte, yte, _ = harness.matrices(D, fold, block_feats=[drift_feats])
        assert Xtr.columns.is_unique
        mats[fold] = (Xtr, ytr, Xte, yte)
    new_all = set(drift_feats(D, [harness.FOLDS["V8"]]).columns)
    with harness.gpu_slot():
        geo.log("карта получена")
        for v in variants:
            for fold in folds:
                Xtr, ytr, Xte, yte = mats[fold]
                new = [c for c in Xtr.columns if c in new_all]
                drift = [c for c in DRIFT if c in Xtr.columns]
                spec = {"base": new, "add": [], "repl": drift, "drop": drift + new, "ctr": new + CTR}
                cols = [c for c in Xtr.columns if c not in set(spec[v])]
                curves = [gbm_gpu.fit_xgb(Xtr[cols], ytr, Xte[cols], yte, 400, s, True)[1] for s in (0, 1)]
                m = {k: float(np.mean([c[k] for c in curves])) for k in curves[0]}
                res.setdefault(v, {})[fold] = {"cols": len(cols), "auc300": round(m[300], 5), "auc400": round(m[400], 5),
                                               "by_seed_300": [round(c[300], 5) for c in curves]}
                geo.log(f"{v:5s} {fold:3s} колонок {len(cols):3d}  AUC@300 {m[300]:.5f}  @400 {m[400]:.5f}  "
                        f"по сидам {res[v][fold]['by_seed_300']}")
                path.write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
