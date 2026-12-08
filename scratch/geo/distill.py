"""Дистилляция с привилегированными признаками: учитель видит свежие метки, ученик — только строгие признаки.

Учитель: XGBoost на строгих признаках + признаки меток по правилу online (метки строк с t' < t, все из train),
колонки с приставкой on_. Прогноз для обучающих строк вне фолда (GroupKFold по устройству, 5 фолдов).
Ученик: XGBoost на строгих признаках, цель (1 - lam) * y + lam * p_учителя. На проверочных строках учитель не применяется.
Обучающие блоки V8 и V совпадают (harness.TRAIN), поэтому один ученик меряется на обоих; у E16 свой учитель
только на блоках до 2400 (иначе учитель видел бы метки проверочного окна E16).

Запуск: python scratch/geo/distill.py [req] [cpu]
  req — учитель дополнительно видит req_* (размер своего запроса и соседи по запросу). Спорный вариант:
        ученику эти колонки не идут, но учитель смотрит на строки той же минуты.
  cpu — XGBoost на процессоре (3 потока), когда карта занята другими прогонами; база lam=0 тогда тоже на CPU.
  strict — только AUC строгой модели вне фолда на тех же строках (учитель берётся из кеша).
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import harness
import gbm_gpu
import geo

REQ = "req" in sys.argv[1:]
CPU = "cpu" in sys.argv[1:]
VAR = ("on_req" if REQ else "on") + ("_cpu" if CPU else "")
LAMS = (0.0, 0.5, 1.0, 0.3, 0.7)
SEEDS = (0, 1)
ROUNDS = 400
T_ROUNDS = 300
OUTJ = geo.OUT / f"distill_{VAR}.json"
PARAMS = dict(gbm_gpu.XGB, device="cpu", nthread=3) if CPU else gbm_gpu.XGB


def xgb_fit(Xtr, target, evals, seed, rounds):
    """Одно обучение; evals: {имя: (X, y)} -> {имя: {300: AUC, 400: AUC}} или прогноз, если y is None."""
    import contextlib
    import xgboost as xgb
    t0 = time.time()
    with (contextlib.nullcontext() if CPU else harness.gpu_slot()):
        t1 = time.time()
        dtr = xgb.QuantileDMatrix(Xtr, target, max_bin=PARAMS["max_bin"])
        m = xgb.train(dict(PARAMS, seed=seed), dtr, num_boost_round=rounds)
        out = {}
        for name, (X, y) in evals.items():
            d = xgb.QuantileDMatrix(X, ref=dtr)
            if y is None:
                out[name] = m.predict(d)
            else:
                out[name] = {k: float(roc_auc_score(y, m.predict(d, iteration_range=(0, k)))) for k in (300, 400)}
    geo.log(f"   обучение: очередь {t1 - t0:.0f} с, счёт {time.time() - t1:.0f} с")
    return out


def oof(X, y, groups, rounds=T_ROUNDS, seed=0):
    p = np.zeros(len(y))
    for k, (tr, te) in enumerate(GroupKFold(5).split(X, y, groups)):
        p[te] = xgb_fit(X.iloc[tr], y[tr], {"p": (X.iloc[te], None)}, seed, rounds)["p"]
    return p


def online(D, fold, rid):
    """Свежие признаки меток для обучающих строк: метки строк с t' < t (все такие строки в train)."""
    blocks = [(b0, b1) for b0, b1, _ in geo.norm(harness.train_blocks(fold))]
    assert max(b1 for _, b1 in blocks) <= 2880
    L = geo.build_labels(D.a, D.keys, blocks, "online")
    L = L.drop(columns=["b0", "cut", "lab_hours", "lab_prior", "t_from_b0"]).add_prefix("on_")
    assert L.index.is_unique and np.isin(rid, L.index.values).all()
    return L.loc[rid].reset_index(drop=True)


def req_feats(rid):
    S = pd.read_parquet(geo.OUT / "stream.parquet").set_index("rid")
    return S.loc[rid, [c for c in S.columns if c.startswith("req_")]].add_prefix("tq_").reset_index(drop=True)


def save(res):
    OUTJ.write_text(json.dumps(res, ensure_ascii=False, indent=1))


def prepare(D, folds, res):
    """Матрицы и прогноз учителя вне фолда для набора фолдов с одинаковыми обучающими строками."""
    mats = {f: harness.matrices(D, f) for f in folds}
    Xtr, ytr, rid_tr = mats[folds[0]][:3]
    for f in folds[1:]:
        assert (mats[f][2] == rid_tr).all()
    a = D.a
    assert a.t.values[rid_tr].max() < 2880 and not np.isnan(ytr).any()
    groups = a.u.values[rid_tr]
    T = pd.concat([Xtr, online(D, folds[0], rid_tr)] + ([req_feats(rid_tr)] if REQ else []), axis=1)
    key = "+".join(folds)
    geo.log(f"{key}: строк {len(Xtr)}, строгих колонок {Xtr.shape[1]}, у учителя {T.shape[1]}")
    cache = geo.OUT / f"distill_teacher_{VAR}_{key}.parquet"
    if cache.exists():
        pt = pd.read_parquet(cache).p.values
    else:
        pt = oof(T, ytr, groups)
        pd.DataFrame({"rid": rid_tr, "p": pt.astype("float32")}).to_parquet(cache, index=False)
    r = res.setdefault(key, {"n_train": int(len(Xtr))})
    r["teacher_oof_auc"] = roc_auc_score(ytr, pt)
    geo.log(f"{key}: учитель вне фолда AUC {r['teacher_oof_auc']:.5f}")
    save(res)
    return dict(key=key, folds=folds, Xtr=Xtr, ytr=ytr, groups=groups, pt=pt,
                evals={f: (mats[f][3], mats[f][4]) for f in folds})


def student(c, lam, seed, res):
    r = res[c["key"]].setdefault("student", {})
    out = xgb_fit(c["Xtr"], (1 - lam) * c["ytr"] + lam * c["pt"], c["evals"], seed, ROUNDS)
    for f in c["folds"]:
        r.setdefault(f, {}).setdefault(str(lam), {})[str(seed)] = out[f]
        geo.log(f"{VAR} lam={lam:.1f} сид {seed} {f:3s} AUC@300/400 = {out[f][300]:.5f} / {out[f][400]:.5f}")
    save(res)


def strict_oof(c, res):
    r = res[c["key"]]
    ps = oof(c["Xtr"], c["ytr"], c["groups"])
    r["strict_oof_auc"] = roc_auc_score(c["ytr"], ps)
    geo.log(f"{c['key']}: строгая вне фолда AUC {r['strict_oof_auc']:.5f} против учителя {r['teacher_oof_auc']:.5f}")
    save(res)


def main():
    D = harness.data()
    res = json.loads(OUTJ.read_text()) if OUTJ.exists() else {}
    if "strict" in sys.argv[1:]:                   # только сравнение учителя со строгой моделью вне фолда
        for folds in (("V8", "V"), ("E16",)):
            strict_oof(prepare(D, folds, res), res)
        return
    v = prepare(D, ("V8", "V"), res)
    for lam in (0.0, 0.5):
        student(v, lam, 0, res)
    e = prepare(D, ("E16",), res)
    for lam in (0.0, 0.5):
        student(e, lam, 0, res)
    for c in (v, e):                               # остальные lam на первом сиде, потом второй сид
        for lam in (1.0, 0.3, 0.7):
            student(c, lam, 0, res)
    for c in (v, e):
        for lam in LAMS:
            student(c, lam, 1, res)
    if not REQ:
        for c in (v, e):
            strict_oof(c, res)


if __name__ == "__main__":
    main()
