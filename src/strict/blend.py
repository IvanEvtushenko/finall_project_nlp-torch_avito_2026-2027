"""Смесь по рангам моделей в строгой постановке и файл прогноза.

Перенесено из scratch/geo/blend.py без изменения логики; состав смеси — blend в конфиге, шаблон — sample_submission.csv
из paths.raw. Веса задаёт конфиг: список моделей — равные веса, словарь {модель: вес} — заданные. Метки val
используются только для печати AUC на V8 и V; в прогноз для test они не попадают: ни калибровки, ни подгонки весов
по ним в коде нет.
Вероятность для файла: строки упорядочены по среднему рангу моделей, значения взяты из отсортированного среднего
прогноза тех же моделей (порядок от этого не меняется, шкала остаётся шкалой вероятности клика).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from . import geo


def rk(x):
    return rankdata(x) / len(x)


def ours(dirs, fold):
    parts = []
    for n, d in dirs.items():
        parts.append(pd.read_parquet(Path(d) / f"pred_{fold}.parquet").set_index("row_id").p.rename(n))
    return pd.concat(parts, axis=1)


def blend(dirs, windows, raw_dir, submission, weights=None):
    """dirs: {модель: папка этапа с pred_<окно>.parquet}; weights: {модель: вес}, None — равные веса. AUC моделей и
    смеси на окнах с метками; файл прогноза по окну TEST. Возвращает {окно: {модель: AUC}}."""
    names = list(dirs)
    w = np.array([1.0 if weights is None else float(weights[n]) for n in names])
    w = w / w.sum()
    print("веса смеси:", {n: round(float(x), 4) for n, x in zip(names, w)}, flush=True)
    if weights is None:      # равные веса считаются прежними формулами: файл прогноза совпадает с прежним побайтно
        avg_rank = lambda o: np.mean([rk(o[n].values) for n in names], axis=0)
        avg_prob = lambda o: o.mean(axis=1).values
    else:
        avg_rank = lambda o: np.average([rk(o[n].values) for n in names], axis=0, weights=w)
        avg_prob = lambda o: np.average(o[names].values, axis=1, weights=w)
    lab = pd.read_parquet(geo.CACHE / "labels.parquet").set_index("rid").clicked
    raw = pd.read_parquet(geo.CACHE / "raw.parquet", columns=["rid", "row_id"])
    y = raw.assign(y=lab.reindex(raw.rid).values).set_index("row_id").y
    res = {}
    for fold in windows:
        if fold == "TEST":
            continue
        o = ours(dirs, fold)
        yy = y.reindex(o.index).values
        res[fold] = {"n": int(len(o))}
        print(f"--- {fold}: n = {len(o)}")
        for n in names:
            res[fold][n] = float(roc_auc_score(yy, o[n].values))
            print(f"  {n:16s} AUC {res[fold][n]:.5f}")
        res[fold]["blend"] = float(roc_auc_score(yy, avg_rank(o)))
        print(f"  {'среднее рангов':16s} AUC {res[fold]['blend']:.5f}", flush=True)

    o = ours(dirs, "TEST")
    sample = pd.read_csv(Path(raw_dir) / "sample_submission.csv")
    o = o.reindex(sample.row_id)
    assert o.notna().all().all() and len(o) == len(sample)
    score = avg_rank(o)
    mean_p = np.sort(avg_prob(o))
    p = mean_p[np.argsort(np.argsort(score, kind="stable"), kind="stable")]
    out = pd.DataFrame({"row_id": sample.row_id.values, "click_probability": p})
    Path(submission).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(submission, index=False)
    print("записан", submission, "| строк", len(out), "| диапазон", round(float(p.min()), 5), round(float(p.max()), 5),
          "| средний прогноз", round(float(p.mean()), 4), flush=True)
    res["weights"] = {n: float(x) for n, x in zip(names, w)}
    res["submission"] = {"path": str(submission), "rows": int(len(out)), "nan": int(out.click_probability.isna().sum()),
                         "same_order_as_sample": bool((out.row_id.values == sample.row_id.values).all())}
    return res
