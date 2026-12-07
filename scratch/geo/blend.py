"""Смесь по рангам наших моделей в строгой постановке и файл прогноза.

Запуск: python scratch/geo/blend.py <тег>:<модель>[,<тег>:<модель>...] [--write имя_файла]
Веса равные. Метки val используются только для печати AUC на V8 и V (выбор между готовыми вариантами);
в прогноз для test они не попадают: ни калибровки, ни подбора весов по ним нет.
Ансамбль команды из research/final в смесь не идёт: в нём есть размер запроса (строки той же минуты).
Вероятность для файла: строки упорядочены по среднему рангу моделей, значения взяты из отсортированного среднего
прогноза тех же моделей (порядок от этого не меняется, шкала остаётся шкалой вероятности клика).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geo

ROOT = Path(__file__).resolve().parents[2]
names = sys.argv[1].split(",")
write = sys.argv[sys.argv.index("--write") + 1] if "--write" in sys.argv else None


def rk(x):
    return rankdata(x) / len(x)


def ours(fold):
    parts = []
    for n in names:
        tag, model = n.split(":")
        parts.append(pd.read_parquet(geo.OUT / f"pred_{tag}_{model}_{fold}.parquet").set_index("row_id").p.rename(n))
    return pd.concat(parts, axis=1)


lab = pd.read_parquet(geo.CACHE / "labels.parquet").set_index("rid").clicked
raw = pd.read_parquet(geo.CACHE / "raw.parquet", columns=["rid", "row_id"])
y = raw.assign(y=lab.reindex(raw.rid).values).set_index("row_id").y
for fold in ("V8", "V"):
    try:
        o = ours(fold)
    except FileNotFoundError:
        continue
    yy = y.reindex(o.index).values
    print(f"--- {fold}: n = {len(o)}")
    for n in names:
        print(f"  {n:16s} AUC {roc_auc_score(yy, o[n].values):.5f}")
    print(f"  {'среднее рангов':16s} AUC {roc_auc_score(yy, np.mean([rk(o[n].values) for n in names], axis=0)):.5f}")

if write:
    o = ours("TEST")
    sample = pd.read_csv(ROOT.parent / "final_project/data/raw/sample_submission.csv")
    o = o.reindex(sample.row_id)
    assert o.notna().all().all() and len(o) == len(sample)
    score = np.mean([rk(o[n].values) for n in names], axis=0)
    mean_p = np.sort(o.mean(axis=1).values)
    p = mean_p[np.argsort(np.argsort(score, kind="stable"), kind="stable")]
    out = pd.DataFrame({"row_id": sample.row_id.values, "click_probability": p})
    out.to_csv(geo.OUT / write, index=False)
    print("записан", geo.OUT / write, "| строк", len(out), "| диапазон", round(float(p.min()), 5), round(float(p.max()), 5),
          "| средний прогноз", round(float(p.mean()), 4))
