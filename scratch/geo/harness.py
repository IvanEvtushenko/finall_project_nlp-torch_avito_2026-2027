"""Единый замер новых признаков в строгой постановке.

Правила организаторов (нарушение = дисквалификация):
  1) никаких показов позже текущей строки;
  2) никаких строк той же минуты, включая строки своего запроса (в run.Data колонки req_* выброшены);
  3) val не участвует в обучении: обучающие строки только из train, метки val не идут и в счётчики кликов.
Геометрия g2 (по умолчанию): блок = (начало, конец, граница известных меток). У test граница меток = конец train
(минута 2880), отставание меток 16–24 часа. Обучающие блоки повторяют это: (1440,1920,480), (1920,2400,960), (2400,2880,1440).

Фолды:
  V8  — val 08:00–16:00 (минуты 3360–3840), метки известны до 2400: то же отставание 16–24 ч, что у test. ГЛАВНЫЙ;
  E16 — вечер 20.10 (2400–2880), метки до 1440, обучение на блоках до 2400: те же часы суток, что у test, но мало строк;
  V   — весь val, метки до 2880 (отставание 0–16 ч): справочно.
Прирост считаем настоящим от +0,001 на V8 в среднем по двум сидам и не отрицательным на E16.

Пример:
    import harness
    D = harness.data()
    harness.measure(D, "база")
    harness.measure(D, "+мои", block_feats=[my_block_feats])        # my_block_feats(D, blocks) -> DataFrame по rid
    harness.measure(D, "+мои статичные", static={"X": frame})       # frame с индексом rid, не зависит от блока
Любой свой расчёт на карте оборачивай в `with harness.gpu_slot():` — карту делят несколько прогонов.
"""
import contextlib
import fcntl
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("GEO_GEOM", "g2")
import feats2
import feats3
import final
import gbm_gpu
import geo
import run

GEOM = final.GEOM
FOLDS = dict(run.FOLDS)
if GEOM == "g3":
    FOLDS["E16"] = (2400, 2880, 1440, 1440)
    TRAIN = None
else:
    FOLDS["E16"] = (2400, 2880, 1440) if GEOM != "g1" else (2400, 2880, 2400)
    TRAIN = final.TRAIN_BLOCKS
BASE = ("A", "S", "L", "H")
DROP = ["lab_hours", "lab_prior"]


@contextlib.contextmanager
def gpu_slot(slots=None):
    """Очередь на карту: одновременно считают не больше двух процессов (карта 12 ГБ, прогонов много).
    Число мест можно поднять переменной GEO_GPU_SLOTS."""
    slots = slots or int(os.environ.get("GEO_GPU_SLOTS", "2"))
    handles = [open(f"/tmp/geo_gpu_{k}.lock", "w") for k in range(slots)]
    got = None
    while got is None:
        for h in handles:
            try:
                fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
                got = h
                break
            except BlockingIOError:
                continue
        if got is None:
            time.sleep(1.0)
    try:
        yield
    finally:
        fcntl.flock(got, fcntl.LOCK_UN)
        for h in handles:
            h.close()


def graph_item(D, blocks):
    return feats3.graph_feats(D, blocks)[list(feats3.ITEM)]


def data():
    D = run.Data()
    D.add("H", feats2.history_feats(D.a))
    return D


def train_blocks(fold):
    """Обучающие блоки фолда: для E16 только те, что кончаются до начала проверочного окна."""
    if GEOM == "g3":
        return final.g3_blocks(FOLDS[fold][2], end=2400 if fold == "E16" else 2880)
    return [b for b in TRAIN if b[1] <= FOLDS[fold][0]] if fold == "E16" else TRAIN


def matrices(D, fold, block_feats=(), static=None, base_graph=True):
    """(Xtr, ytr, rid_tr, Xte, yte, rid_te) для фолда; static: {имя: DataFrame по rid}."""
    for name, frame in (static or {}).items():
        D.add(name, frame)
    use = BASE + tuple(static or {})
    bf = ([graph_item] if base_graph else []) + list(block_feats)
    Xtr, ytr, rid_tr, _ = D.matrix(train_blocks(fold), use=use, block_feats=bf)
    Xte, yte, rid_te, _ = D.matrix([FOLDS[fold]], use=use, block_feats=bf, purge=False)
    for name in (static or {}):
        D.extra.pop(name)
    drop = [c for c in DROP if c in Xtr.columns]
    return Xtr.drop(columns=drop), ytr, rid_tr, Xte.drop(columns=drop), yte, rid_te


def measure(D, name, block_feats=(), static=None, folds=("V8", "E16", "V"), seeds=(0, 1), rounds=400, base_graph=True,
            weight_fn=None):
    """XGBoost на GPU, AUC на 200, 300 и 400 деревьях. Печатает строку и дописывает в out/harness_<геометрия>.json."""
    res = {}
    for fold in folds:
        Xtr, ytr, rid_tr, Xte, yte, _ = matrices(D, fold, block_feats, static, base_graph)
        with gpu_slot():
            curves = [gbm_gpu.fit_xgb(Xtr, ytr, Xte, yte, rounds, s, True)[1] for s in seeds]
        mean = {k: float(np.mean([c[k] for c in curves])) for k in curves[0]}
        res[fold] = {"n_train": int(len(Xtr)), "n_eval": int(len(Xte)), "cols": int(Xtr.shape[1]),
                     "auc": {str(k): round(v, 5) for k, v in mean.items()},
                     "by_seed_300": [round(c[300], 5) for c in curves]}
        geo.log(f"{name:28s} {fold:3s} колонок {Xtr.shape[1]:3d}  AUC@200/300/400 = "
                f"{mean[200]:.5f} / {mean[300]:.5f} / {mean[400]:.5f}   по сидам@300 {res[fold]['by_seed_300']}")
    path = geo.OUT / f"harness_{GEOM}.json"
    allres = json.loads(path.read_text()) if path.exists() else {}
    allres[name] = res
    path.write_text(json.dumps(allres, ensure_ascii=False, indent=1))
    return res


if __name__ == "__main__":
    measure(data(), "база")
