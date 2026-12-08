"""Бустинги на GPU по готовым матрицам mat_<тег>_*: XGBoost и CatBoost. Процессор занят, поэтому деревья считаем на карте.

Запуск: python scratch/geo/gbm_gpu.py <тег> <xgb|cat> [search]
С search: кривая AUC по числу деревьев на V и T3 (TEST не трогается). Без search: фиксированное число деревьев,
среднее сидов -> out/pred_<тег>_<модель>_{V,T3,TEST}.parquet.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

OUT = Path(os.environ.get("GEO_OUT", Path(__file__).resolve().parent / "out"))   # как в geo.py
SEEDS = (0, 1, 2)
DROP = ["lab_hours", "lab_prior"]
XGB = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", device="cuda", eta=0.03, max_depth=7,
           min_child_weight=40, subsample=0.8, colsample_bytree=0.4, reg_lambda=30.0, max_bin=256, nthread=3)
CAT = dict(learning_rate=0.05, depth=7, l2_leaf_reg=30.0, border_count=128, task_type="GPU", devices="0", thread_count=3,
           verbose=0)
ROUNDS = {"xgb": 500, "cat": 1000}      # выбирается по search, для TEST умножается на 1.15 (обучающих строк больше)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def load(tag, fold):
    tr = pd.read_parquet(OUT / f"mat_{tag}_{fold}_train.parquet")
    ev = pd.read_parquet(OUT / f"mat_{tag}_{fold}_eval.parquet")
    feats = [c for c in tr.columns if c != "y" and c not in DROP]
    return tr[feats], tr.y.values, ev[feats], ev.y.values, ev[["rid", "row_id"]]


def fit_xgb(Xtr, ytr, Xte, yte, rounds, seed, search):
    import xgboost as xgb
    dtr = xgb.QuantileDMatrix(Xtr, ytr, max_bin=XGB["max_bin"])
    dte = xgb.QuantileDMatrix(Xte, ref=dtr)
    m = xgb.train(dict(XGB, seed=seed), dtr, num_boost_round=rounds)
    curve = {}
    if search:
        for k in range(100, rounds + 1, 100):
            curve[k] = float(roc_auc_score(yte, m.predict(dte, iteration_range=(0, k))))
    return m.predict(dte), curve


def fit_cat(Xtr, ytr, Xte, yte, rounds, seed, search):
    from catboost import CatBoostClassifier, Pool
    cats = [c for c in Xtr.columns if c.endswith("_code")]

    def prep(X):
        X = X.copy()
        for c in cats:
            X[c] = X[c].fillna(-1).astype(np.int32).astype(str)
        return X
    ptr, pte = Pool(prep(Xtr), ytr, cat_features=cats), Pool(prep(Xte), cat_features=cats)
    m = CatBoostClassifier(iterations=rounds, random_seed=seed, **CAT).fit(ptr)
    curve = {}
    if search:
        for k in range(200, rounds + 1, 200):
            curve[k] = float(roc_auc_score(yte, m.predict_proba(pte, ntree_end=k)[:, 1]))
    return m.predict_proba(pte)[:, 1], curve


def main():
    tag, kind = sys.argv[1], sys.argv[2]
    search = "search" in sys.argv
    fit = fit_xgb if kind == "xgb" else fit_cat
    res = {}
    folds = os.environ.get("GEO_FOLDS", "V,V8,TEST").split(",")
    for fold in ([f for f in folds if f != "TEST"] if search else folds):
        Xtr, ytr, Xte, yte, meta = load(tag, fold)
        rounds = int(ROUNDS[kind] * (2.0 if search else 1.0))   # обучение для всех фолдов одно: только train
        preds = []
        for seed in (SEEDS[:1] if search else SEEDS):
            p, curve = fit(Xtr, ytr, Xte, yte, rounds, seed, search)
            preds.append(p)
            if search:
                res[fold] = curve
                log(kind, fold, {k: round(v, 5) for k, v in curve.items()})
            elif fold != "TEST":
                log(kind, fold, "сид", seed, "AUC", round(float(roc_auc_score(yte, p)), 5))
        if not search:
            p = np.mean(preds, axis=0)
            meta.assign(p=p.astype("float32")).to_parquet(OUT / f"pred_{tag}_{kind}_{fold}.parquet", index=False)
            if fold != "TEST":
                res[fold] = float(roc_auc_score(yte, p))
                log(kind, fold, "среднее сидов AUC", round(res[fold], 5))
    (OUT / f"gbm_{tag}_{kind}{'_search' if search else ''}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
