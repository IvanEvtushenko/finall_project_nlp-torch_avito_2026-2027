"""Вклад профиля интереса устройства (feats4.interest_feats) поверх A+S+L+H+T + 6 объявленческих колонок графа.

Фолды V и T3, XGBoost на GPU (gbm_gpu.XGB), 500 деревьев, AUC на 300 и 500, два сида. Матрица фолда собирается один раз
со всеми колонками, варианты берут подмножество колонок.
Запуск: python scratch/geo/exp_interest.py [варианты через запятую]
"""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feats2
import feats3
import feats4
import gbm_gpu
import geo
import run
import teacher

D = run.Data()
D.add("H", feats2.history_feats(D.a))
D.add("T", teacher.teacher_feats(D))
USE = ("A", "S", "L", "H", "T")
BF = [lambda D_, bl: feats3.graph_feats(D_, bl)[list(feats3.ITEM)],
      lambda D_, bl: feats4.interest_feats(D_, bl)]
TRAIN = {"V": geo.layout(480, 2400), "T3": geo.layout(480, 1920)}
VARIANTS = {
    "base": [],
    "+all": feats4.COLS,
    "+clk": feats4.G_CLK,
    "+tp": feats4.G_TP,
    "+seen": feats4.G_SEEN,
}
want = sys.argv[1].split(",") if len(sys.argv) > 1 else list(VARIANTS)
SEEDS = (0, 1)

M = {}
for fold in ("V", "T3"):
    Xtr, ytr, _, _ = D.matrix(TRAIN[fold], use=USE, block_feats=BF)
    Xte, yte, _, _ = D.matrix([run.FOLDS[fold]], use=USE, block_feats=BF, purge=False)
    Xtr, Xte = Xtr.drop(columns=gbm_gpu.DROP), Xte.drop(columns=gbm_gpu.DROP)
    M[fold] = (Xtr, ytr, Xte, yte)
    geo.log(fold, "train", Xtr.shape, "eval", Xte.shape)
    print(Xte[feats4.COLS].describe().T[["count", "mean", "std", "min", "max"]].round(3).to_string(), flush=True)
base_cols = [c for c in M["V"][0].columns if c not in feats4.COLS]


def train(Xtr, ytr, Xte, yte, seed):
    import xgboost as xgb
    for attempt in range(20):
        try:
            dtr = xgb.QuantileDMatrix(Xtr, ytr, max_bin=gbm_gpu.XGB["max_bin"])
            dte = xgb.QuantileDMatrix(Xte, ref=dtr)
            m = xgb.train(dict(gbm_gpu.XGB, seed=seed), dtr, num_boost_round=500)
            r = {k: float(roc_auc_score(yte, m.predict(dte, iteration_range=(0, k)))) for k in (300, 500)}
            del m, dtr, dte
            gc.collect()
            return r
        except xgb.core.XGBoostError as e:
            if "memory" not in str(e).lower():
                raise
            geo.log("  карта занята, жду 30 с")
            gc.collect()
            time.sleep(30)
    raise RuntimeError("карта так и не освободилась")


path = geo.OUT / "exp_interest.json"
res = json.loads(path.read_text()) if path.exists() else {}
for name in want:
    cols = base_cols + list(VARIANTS[name])
    for fold in ("V", "T3"):
        Xtr, ytr, Xte, yte = M[fold]
        for seed in SEEDS:
            key = f"{name}/{fold}/s{seed}"
            if key in res:
                continue
            r = train(Xtr[cols], ytr, Xte[cols], yte, seed)
            res[key] = dict(auc300=r[300], auc500=r[500], ncol=len(cols))
            geo.log(key, {k: round(v, 5) for k, v in r.items()}, "колонок", len(cols))
            path.write_text(json.dumps(res, indent=1))
for k, v in res.items():
    print(k, round(v["auc300"], 5), round(v["auc500"], 5), v["ncol"])
