"""Круг улучшений поверх варианта s6 (весь train, наши признаки + входы команды без меток). XGBoost, 2 сида, V8 и V.

1) состав обучающих строк: к свежим меткам добавить те же строки с состаренными (у test отставание 16–24 ч);
2) веса строк: ближе к test по времени или по часам суток;
3) настройки под вдвое больший train.
Запуск: GEO_GEOM=g2f GEO_OUT=scratch/geo/out_full python scratch/geo/exp_improve.py
"""
import sys
import traceback
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feats8
import final
import gbm_gpu
import geo
import harness

G0 = [(b, b + 480, b) for b in range(480, 2880, 480)]
G8 = [(b, b + 480, b - 480) for b in range(960, 2880, 480)]
G16 = [(b, b + 480, b - 960) for b in range(1440, 2880, 480)]
SEEDS, FOLDS = (0, 1), ("V8", "V")
tm = final.team_feats()
D = harness.data()


def fit(Xtr, ytr, Xte, yte, seed, params=None, rounds=600, w=None):
    import xgboost as xgb
    p = dict(gbm_gpu.XGB, seed=seed)
    p.update(params or {})
    with harness.gpu_slot():
        dtr = xgb.QuantileDMatrix(Xtr, ytr, weight=w, max_bin=p["max_bin"])
        dte = xgb.QuantileDMatrix(Xte, ref=dtr)
        m = xgb.train(p, dtr, num_boost_round=rounds)
        return {k: float(roc_auc_score(yte, m.predict(dte, iteration_range=(0, k)))) for k in range(300, rounds + 1, 100)}


def run(name, mats, **kw):
    try:
        for fold in FOLDS:
            Xtr, ytr, rid, Xte, yte = mats[fold]
            w = kw["wfn"](D.a.t.values[rid]) if "wfn" in kw else None
            curves = [fit(Xtr, ytr, Xte, yte, s, kw.get("params"), kw.get("rounds", 600), w) for s in SEEDS]
            mean = {k: round(float(np.mean([c[k] for c in curves])), 5) for k in curves[0]}
            geo.log(f"{name:44s} {fold:3s} строк {len(Xtr):8d}  {mean}")
    except Exception:
        geo.log(f"{name}: не посчиталось\n{traceback.format_exc()[-800:]}")


def matrices(blocks):
    harness.TRAIN = blocks
    out = {}
    for fold in FOLDS:
        Xtr, ytr, rid, Xte, yte, _ = harness.matrices(D, fold, [feats8.content_feats], {"TM": tm})
        out[fold] = (Xtr, ytr, rid, Xte, yte)
    return out


M = matrices(G0)
run("контроль: весь train, свежие метки", M)
run("вес: затухание назад во времени, сутки", M, wfn=lambda t: np.exp((t - 2880) / 1440.0))
run("вес: часы 16–24 вдвое", M, wfn=lambda t: np.where((t % 1440) >= 960, 2.0, 1.0))
run("глубина 9, лист от 80", M, params=dict(max_depth=9, min_child_weight=80))
run("шаг 0,02, 900 деревьев", M, params=dict(eta=0.02), rounds=900)
run("доля колонок 0,25", M, params=dict(colsample_bytree=0.25))
del M
run("строки: свежие + состаренные 16–24 ч", matrices(G0 + G16))
run("строки: три отставания", matrices(G0 + G8 + G16))
