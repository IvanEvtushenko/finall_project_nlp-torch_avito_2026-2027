"""Сборка из лучшего поверх варианта s6 (весь train, свежие метки, наши признаки + входы команды без меток).

Проверяем три добавки, каждая по отдельности давала плюс: более длинное обучение, признак объявления на полных векторах,
первые 8 часов train как обучающие строки. XGBoost, 2 сида, кривая AUC до 800 деревьев, окна V8 и V.
Запуск: GEO_GEOM=g2f GEO_OUT=scratch/geo/out_full python scratch/geo/exp_combo.py
"""
import json
import sys
import traceback
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feats8
import final
import geo
import harness

tm = final.team_feats()
geo.log(f"входы команды без меток: {tm.shape[1]}")
G0 = [(b, b + 480, b) for b in range(480, 2880, 480)]
EARLY = [(0, 480, 0)]                       # первые 8 часов train: прошлого и меток у них нет
C, C3 = feats8.content_feats, feats8.content_feats3
RUNS = [
    ("сборка: база s6, до 800 деревьев", G0, [C]),
    ("сборка: + полные векторы", G0, [C, C3]),
    ("сборка: + первые 8 часов", EARLY + G0, [C]),
    ("сборка: + полные векторы + первые 8 часов", EARLY + G0, [C, C3]),
]
D = harness.data()
for name, blocks, bf in RUNS:
    harness.TRAIN = blocks
    try:
        res = harness.measure(D, name, block_feats=bf, static={"TM": tm}, folds=("V8", "V"), rounds=800)
        for fold, r in res.items():
            geo.log(f"  {name} {fold}: строк {r['n_train']}, кривая {json.dumps(r['auc'])}")
    except Exception:
        geo.log(f"  {name}: не посчиталось\n{traceback.format_exc()[-1200:]}")
