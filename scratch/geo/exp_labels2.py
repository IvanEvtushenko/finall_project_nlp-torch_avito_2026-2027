"""Замер feats7: группы признаков по прошлым меткам по отдельности и вместе (harness, XGBoost, 2 сида).
Запуск: python scratch/geo/exp_labels2.py "all@V8,E16,V;g5@V8;..." — группы через запятую (или all), после @ фолды.
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import feats7
import geo
import harness

D = harness.data()
feats7.audit(D)
t0 = time.time()
for name, fn in feats7.GROUPS.items():                  # признаки всех блоков заранее, в кеш
    for fold in ("V8", "E16", "V"):
        fn(D, harness.train_blocks(fold))
        fn(D, [harness.FOLDS[fold]])
geo.log("признаки готовы за", round(time.time() - t0), "с")
plan = sys.argv[1].split(";") if len(sys.argv) > 1 else list(feats7.GROUPS) + ["all"]
for item in plan:
    item, folds = item.split("@") if "@" in item else (item, "V8,E16,V")
    groups = list(feats7.GROUPS) if item == "all" else item.split(",")
    harness.measure(D, "f7 " + "+".join(groups) + " @" + folds, block_feats=[feats7.GROUPS[g] for g in groups],
                    folds=tuple(folds.split(",")))
