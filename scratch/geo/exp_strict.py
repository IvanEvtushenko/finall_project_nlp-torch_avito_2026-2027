"""Строгий замер учителя: на проверочном окне учитель обучен только на метках до его начала.

Обычный учитель видит все метки train и val (для прогноза на test это законно: они известны). Но при проверке на val
и на вечере 20.10 он тем самым видел метки проверочного окна у других устройств. Здесь это убрано.
Запуск: python scratch/geo/exp_strict.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feats2
import gbm_gpu
import geo
import run
import teacher

D = run.Data()
D.add("H", feats2.history_feats(D.a))
TRAIN = {"V": geo.layout(480, 2400), "T3": geo.layout(480, 1920)}
res = {}
for fold in ("T3", "V"):
    cut = run.FOLDS[fold][0]
    for name, feats in (("учитель на всех метках", teacher.teacher_feats(D)),
                        ("учитель на метках до окна", teacher.teacher_feats(D, cut=cut))):
        D.add("T", feats)
        Xtr, ytr, _, _ = D.matrix(TRAIN[fold], use=("A", "S", "L", "H", "T"))
        Xte, yte, _, _ = D.matrix([run.FOLDS[fold]], use=("A", "S", "L", "H", "T"), purge=False)
        aucs = []
        for seed in (0, 1):
            _, curve = gbm_gpu.fit_xgb(Xtr, ytr, Xte, yte, 500, seed, True)
            aucs.append(curve)
        res[f"{name}/{fold}"] = aucs
        geo.log(name, fold, [{k: round(v, 5) for k, v in c.items()} for c in aucs])
        (geo.OUT / "exp_strict.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
