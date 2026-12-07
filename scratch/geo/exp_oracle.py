"""Потолок: сколько дали бы метки внутри блока (до текущей минуты), если бы они были, и какую часть этого берёт учитель.

В test меток внутри блока нет, поэтому вариант online в прогноз не идёт: это только замер, стоит ли дальше
вкладываться в восстановление кликов внутри блока.
Запуск: python scratch/geo/exp_oracle.py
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
D.add("T", teacher.teacher_feats(D))
TRAIN = {"V": geo.layout(480, 2400), "T3": geo.layout(480, 1920)}
BASE, WITH_T = ("A", "S", "L", "H"), ("A", "S", "L", "H", "T")
VARIANTS = {"без учителя": (BASE, "full"), "с учителем": (WITH_T, "full"),
            "метки до текущей минуты": (BASE, "online"), "метки до текущей минуты + учитель": (WITH_T, "online"),
            "метки до минуты только у объявления": (WITH_T, "online_i"),
            "метки до минуты только у устройства": (WITH_T, "online_u"),
            "только ключ u": (WITH_T, "online:u"), "только ключ ui": (WITH_T, "online:ui"),
            "только uc, us, ub": (WITH_T, "online:uc+us+ub")}
res = {}
for name, (use, rule) in VARIANTS.items():
    for fold in ("T3", "V"):
        Xtr, ytr, _, _ = D.matrix(TRAIN[fold], use=use, rule=rule)
        Xte, yte, _, _ = D.matrix([run.FOLDS[fold]], use=use, rule=rule, purge=False)
        _, curve = gbm_gpu.fit_xgb(Xtr, ytr, Xte, yte, 500, 0, True)
        res[f"{name}/{fold}"] = curve
        geo.log(name, fold, {k: round(v, 5) for k, v in curve.items()})
        (geo.OUT / "exp_oracle.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
