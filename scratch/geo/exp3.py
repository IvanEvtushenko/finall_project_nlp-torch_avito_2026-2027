"""Замер вариантов поверх A+S+L+H: учитель, регуляризация, удаление колонок, зависящих от номера блока.

Запуск: python scratch/geo/exp3.py вариант[,вариант...]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feats2
import geo
import run
import teacher

D = run.Data()
D.add("H", feats2.history_feats(D.a))
BASE = ("A", "S", "L", "H")
REG = dict(learning_rate=0.02, num_leaves=63, min_data_in_leaf=300, feature_fraction=0.4, lambda_l2=50.0)
REG2 = dict(learning_rate=0.02, num_leaves=31, min_data_in_leaf=600, feature_fraction=0.3, lambda_l2=100.0)
XT = dict(REG, extra_trees=True, num_leaves=95)
DRIFT = ["lab_hours", "lab_prior"]
RAWN = [f"{k}_{s}" for k in ("i", "u", "brand", "sub") for s in ("n", "clk")]
# имя: (семейства, выбросить колонки, параметры, деревьев, шаг кривой)
VARIANTS = {
    "base": (BASE, [], None, 400, 50),
    "T": (BASE + ("T",), [], None, 400, 50),
    "reg": (BASE, [], REG, 800, 100),
    "reg2": (BASE, [], REG2, 1000, 100),
    "xt": (BASE, [], XT, 1000, 100),
    "nodrift": (BASE, DRIFT, None, 400, 50),
    "nodrift_rawn": (BASE, DRIFT + RAWN, None, 400, 50),
    "T_reg": (BASE + ("T",), DRIFT, REG, 800, 100),
    "T_xt": (BASE + ("T",), DRIFT, XT, 1000, 100),
}
want = sys.argv[1].split(",")
if any("T" in VARIANTS[v][0] for v in want):
    D.add("T", teacher.teacher_feats(D))
TRAIN = {"V": geo.layout(480, 2400), "T3": geo.layout(480, 1920)}
path = geo.OUT / "exp3.json"
res = json.loads(path.read_text()) if path.exists() else {}
for name in want:
    use, drop, params, rounds, every = VARIANTS[name]
    for fold in ("V", "T3"):
        Xtr, ytr, _, _ = D.matrix(TRAIN[fold], use=use)
        Xte, yte, _, _ = D.matrix([run.FOLDS[fold]], use=use, purge=False)
        Xtr, Xte = Xtr.drop(columns=drop), Xte.drop(columns=drop)
        geo.log(name, fold, Xtr.shape, Xte.shape)
        _, _, curve = run.fit(Xtr, ytr, Xte, yte, rounds=rounds, params=params, every=every)
        res[f"{name}/{fold}"] = curve
        path.write_text(json.dumps(res, indent=1))
for k in want:
    for fold in ("V", "T3"):
        v = res[f"{k}/{fold}"]
        b = max(v, key=v.get)
        print(f"{k:14s} {fold:3s} пик {v[b]:.5f} на {b}")
