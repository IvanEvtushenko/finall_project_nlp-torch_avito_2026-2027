"""Гипотеза: обучающие строки надо считать в геометрии test (все метки до начала блока), а не по правилу «метка
открывается следующей сессией». Замер: одни и те же признаки и модель, меняется только правило и раскладка блоков.

Запуск: python scratch/geo/exp_h1.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geo
import run

D = run.Data()
LAYOUTS = {
    "stand": [(960, 1440), (1440, 2400), (2400, 2880)],          # блоки стенда T1, T2, T3
    "b8": geo.layout(480, 2400),                                  # 8-часовые блоки, как у test
}
Xv, yv, _, _ = D.matrix([run.FOLDS["V"]], rule="full")
geo.log("V", Xv.shape, "CTR", round(float(yv.mean()), 4))
res = {}
for name, blocks in LAYOUTS.items():
    for rule in ("release", "full"):
        Xtr, ytr, _, _ = D.matrix(blocks, rule=rule)
        geo.log(name, rule, "train", Xtr.shape)
        _, _, curve = run.fit(Xtr, ytr, Xv, yv, rounds=800)
        res[f"{name}/{rule}"] = curve
(geo.OUT / "exp_h1.json").write_text(json.dumps(res, indent=1))
for k, v in res.items():
    print(k, {r: round(x, 5) for r, x in v.items()})
