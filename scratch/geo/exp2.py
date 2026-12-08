"""Вклад семейств признаков поверх базы в геометрии test. Фолды V и T3, LightGBM, 800 деревьев.

Запуск: python scratch/geo/exp2.py [семейства через запятую]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feats2
import geo
import run

D = run.Data()
D.add("H", feats2.history_feats(D.a))
geo.log("history feats", D.extra["H"].shape)
ctx = lambda D_, blocks: feats2.context_feats(D_, blocks)
VARIANTS = {
    "base": (("A", "S", "L"), None),
    "+hist": (("A", "S", "L", "H"), None),
    "+ctx": (("A", "S", "L"), [ctx]),
    "+hist+ctx": (("A", "S", "L", "H"), [ctx]),
}
want = sys.argv[1].split(",") if len(sys.argv) > 1 else list(VARIANTS)
TRAIN = {"V": geo.layout(480, 2400), "T3": geo.layout(480, 1920)}
res = {}
for name in want:
    use, bf = VARIANTS[name]
    for fold in ("V", "T3"):
        Xtr, ytr, _, _ = D.matrix(TRAIN[fold], use=use, block_feats=bf)
        Xte, yte, _, _ = D.matrix([run.FOLDS[fold]], use=use, block_feats=bf, purge=False)
        geo.log(name, fold, Xtr.shape, Xte.shape)
        _, _, curve = run.fit(Xtr, ytr, Xte, yte, rounds=400, every=50)
        res[f"{name}/{fold}"] = curve
        (geo.OUT / "exp2.json").write_text(json.dumps(res, indent=1))
for k, v in res.items():
    print(k, {r: round(x, 5) for r, x in v.items()})
