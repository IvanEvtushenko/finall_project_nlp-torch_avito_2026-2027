"""Вклад графа совместных просмотров (feats3.graph_feats) поверх A+S+L+H. Фолды V и T3, LightGBM, 400 деревьев.

Запуск: python scratch/geo/exp_graph.py [варианты через запятую]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feats2
import feats3
import geo
import run

D = run.Data()
D.add("H", feats2.history_feats(D.a))
geo.log("history feats", D.extra["H"].shape)


def cols(names):
    return lambda D_, blocks: feats3.graph_feats(D_, blocks)[list(names)]


BASE = ("A", "S", "L", "H")
VARIANTS = {
    "base": (BASE, None),
    "+graph": (BASE, [cols(feats3.PERS + feats3.ITEM)]),
    "+graph_pers": (BASE, [cols(feats3.PERS)]),
    "+graph_item": (BASE, [cols(feats3.ITEM)]),
    "+graph_item_norm": (BASE, [cols(("g_pop_share", "g_nb_ctr", "g_nb_lift"))]),   # без счётчиков, растущих с b0
    "+graph_pop": (BASE, [cols(("g_pop", "g_pop_share"))]),
    "+graph_nb": (BASE, [cols(("g_nb", "g_nb_n", "g_nb_ctr", "g_nb_lift"))]),
    "+clk": (BASE, [feats3.coclick_feats]),
    "+graph+clk": (BASE, [cols(feats3.PERS + feats3.ITEM), feats3.coclick_feats]),
}
want = sys.argv[1].split(",") if len(sys.argv) > 1 else list(VARIANTS)
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
TRAIN = {"V": geo.layout(480, 2400), "T3": geo.layout(480, 1920)}
path = geo.OUT / "exp_graph.json"
res = json.loads(path.read_text()) if path.exists() else {}
for name in want:
    use, bf = VARIANTS[name]
    for fold in ("V", "T3"):
        Xtr, ytr, _, _ = D.matrix(TRAIN[fold], use=use, block_feats=bf)
        Xte, yte, _, _ = D.matrix([run.FOLDS[fold]], use=use, block_feats=bf, purge=False)
        geo.log(name, fold, Xtr.shape, Xte.shape)
        _, _, curve = run.fit(Xtr, ytr, Xte, yte, rounds=400, every=50, seed=seed, params=dict(num_threads=6))
        res[f"{name}/{fold}" + (f"/s{seed}" if seed else "")] = dict(curve=curve, peak=max(curve.values()), ncol=Xtr.shape[1])
        path.write_text(json.dumps(res, indent=1))
for k, v in res.items():
    print(k, round(v["peak"], 5), v["ncol"], {r: round(x, 5) for r, x in v["curve"].items()})
