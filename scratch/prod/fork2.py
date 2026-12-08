"""Сборки «на коде ребят»: поля строки + 109 признаков их конвейера, затем наши самые сильные признаки, одна-две модели.
Запуск из корня репозитория: python scratch/prod/fork2.py -> scratch/prod/fork2.json. Обучение только на mat_train."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scratch/div/views"))
from views import families
from src.models import nn as mlp
MAT = ROOT / "data/strict/stages/matrices/2a11a62f0764"; OUT = Path(__file__).resolve().parent
LGB = dict(objective="binary", learning_rate=0.02, num_leaves=63, min_data_in_leaf=300, feature_fraction=0.4,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=50.0, max_bin=255, verbose=-1, seed=0, num_threads=12)
NN = dict(mlp.CONFIG, min_count=20, emb=6, cross=2, rank=16, width=256, depth=2, drop=0.1, lr=0.002, wd=0.00001, epochs=4, batch=4096, clip=5.0)
tr = pd.read_parquet(MAT / "mat_train.parquet"); ytr = tr.pop("y").values; cols = list(tr.columns)
ev = {w: pd.read_parquet(MAT / f"mat_{w}_eval.parquet") for w in ("V8", "V")}; y = {w: e.y.to_numpy(float) for w, e in ev.items()}
F = families(cols)
SETS = {"A+TM": F["A"] + F["TM"], "A+TM+L": F["A"] + F["TM"] + F["L"], "A+TM+L+C": F["A"] + F["TM"] + F["L"] + F["C"],
        "все без нашей ленты S": [c for c in cols if c not in set(F["S"])]}
rk = lambda x: rankdata(x) / len(x); res = {}
import torch; torch.set_num_threads(3); torch.backends.cuda.matmul.allow_tf32 = True
for name, cs in SETS.items():
    t0 = time.time(); m = lgb.train(LGB, lgb.Dataset(tr[cs], ytr), num_boost_round=600)
    pl = {w: m.predict(ev[w][cs], num_threads=12) for w in ev}
    pn = dict(zip(("V8", "V"), mlp.fit_predict(tr[cs], ytr, [ev["V8"][cs], ev["V"][cs]], seeds=(0,), cfg=NN)[0]))
    r = {"cols": len(cs), "sec": round(time.time() - t0, 1)}
    for w in ev:
        r[w] = {"lgb": float(roc_auc_score(y[w], pl[w])), "nn": float(roc_auc_score(y[w], pn[w])),
                "nn+lgb": float(roc_auc_score(y[w], rk(pl[w]) + rk(np.asarray(pn[w], float))))}
    res[name] = r; print(name, json.dumps(r), flush=True)
(OUT / "fork2.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
