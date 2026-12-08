"""Что даёт каждое семейство поверх остальных: один LightGBM (сид 0, 600 деревьев, 12 потоков) без одного семейства.
Запуск из корня репозитория:  python scratch/prod/lofo.py  ->  scratch/prod/lofo.json. Обучение только на mat_train."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scratch/div/views"))
from views import families, G_LAB
MAT = ROOT / "data/strict/stages/matrices/2a11a62f0764"; OUT = Path(__file__).resolve().parent
LGB = dict(objective="binary", learning_rate=0.02, num_leaves=63, min_data_in_leaf=300, feature_fraction=0.4,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=50.0, max_bin=255, verbose=-1, seed=0, num_threads=12)
tr = pd.read_parquet(MAT / "mat_train.parquet"); ytr = tr.pop("y").values; cols = list(tr.columns)
ev = {w: pd.read_parquet(MAT / f"mat_{w}_eval.parquet") for w in ("V8", "V")}
F = families(cols)
DROP = {"без истории (H)": F["H"], "без графа (G)": F["G"], "без прогноза доли кликов объявления (C)": F["C"],
        "без счётчиков по меткам (L)": F["L"], "без всего, что зависит от кликов (L, C, 3 колонки G)": F["L"] + F["C"] + list(G_LAB),
        "без ленты показов (S)": F["S"], "без признаков команды (TM)": F["TM"], "без ленты и признаков команды (S, TM)": F["S"] + F["TM"]}
res = {}
for name, drop in DROP.items():
    cs = [c for c in cols if c not in set(drop)]
    t0 = time.time(); m = lgb.train(LGB, lgb.Dataset(tr[cs], ytr), num_boost_round=600)
    r = {"cols": len(cs), "train_sec": round(time.time() - t0, 1)}
    for w in ev:
        p = m.predict(ev[w][cs], num_threads=12); y = ev[w].y.values
        r[w] = float(roc_auc_score(y, p))
        if w == "V8":
            o = np.argsort(-p, kind="stable"); r["ctr_top20"] = float(y[o[: int(len(y) * 0.2)]].mean())
    res[name] = r; print(name, r, flush=True)
(OUT / "lofo.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
