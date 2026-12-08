"""Затраты и качество методов для раздела «что нести в прод».

Запуск из корня репозитория:  python scratch/prod/cost.py
1) лестница признаков: один LightGBM (настройки config/strict.yaml, сид 0, 12 потоков) на нарастающих семействах;
2) время прогноза сохранённых моделей варианта s6 на одном потоке процессора (пакеты по 1000 строк) и сети на карте;
3) прогнозы одиночных сидов для таблицы качества.
Пишет scratch/prod/cost.json и прогнозы в scratch/prod/pred/. Обучение только на mat_train; метки val — только в AUC.
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scratch/div/views"))
from views import families, G_LAB                                    # списки колонок по семействам
MAT = ROOT / "data/strict/stages/matrices/2a11a62f0764"
ST = ROOT / "data/strict/stages"
S6 = dict(nn="9bb6208b0a88", xgb="d203d0f6e7a8", lgb="25025d1d5341", cat="49a613d0afc1", xgb9="07101dd6d6e1")
OUT = Path(__file__).resolve().parent; (OUT / "pred").mkdir(exist_ok=True)
LGB = dict(objective="binary", learning_rate=0.02, num_leaves=63, min_data_in_leaf=300, feature_fraction=0.4,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=50.0, max_bin=255, verbose=-1)
res = {}

tr = pd.read_parquet(MAT / "mat_train.parquet"); ytr = tr.pop("y").values
ev = {w: pd.read_parquet(MAT / f"mat_{w}_eval.parquet") for w in ("V8", "V")}
yev = {w: e.y.to_numpy(float) for w, e in ev.items()}
meta = {w: e[["rid", "row_id"]] for w, e in ev.items()}
cols = list(tr.columns); ev = {w: e[cols] for w, e in ev.items()}
F = families(cols)
nolab_G = [c for c in F["G"] if c not in G_LAB]
LADDER = [("A", F["A"]), ("A+H+G", F["A"] + F["H"] + nolab_G), ("A+H+G+L+C", F["A"] + F["H"] + F["G"] + F["L"] + F["C"]),
          ("A+H+G+L+C+S", F["A"] + F["H"] + F["G"] + F["L"] + F["C"] + F["S"])]

import lightgbm as lgb
res["ladder"] = {}
for name, cs in LADDER:
    t0 = time.time()
    m = lgb.train(dict(LGB, seed=0, num_threads=12), lgb.Dataset(tr[cs], ytr), num_boost_round=600)
    sec = time.time() - t0
    r = {"cols": len(cs), "train_sec_12thr": round(sec, 1)}
    for w in ev:
        p = m.predict(ev[w][cs], num_threads=12)
        r[w] = float(roc_auc_score(yev[w], p)); np.save(OUT / "pred" / f"lgb1_{name}_{w}.npy", p.astype("float32"))
    res["ladder"][name] = r; print(name, r, flush=True)

# ---- время прогноза на одном потоке, пакеты по 1000 строк, 20 000 строк окна с отступом
X = ev["V8"].iloc[:20000]
def bench(fn, reps=3):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for i in range(0, len(X), 1000):
            fn(i)
        ts.append((time.perf_counter() - t0) / (len(X) / 1000) * 1000)
    return round(float(np.median(ts)), 2)                              # мс на 1000 строк
res["infer_ms_per_1000_rows_1thr"] = {}; single = {}
m = lgb.Booster(model_file=str(ST / "lgb" / S6["lgb"] / "models/seed0.txt"))
res["infer_ms_per_1000_rows_1thr"]["lgb (600 деревьев, 63 листа)"] = bench(lambda i: m.predict(X.iloc[i:i + 1000], num_threads=1))
single["lgb"] = {w: m.predict(ev[w], num_threads=12) for w in ev}
import xgboost as xgb
for key, lab in (("xgb", "xgb (500 деревьев, глубина 7)"), ("xgb9", "xgb (500 деревьев, глубина 9)")):
    b = xgb.Booster(model_file=str(ST / "xgb" / S6[key] / "models/seed0.ubj")); b.set_param({"device": "cpu", "nthread": 1})
    res["infer_ms_per_1000_rows_1thr"][lab] = bench(lambda i: b.inplace_predict(X.iloc[i:i + 1000]))
    if key == "xgb":
        b.set_param({"nthread": 12}); single["xgb"] = {w: b.inplace_predict(ev[w]) for w in ev}
from catboost import CatBoostClassifier, Pool
from src.strict.models import cat_prep
cats = [c for c in cols if c.endswith("_code")]
cb = CatBoostClassifier().load_model(str(ST / "cat" / S6["cat"] / "models/seed0.cbm"))
Xc = cat_prep(X, cats)
res["infer_ms_per_1000_rows_1thr"]["cat (600 деревьев, глубина 7)"] = bench(lambda i: cb.predict_proba(Pool(Xc.iloc[i:i + 1000], cat_features=cats), thread_count=1))
single["cat"] = {w: cb.predict_proba(Pool(cat_prep(ev[w], cats), cat_features=cats), thread_count=12)[:, 1] for w in ev}
import torch
from src.models import nn as mlp
ck = torch.load(str(ST / "nn" / S6["nn"] / "models/seed0.pt"), map_location="cpu")
for dev in ("cpu", "cuda"):
    torch.set_num_threads(1 if dev == "cpu" else 3)
    _, evs, cards = mlp.prepare_inputs(tr, [ev["V8"], ev["V"]], ck["cfg"], device=dev)
    net = mlp.Net(ck["n_num"], ck["cards"], ck["cfg"]).to(dev); net.load_state_dict(ck["state"]); net.eval()
    x, c = evs[0][0][:20000], evs[0][1][:20000]
    def f(i):
        with torch.no_grad():
            o = torch.sigmoid(net(x[i:i + 1000].float(), c[i:i + 1000]).float())
            if dev == "cuda": torch.cuda.synchronize()
            return o
    f(0)
    res["infer_ms_per_1000_rows_1thr"][f"nn ({'процессор, 1 поток' if dev == 'cpu' else 'карта'})"] = bench(f)
    if dev == "cuda":
        with torch.no_grad():
            single["nn"] = {w: mlp.predict(net, e) for w, e in zip(("V8", "V"), evs)}
    del net, evs
res["single_seed_auc"] = {}
for k, d in single.items():
    res["single_seed_auc"][k] = {w: float(roc_auc_score(yev[w], d[w])) for w in d}
    for w in d:
        np.save(OUT / "pred" / f"{k}1_{w}.npy", np.asarray(d[w], dtype="float32"))
for w in meta:
    meta[w].assign(y=yev[w]).to_parquet(OUT / "pred" / f"meta_{w}.parquet", index=False)
print(json.dumps(res, ensure_ascii=False, indent=1))
(OUT / "cost.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
