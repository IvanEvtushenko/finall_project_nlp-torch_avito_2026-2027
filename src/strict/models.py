"""Четыре модели на готовых матрицах: LightGBM, XGBoost (карта), CatBoost (процессор), нейросеть (карта).

Перенесено без изменения логики:
  lgb — scratch/geo/final.py (MODELS["lgb"] поверх run.LGB) и run.fit;
  xgb — scratch/geo/gbm_gpu.py (fit_xgb);
  cat — scratch/geo/cat_cpu.py;
  nn  — сеть из src/models/nn.py (та же, что scratch/geo/nn.py, конфигурация d4; сверка в README).
Обучающие строки у всех окон одни и те же, поэтому модель учится один раз на сид и даёт прогноз для всех окон
(в final.py и gbm_gpu.py та же модель учились заново на каждый фолд; в cat_cpu.py уже было так).
Прогноз окна — среднее вероятностей по сидам. Число деревьев и эпох фиксировано, метки окон идут только в AUC.
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import geo


def load(mat_dir, windows):
    """Обучающая матрица и матрицы окон: (Xtr, ytr, {окно: (X, y, meta)})."""
    tr = pd.read_parquet(mat_dir / "mat_train.parquet")
    feats = [c for c in tr.columns if c != "y"]
    evals = {}
    for w in windows:
        ev = pd.read_parquet(mat_dir / f"mat_{w}_eval.parquet")
        evals[w] = (ev[feats], ev.y.to_numpy(np.float64), ev[["rid", "row_id"]])
    return tr[feats], tr.y.values, evals


def fit_lgb(Xtr, ytr, evals, spec, threads):
    import lightgbm as lgb
    out = {w: [] for w in evals}
    for seed in spec["seeds"]:
        p = dict(spec["params"], seed=seed, num_threads=threads)
        # Dataset заново на каждый сид, как в run.fit: от seed зависит выборка строк для границ корзин
        dtr = lgb.Dataset(Xtr, ytr, free_raw_data=False)
        m = lgb.train(p, dtr, num_boost_round=spec["rounds"])
        for w, (X, _, _) in evals.items():
            out[w].append(m.predict(X))
        yield seed, out


def fit_xgb(Xtr, ytr, evals, spec, threads):
    import xgboost as xgb
    out = {w: [] for w in evals}
    params = dict(spec["params"])
    dtr = xgb.QuantileDMatrix(Xtr, ytr, max_bin=params["max_bin"])
    dte = {w: xgb.QuantileDMatrix(X, ref=dtr) for w, (X, _, _) in evals.items()}
    for seed in spec["seeds"]:
        m = xgb.train(dict(params, seed=seed), dtr, num_boost_round=spec["rounds"])
        for w in evals:
            out[w].append(m.predict(dte[w]))
        yield seed, out


def fit_cat(Xtr, ytr, evals, spec, threads):
    from catboost import CatBoostClassifier, Pool
    feats = list(Xtr.columns)
    cats = [c for c in feats if c.endswith("_code")]

    def prep(X):
        X = X[feats].copy()
        for c in cats:
            X[c] = X[c].fillna(-1).astype(np.int32).astype(str)
        return X

    ptr = Pool(prep(Xtr), ytr, cat_features=cats)
    pools = {w: Pool(prep(X), cat_features=cats) for w, (X, _, _) in evals.items()}
    out = {w: [] for w in evals}
    for seed in spec["seeds"]:
        m = CatBoostClassifier(iterations=spec["rounds"], random_seed=seed, thread_count=threads, **spec["params"]).fit(ptr)
        for w in evals:
            out[w].append(m.predict_proba(pools[w])[:, 1])
        yield seed, out


def fit_nn(Xtr, ytr, evals, spec, threads):
    import pyarrow as pa
    import torch
    from src.models import nn as mlp
    torch.set_num_threads(3)                      # как в scratch/geo/nn.py
    pa.set_cpu_count(3)
    torch.backends.cuda.matmul.allow_tf32 = True  # как в scratch/geo/nn.py: без этого прогноз в float32 чуть другой
    cfg = dict(mlp.CONFIG, **spec.get("params", {}))
    names = list(evals)
    out = {w: [] for w in evals}
    tr, evs, cards = mlp.prepare_inputs(Xtr, [evals[w][0] for w in names], cfg)
    geo.log("nn входы", tuple(tr[0].shape), "категорий", len(cards), "словари", cards)
    for seed in spec["seeds"]:
        net = mlp.train(tr, ytr, cards, seed, cfg)
        for w, e in zip(names, evs):
            out[w].append(mlp.predict(net, e))
        del net
        yield seed, out
    del tr, evs
    torch.cuda.empty_cache()


FIT = {"lgb": fit_lgb, "xgb": fit_xgb, "cat": fit_cat, "nn": fit_nn}


def run_model(name, cfg, mat_dir, out_dir):
    """Обучить модель name по конфигу на матрицах из mat_dir, записать в out_dir pred_<окно>.parquet и auc.json."""
    spec = cfg["models"][name]
    t0 = time.time()
    Xtr, ytr, evals = load(mat_dir, list(cfg["windows"]))
    geo.log(name, "train", Xtr.shape, {w: len(e[1]) for w, e in evals.items()}, "сиды", spec["seeds"])
    res = {"seeds": list(spec["seeds"]), "by_seed": {}, "auc": {}, "n": {}}
    out = None
    for seed, out in FIT[name](Xtr, ytr, evals, spec, cfg["threads"]):
        for w, (_, y, _) in evals.items():
            if not np.isnan(y).any():
                a = float(roc_auc_score(y, out[w][-1]))
                res["by_seed"].setdefault(w, []).append(round(a, 5))
                geo.log(f"  {name} {w} сид {seed}: AUC {a:.5f}")
    for w, (_, y, meta) in evals.items():
        p = np.mean(out[w], axis=0).astype("float32")
        meta.assign(p=p).to_parquet(out_dir / f"pred_{w}.parquet", index=False)
        res["n"][w] = int(len(p))
        if not np.isnan(y).any():
            res["auc"][w] = float(roc_auc_score(y, p))
            geo.log(f"{name} {w} среднее {len(out[w])} сидов: AUC {res['auc'][w]:.5f}")
    res["sec"] = round(time.time() - t0, 1)
    (out_dir / "auc.json").write_text(json.dumps(res, indent=1))
    return res
