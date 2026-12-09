"""Четыре модели на готовых матрицах: LightGBM, XGBoost (карта), CatBoost (процессор), нейросеть (карта).

Перенесено без изменения логики:
  lgb — scratch/geo/final.py (MODELS["lgb"] поверх run.LGB) и run.fit;
  xgb — scratch/geo/gbm_gpu.py (fit_xgb);
  cat — scratch/geo/cat_cpu.py;
  nn  — сеть из src/models/nn.py (та же, что scratch/geo/nn.py, конфигурация d4; сверка в README).
Обучающие строки у всех окон одни и те же, поэтому модель учится один раз на сид и даёт прогноз для всех окон
(в final.py и gbm_gpu.py та же модель учились заново на каждый фолд; в cat_cpu.py уже было так).
Прогноз окна — среднее вероятностей по сидам. Число деревьев и эпох фиксировано, метки окон идут только в AUC.
Каждая обученная модель сохраняется в <папка этапа>/models/seed<сид>.<расширение>; predict_saved считает прогноз
из этих файлов без обучения, и run_model сразу сверяет его с прогнозом, полученным при обучении.
"""
import json
import shutil
import time
from pathlib import Path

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


EXT = {"lgb": ".txt", "xgb": ".ubj", "cat": ".cbm", "nn": ".pt"}


def model_file(model_dir, name, seed):
    return str(model_dir / f"seed{seed}{EXT[name]}")


def cat_prep(X, cats):
    """Категории для CatBoost — строки, пропуск — «-1»."""
    X = X.copy()
    for c in cats:
        X[c] = X[c].fillna(-1).astype(np.int32).astype(str)
    return X


def fit_lgb(Xtr, ytr, evals, spec, threads, model_dir):
    import lightgbm as lgb
    out = {w: [] for w in evals}
    for seed in spec["seeds"]:
        p = dict(spec["params"], seed=seed, num_threads=threads)
        # Dataset заново на каждый сид, как в run.fit: от seed зависит выборка строк для границ корзин
        dtr = lgb.Dataset(Xtr, ytr, free_raw_data=False)
        m = lgb.train(p, dtr, num_boost_round=spec["rounds"])
        m.save_model(model_file(model_dir, "lgb", seed))
        for w, (X, _, _) in evals.items():
            out[w].append(m.predict(X))
        yield seed, out


def fit_xgb(Xtr, ytr, evals, spec, threads, model_dir):
    import xgboost as xgb
    out = {w: [] for w in evals}
    params = dict(spec["params"])
    dtr = xgb.QuantileDMatrix(Xtr, ytr, max_bin=params["max_bin"])
    dte = {w: xgb.QuantileDMatrix(X, ref=dtr) for w, (X, _, _) in evals.items()}
    for seed in spec["seeds"]:
        m = xgb.train(dict(params, seed=seed), dtr, num_boost_round=spec["rounds"])
        m.save_model(model_file(model_dir, "xgb", seed))
        for w in evals:
            out[w].append(m.predict(dte[w]))
        yield seed, out


def fit_cat(Xtr, ytr, evals, spec, threads, model_dir):
    from catboost import CatBoostClassifier, Pool
    cats = [c for c in Xtr.columns if c.endswith("_code")]
    ptr = Pool(cat_prep(Xtr, cats), ytr, cat_features=cats)
    pools = {w: Pool(cat_prep(X, cats), cat_features=cats) for w, (X, _, _) in evals.items()}
    out = {w: [] for w in evals}
    for seed in spec["seeds"]:
        m = CatBoostClassifier(iterations=spec["rounds"], random_seed=seed, thread_count=threads, **spec["params"]).fit(ptr)
        m.save_model(model_file(model_dir, "cat", seed))
        for w in evals:
            out[w].append(m.predict_proba(pools[w])[:, 1])
        yield seed, out


def fit_nn(Xtr, ytr, evals, spec, threads, model_dir):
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
        # статистики входов в файл не пишутся: prepare_inputs пересчитывает их по обучающей матрице
        torch.save({"state": net.state_dict(), "cards": [int(k) for k in cards], "n_num": int(tr[0].shape[1]),
                    "cfg": cfg}, model_file(model_dir, "nn", seed))
        for w, e in zip(names, evs):
            out[w].append(mlp.predict(net, e))
        del net
        yield seed, out
    del tr, evs
    torch.cuda.empty_cache()


FIT = {"lgb": fit_lgb, "xgb": fit_xgb, "cat": fit_cat, "nn": fit_nn}


def predict_saved(name, cfg, out_dir, Xtr, evals):
    """Прогноз окон из сохранённых моделей этапа, без обучения: {окно: среднее вероятностей по сидам}."""
    spec = cfg["models"][name]
    files = [model_file(out_dir / "models", name, seed) for seed in spec["seeds"]]
    out = {w: [] for w in evals}
    if name == "lgb":
        import lightgbm as lgb
        for f in files:
            m = lgb.Booster(model_file=f)
            for w, (X, _, _) in evals.items():
                out[w].append(m.predict(X, num_threads=cfg["threads"]))
    elif name == "xgb":
        import xgboost as xgb
        dte = {w: xgb.DMatrix(X) for w, (X, _, _) in evals.items()}
        for f in files:
            m = xgb.Booster(model_file=f)
            for w in evals:
                out[w].append(m.predict(dte[w]))
    elif name == "cat":
        from catboost import CatBoostClassifier, Pool
        cats = [c for c in Xtr.columns if c.endswith("_code")]
        pools = {w: Pool(cat_prep(X, cats), cat_features=cats) for w, (X, _, _) in evals.items()}
        for f in files:
            m = CatBoostClassifier().load_model(f)
            for w in evals:
                out[w].append(m.predict_proba(pools[w])[:, 1])
    else:
        import torch
        from src.models import nn as mlp
        torch.backends.cuda.matmul.allow_tf32 = True
        names = list(evals)
        saved = [torch.load(f, map_location=mlp.DEVICE) for f in files]
        tr, evs, cards = mlp.prepare_inputs(Xtr, [evals[w][0] for w in names], saved[0]["cfg"])
        del tr
        for ck in saved:
            assert ck["cards"] == [int(k) for k in cards], "словари категорий не совпали с обучением"
            net = mlp.Net(ck["n_num"], ck["cards"], ck["cfg"]).to(mlp.DEVICE)
            net.load_state_dict(ck["state"])
            for w, e in zip(names, evs):
                out[w].append(mlp.predict(net, e))
            del net
        del evs
        torch.cuda.empty_cache()
    return {w: np.mean(v, axis=0).astype("float32") for w, v in out.items()}


def repredict(name, cfg, mat_dir, out_dir):
    """Переписать pred_<окно>.parquet этапа прогнозом из сохранённых моделей (ключ --predict конвейера)."""
    Xtr, _, evals = load(mat_dir, list(cfg["windows"]))
    preds = predict_saved(name, cfg, out_dir, Xtr, evals)
    for w, (_, y, meta) in evals.items():
        meta.assign(p=preds[w]).to_parquet(out_dir / f"pred_{w}.parquet", index=False)
        if not np.isnan(y).any():
            geo.log(f"{name} {w} из сохранённых моделей: AUC {roc_auc_score(y, preds[w]):.5f}")


def install_models(name, cfg, mat_dir, out_dir, src_dir):
    """Поставить готовые модели из папки src_dir (файлы <модель>_seed<сид><расширение>, например models/final) в папку
    этапа и посчитать по ним прогноз окон: pred_<окно>.parquet и auc.json, как после обучения (ключ --models)."""
    spec = cfg["models"][name]
    t0 = time.time()
    model_dir = out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    for old in model_dir.iterdir():
        old.unlink()
    for seed in spec["seeds"]:
        src = Path(src_dir) / f"{name}_seed{seed}{EXT[name]}"
        assert src.exists(), f"нет файла модели {src}"
        shutil.copyfile(src, model_file(model_dir, name, seed))
    Xtr, _, evals = load(mat_dir, list(cfg["windows"]))
    preds = predict_saved(name, cfg, out_dir, Xtr, evals)
    res = {"seeds": list(spec["seeds"]), "auc": {}, "n": {}, "saved_models": sorted(f.name for f in model_dir.iterdir()),
           "from_models": str(src_dir)}
    for w, (_, y, meta) in evals.items():
        meta.assign(p=preds[w]).to_parquet(out_dir / f"pred_{w}.parquet", index=False)
        res["n"][w] = int(len(preds[w]))
        if not np.isnan(y).any():
            res["auc"][w] = float(roc_auc_score(y, preds[w]))
            geo.log(f"{name} {w} из готовых моделей {src_dir}: AUC {res['auc'][w]:.5f}")
    res["sec"] = round(time.time() - t0, 1)
    (out_dir / "auc.json").write_text(json.dumps(res, indent=1))
    return res


def run_model(name, cfg, mat_dir, out_dir):
    """Обучить модель name по конфигу на матрицах из mat_dir, записать в out_dir pred_<окно>.parquet и auc.json."""
    spec = cfg["models"][name]
    t0 = time.time()
    Xtr, ytr, evals = load(mat_dir, list(cfg["windows"]))
    geo.log(name, "train", Xtr.shape, {w: len(e[1]) for w, e in evals.items()}, "сиды", spec["seeds"])
    res = {"seeds": list(spec["seeds"]), "by_seed": {}, "auc": {}, "n": {}}
    out = None
    model_dir = out_dir / "models"
    model_dir.mkdir(exist_ok=True)
    for old in model_dir.iterdir():                # при пересчёте на месте старые файлы моделей не остаются
        old.unlink()
    for seed, out in FIT[name](Xtr, ytr, evals, spec, cfg["threads"], model_dir):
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
    # сохранённые модели должны давать тот же прогноз, что и при обучении
    saved = predict_saved(name, cfg, out_dir, Xtr, evals)
    res["saved_models"] = sorted(f.name for f in model_dir.iterdir())
    res["saved_max_diff"] = max(float(np.abs(saved[w] - np.mean(out[w], axis=0)).max()) for w in evals)
    geo.log(f"{name}: моделей сохранено {len(res['saved_models'])}, расхождение прогноза с обучением {res['saved_max_diff']:.2e}")
    assert res["saved_max_diff"] < 1e-4, f"{name}: прогноз из сохранённых моделей расходится с обучением"
    res["sec"] = round(time.time() - t0, 1)
    (out_dir / "auc.json").write_text(json.dumps(res, indent=1))
    return res
