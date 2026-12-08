"""Участники смеси с другим взглядом на данные: бустинги на части семейств колонок и другое устройство ансамбля.

Запуск из корня репозитория (на карте — через scratch/div/gpu.sh):
  python scratch/div/views/views.py <вариант>[,<вариант>...] <сид>[,<сид>...]
Пишет scratch/div/views/<вариант>/s<сид>_<окно>.npy и pred_<окно>.parquet (среднее вероятностей по готовым сидам).
Обучение только на mat_train (строки train), число деревьев фиксировано заранее, метки окон не читаются.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
MAT = ROOT / "data/strict/stages/matrices/2a11a62f0764"
OUT = Path(__file__).resolve().parent
WINDOWS = ("V8", "V", "TEST")

# XGBoost нынешнего варианта (config/strict.yaml, models.xgb)
XGB = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", device="cuda", eta=0.03, max_depth=7,
           min_child_weight=40, subsample=0.8, colsample_bytree=0.4, reg_lambda=30.0, max_bin=256, nthread=3)


def families(cols):
    """Семейства колонок матрицы по коду src/strict (порядок сборки run.Data.matrix: A, S, L, H, TM, G, C)."""
    A = json.loads((ROOT / "data/strict/cache/meta.json").read_text())["groups"]["A"]
    i = {c: k for k, c in enumerate(cols)}
    F = {
        "A": A,                                                   # run.row_fields
        "S": cols[i["u_before"]: i["s_since_dup"] + 1],           # geo.stream без req_*
        "L": cols[i["i_n"]: i["t_from_b0"] + 1],                  # geo.label_feats без lab_hours, lab_prior
        "H": [c for c in cols if c.startswith("h_")],             # feats2.history_feats
        "TM": [c for c in cols if c.startswith("tm_")],           # matrices.team_feats
        "G": [c for c in cols if c.startswith("g_")],             # feats3.ITEM
        "C": [c for c in cols if c.startswith("ic_")],            # feats8.content_feats
    }
    allc = [c for f in F.values() for c in f]
    assert len(allc) == len(set(allc)) == len(cols) and set(allc) == set(cols), "семейства не покрывают матрицу"
    assert all(not c.startswith(("h_", "tm_", "g_", "ic_")) for c in F["S"] + F["L"])
    return F


def view(F, fams, drop=()):
    return [c for f in fams for c in F[f] if c not in drop]


# g_nb_ctr, g_nb_lift — доли кликов соседей по графу (метки train), g_nb_n — число соседних строк с метками
G_LAB = ("g_nb_ctr", "g_nb_lift", "g_nb_n")
VARIANTS = {
    # бустинги XGBoost нынешнего варианта на части семейств
    "va_nolab": dict(fams=("A", "S", "H", "TM", "G"), drop=G_LAB),       # (а) ничего, что зависит от меток
    "vb_lab": dict(fams=("A", "L", "C")),                                 # (б) поля строки + метки
    "vc_content": dict(fams=("A", "H", "G", "C")),                        # (в) содержимое и история
    "vd_stream": dict(fams=("A", "S", "TM")),                             # (г) лента показов и признаки команды
    # другое устройство ансамбля на всех колонках
    # случайный лес: 300 глубоких деревьев (глубина 12 не влезла в свободную память карты, 10 — влезает)
    "rf": dict(fams=("A", "S", "L", "H", "TM", "G", "C"), rounds=1,
               params=dict(eta=1.0, num_parallel_tree=300, max_depth=10, min_child_weight=5, subsample=0.632,
                           colsample_bytree=1.0, colsample_bynode=0.15, reg_lambda=1.0, max_cached_hist_node=1024)),
    # DART: выбрасывание деревьев. 500 деревьев не уложились в 10 минут на карте (цена растёт как квадрат числа
    # деревьев: на каждом шаге пересчёт прогноза по всем деревьям), поэтому 150
    "dart": dict(fams=("A", "S", "L", "H", "TM", "G", "C"), rounds=150,
                 params=dict(booster="dart", eta=0.1, rate_drop=0.1, skip_drop=0.5, sample_type="uniform",
                             normalize_type="tree")),
    # LightGBM нынешнего варианта (config/strict.yaml, models.lgb) с линейной моделью в листьях, на процессоре
    # Без обрезки прогноз окон разлетался (0..1): линейные части уходят за диапазон train (t_from_b0 в окнах 960–1440
    # при 0–480 в train, счётчики растут со временем). clip — обрезать колонки окон по min/max обучающей матрицы;
    # на обычные деревья это не влияет (значение за пределом train и так попадает в крайнюю ветку).
    "lgb_linear": dict(kind="lgb", fams=("A", "S", "L", "H", "TM", "G", "C"), rounds=600, clip=True,
                       params=dict(linear_tree=True, linear_lambda=1.0)),
    # то же, но каждая колонка переведена в долю по квантилям train (0..1, кусочно-линейно): разбиения деревьев те же,
    # линейные части в листьях — в одном масштабе. С сырыми колонками сиды lgb_linear коррелируют между собой 0,78–0,85
    "lgb_linear_q": dict(kind="lgb", fams=("A", "S", "L", "H", "TM", "G", "C"), rounds=600, qmap=True,
                         params=dict(linear_tree=True, linear_lambda=1.0)),
    # LightGBM нынешнего варианта со случайными порогами (extra trees): порог в каждой колонке выбирается случайно
    "lgb_et": dict(kind="lgb", fams=("A", "S", "L", "H", "TM", "G", "C"), rounds=600, params=dict(extra_trees=True)),
}

LGB = dict(objective="binary", learning_rate=0.02, num_leaves=63, min_data_in_leaf=300, feature_fraction=0.4,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=50.0, max_bin=255, verbose=-1, num_threads=3)


def fit_lgb(name, seeds, Xtr, ytr, evals, F):
    import lightgbm as lgb
    v = VARIANTS[name]
    cols = view(F, v["fams"], v.get("drop", ()))
    d = OUT / name
    d.mkdir(exist_ok=True)
    if v.get("clip"):   # границы — только по обучающей матрице (строки train)
        lo, hi = Xtr[cols].min(), Xtr[cols].max()
        evals = {w: (X[cols].clip(lo, hi, axis=1), meta) for w, (X, meta) in evals.items()}
    if v.get("qmap"):   # квантили — только по обучающей матрице (строки train); вне диапазона train -> 0 или 1
        t0 = time.time()
        Xq, Eq = {}, {w: {} for w in evals}
        for c in cols:
            x = Xtr[c].to_numpy(np.float64)
            e = np.unique(np.nanquantile(x, np.linspace(0, 1, 257)))
            f = np.linspace(0, 1, len(e)) if len(e) > 1 else np.zeros(1)
            Xq[c] = np.interp(x, e, f).astype(np.float32)
            for w, (X, _) in evals.items():
                Eq[w][c] = np.interp(X[c].to_numpy(np.float64), e, f).astype(np.float32)
        Xtr = pd.DataFrame(Xq)
        evals = {w: (pd.DataFrame(Eq[w]), meta) for w, (_, meta) in evals.items()}
        print(f"квантильная шкала {time.time() - t0:.0f} с", flush=True)
    for seed in seeds:
        t1 = time.time()
        dtr = lgb.Dataset(Xtr[cols], ytr, free_raw_data=False)
        m = lgb.train(dict(LGB, **v.get("params", {}), seed=seed), dtr, num_boost_round=v["rounds"])
        sec = time.time() - t1
        for w, (X, _) in evals.items():
            np.save(d / f"s{seed}_{w}.npy", m.predict(X[cols], num_threads=3).astype(np.float64))
        with open(d / "log.txt", "a") as f:
            f.write(f"{name} seed {seed}: {len(cols)} cols, {v['rounds']} rounds, fit {sec:.0f} s\n")
        print(f"{name} seed {seed}: обучение {sec:.0f} с", flush=True)
        del m, dtr
    write_preds(d, evals)


def fit_xgb(name, seeds, Xtr, ytr, evals, F):
    import xgboost as xgb
    v = VARIANTS[name]
    cols = view(F, v["fams"], v.get("drop", ()))
    params = dict(XGB, **v.get("params", {}))
    params["device"] = os.environ.get("XGB_DEVICE", "cuda")   # cpu — когда очередь на карту занята надолго
    rounds = v.get("rounds", 500)
    d = OUT / name
    d.mkdir(exist_ok=True)
    t0 = time.time()
    dtr = xgb.QuantileDMatrix(Xtr[cols].to_numpy(np.float32), ytr, max_bin=params["max_bin"])
    dte = {w: xgb.QuantileDMatrix(X[cols].to_numpy(np.float32), ref=dtr) for w, (X, _) in evals.items()}
    print(f"{name}: {len(cols)} колонок, матрицы {time.time() - t0:.0f} с", flush=True)
    for seed in seeds:
        t1 = time.time()
        m = xgb.train(dict(params, seed=seed), dtr, num_boost_round=rounds)
        sec = time.time() - t1
        for w in evals:
            np.save(d / f"s{seed}_{w}.npy", m.predict(dte[w]).astype(np.float64))
        with open(d / "log.txt", "a") as f:
            f.write(f"{name} seed {seed}: {len(cols)} cols, {rounds} rounds, fit {sec:.0f} s\n")
        print(f"{name} seed {seed}: обучение {sec:.0f} с", flush=True)
        del m
    write_preds(d, evals)


def write_preds(d, evals):
    """pred_<окно>.parquet: среднее вероятностей по всем сохранённым сидам."""
    for w, (_, meta) in evals.items():
        files = sorted(d.glob(f"s*_{w}.npy"))
        p = np.mean([np.load(f) for f in files], axis=0)
        meta.assign(p=p).to_parquet(d / f"pred_{w}.parquet", index=False)
    print(d.name, "сидов:", len(files), flush=True)


def load():
    tr = pd.read_parquet(MAT / "mat_train.parquet")
    cols = [c for c in tr.columns if c != "y"]
    evals = {}
    for w in WINDOWS:
        ev = pd.read_parquet(MAT / f"mat_{w}_eval.parquet")
        evals[w] = (ev[cols], ev[["rid", "row_id"]].reset_index(drop=True))
    return tr[cols], tr.y.to_numpy(np.float32), evals, cols


def main():
    names, seeds = sys.argv[1].split(","), [int(s) for s in sys.argv[2].split(",")]
    Xtr, ytr, evals, cols = load()
    F = families(cols)
    print({k: len(v) for k, v in F.items()}, "итого", sum(len(v) for v in F.values()), flush=True)
    for name in names:
        (fit_lgb if VARIANTS[name].get("kind") == "lgb" else fit_xgb)(name, seeds, Xtr, ytr, evals, F)


if __name__ == "__main__":
    main()
