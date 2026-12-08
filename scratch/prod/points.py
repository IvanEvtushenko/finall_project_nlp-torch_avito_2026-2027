"""Точки «затраты — качество» для доки: AUC, доля кликов в лучших 10 и 20 % показов, время прогноза и обучения.
Запуск из корня репозитория после scratch/prod/cost.py:  python scratch/prod/points.py  ->  scratch/prod/points.csv"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[2]; P = ROOT / "scratch/prod"; ST = ROOT / "data/strict/stages"; DIV = ROOT / "scratch/div"
cost = json.loads((P / "cost.json").read_text())
MS = dict(lgb=63.0, xgb=20.56, xgb9=25.33, cat=10.18, nn=7.52)        # мс на 1000 строк, один поток (cost.json)
TR = dict(lgb=224.2 / 3 * 12 / 60, cat=533.8 / 2 * 12 / 60,           # ядро-минуты на сид: секунды из results/strict_s6.json × 12 потоков
          xgb=116.0 / 3 / 60 * 12 + 116.0 / 3 * 3 / 60, xgb9=45 / 60 * 12 + 45 * 3 / 60,   # карта: минута карты = 12 ядро-минут (допущение)
          nn=67.6 / 8 / 60 * 12 + 67.6 / 8 * 3 / 60)
rk = lambda x: rankdata(x) / len(x)
pts = []
for w in ("V8", "V"):
    meta = pd.read_parquet(P / "pred" / f"meta_{w}.parquet"); y = meta.y.values; n = len(y)
    npy = lambda name: np.load(P / "pred" / f"{name}_{w}.npy").astype(float)
    stage = lambda m, k: pd.read_parquet(ST / m / k / f"pred_{w}.parquet").set_index("row_id").p.reindex(meta.row_id).values.astype(float)
    div = lambda d: pd.read_parquet(DIV / d / f"pred_{w}.parquet").set_index("row_id").p.reindex(meta.row_id).values.astype(float)
    M = {"lgb1": npy("lgb1"), "xgb1": npy("xgb1"), "cat1": npy("cat1"), "nn1": npy("nn1"),
         "lgb3": stage("lgb", "25025d1d5341"), "xgb3": stage("xgb", "d203d0f6e7a8"), "cat2": stage("cat", "49a613d0afc1"),
         "nn8": stage("nn", "9bb6208b0a88"), "xgb9x6": stage("xgb", "07101dd6d6e1")}
    mix = lambda ws: sum(v * rk(M[k]) for k, v in ws.items()) / sum(ws.values())
    S = [  # имя, группа, прогноз, мс/1000 строк, ядро-минуты обучения, моделей, источников признаков, карта при обучении
        ("Логрегрессия на корзинах, 3 сида", "простая модель", div("fm/lr_bins"), 1.0, 28 / 60 * 12, 3, 4, 1),
        ("LightGBM: только поля строки", "лестница признаков", npy("lgb1_A"), MS["lgb"], 17.2 * 12 / 60, 1, 0, 0),
        ("LightGBM: + история и граф", "лестница признаков", npy("lgb1_A+H+G"), MS["lgb"], 26.0 * 12 / 60, 1, 1, 0),
        ("LightGBM: + клики прошлых суток", "лестница признаков", npy("lgb1_A+H+G+L+C"), MS["lgb"], 49.3 * 12 / 60, 1, 2, 0),
        ("LightGBM: + лента показов", "лестница признаков", npy("lgb1_A+H+G+L+C+S"), MS["lgb"], 58.0 * 12 / 60, 1, 3, 0),
        ("LightGBM, 1 сид, все признаки", "одна модель", M["lgb1"], MS["lgb"], TR["lgb"], 1, 4, 0),
        ("CatBoost, 1 сид", "одна модель", M["cat1"], MS["cat"], TR["cat"], 1, 4, 0),
        ("XGBoost, 1 сид", "одна модель", M["xgb1"], MS["xgb"], TR["xgb"], 1, 4, 1),
        ("Сеть, 1 сид", "одна модель", M["nn1"], MS["nn"], TR["nn"], 1, 4, 1),
        ("Сеть, 8 сидов", "сиды и смеси", M["nn8"], 8 * MS["nn"], 8 * TR["nn"], 8, 4, 1),
        ("LightGBM, 3 сида", "сиды и смеси", M["lgb3"], 3 * MS["lgb"], 3 * TR["lgb"], 3, 4, 0),
        ("Сеть 1 + CatBoost 1", "сиды и смеси", mix({"nn1": 1, "cat1": 1}), MS["nn"] + MS["cat"], TR["nn"] + TR["cat"], 2, 4, 1),
        ("Сеть 1 + LightGBM 1", "сиды и смеси", mix({"nn1": 1, "lgb1": 1}), MS["nn"] + MS["lgb"], TR["nn"] + TR["lgb"], 2, 4, 1),
        ("Сеть 8 + LightGBM 1", "сиды и смеси", mix({"nn8": 1, "lgb1": 1}), 8 * MS["nn"] + MS["lgb"], 8 * TR["nn"] + TR["lgb"], 9, 4, 1),
        ("Сеть 8 + LightGBM 3", "сиды и смеси", mix({"nn8": 1, "lgb3": 1}), 8 * MS["nn"] + 3 * MS["lgb"], 8 * TR["nn"] + 3 * TR["lgb"], 11, 4, 1),
        ("Смесь четырёх, 16 моделей (наш файл)", "сиды и смеси", mix({"nn8": 1, "xgb3": 1, "lgb3": 1, "cat2": 1}),
         8 * MS["nn"] + 3 * MS["xgb"] + 3 * MS["lgb"] + 2 * MS["cat"], 8 * TR["nn"] + 3 * TR["xgb"] + 3 * TR["lgb"] + 2 * TR["cat"], 16, 4, 1),
    ]
    for name, grp, p, ms, trn, nm, src, gpu in S:
        o = np.argsort(-p, kind="stable")
        r = dict(name=name, group=grp, window=w, n=n, auc=roc_auc_score(y, p), ms_per_1000=ms, train_core_min=trn, models=nm, sources=src, gpu=gpu)
        for k in (0.1, 0.2):
            top = o[: int(n * k)]
            r[f"ctr_top{int(k*100)}"] = y[top].mean(); r[f"clicks_share_top{int(k*100)}"] = y[top].sum() / y.sum()
        r["ctr_all"] = y.mean()
        pts.append(r)
d = pd.DataFrame(pts); d.to_csv(P / "points.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 44)
v = d[d.window == "V8"].drop(columns=["window", "n", "group"])
print("n V8 =", d[d.window == "V8"].n.iloc[0], "CTR всего", round(v.ctr_all.iloc[0], 4))
print(v.drop(columns=["ctr_all"]).round({"auc": 5, "ms_per_1000": 1, "train_core_min": 1, "ctr_top10": 4, "ctr_top20": 4, "clicks_share_top10": 4, "clicks_share_top20": 4}).to_string(index=False))
print(d[d.window == "V"][["name", "auc"]].round(5).to_string(index=False))
