"""Помогают ли модели команды, переобученные по правилам, нашей смеси (вариант s6, ручной прогон в out_full).

Модели команды: широкий CatBoost (174 разрешённых входа) и нейросеть (151 вход), обучены только на train, у строк test
входы по меткам видят только клики train. Их прогнозы лежат рядом с репозиторием (final_project_team_strict).
Смеси по рангам, веса заданы заранее, по val ничего не подбирается. Интервал: бутстреп по устройствам.
Запуск: python scratch/geo/exp_team_blend.py  ->  out_full/team_blend.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUTF = Path(__file__).resolve().parent / "out_full"
TEAM = ROOT.parent / "final_project_team_strict/strict_compare"
val = pd.read_parquet(ROOT / "data/raw/val.parquet", columns=["row_id", "user_id", "hour", "clicked"]).set_index("row_id")
team = pd.read_parquet(TEAM / "team_strict_pred_V.parquet").set_index("row_id").reindex(val.index)
assert team.notna().all().all()
rk = lambda x: rankdata(x) / len(x)
ours = [rk(pd.read_parquet(OUTF / f"pred_s6_{m}_V.parquet").set_index("row_id").p.reindex(val.index).values)
        for m in ("nn", "xgb", "lgb", "cat")]
rc, rn = rk(team.p_cat.values), rk(team.p_nn.values)
y, late = val.clicked.values, val.hour.values >= 8
o, t = np.mean(ours, axis=0), (rc + rn) / 2
VAR = {"наши четыре (s6)": o, "пара команды по правилам": t, "шесть моделей поровну": np.mean(ours + [rc, rn], axis=0),
       "наши с весом 4, пара команды с весом 1": (4 * o + t) / 5, "наши + CatBoost команды": np.mean(ours + [rc], axis=0),
       "наши + нейросеть команды": np.mean(ours + [rn], axis=0)}
u = pd.factorize(val.user_id.values)[0]
nu, rng, res = u.max() + 1, np.random.default_rng(1), {}
for name, s in VAR.items():
    r = {"V": float(roc_auc_score(y, s)), "V_вторая_половина": float(roc_auc_score(y[late], s[late])), "n": int(len(y))}
    if name not in ("наши четыре (s6)", "пара команды по правилам"):
        d = []
        for _ in range(200):
            w = np.bincount(rng.integers(0, nu, nu), minlength=nu)[u].astype(float)
            m = w > 0
            d.append(roc_auc_score(y[m], s[m], sample_weight=w[m]) - roc_auc_score(y[m], o[m], sample_weight=w[m]))
        r["delta_V"] = r["V"] - float(roc_auc_score(y, o))
        r["ci95"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    res[name] = r
    print(name, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
res["корреляция рангов наших и пары команды"] = float(np.corrcoef(o, t)[0, 1])
(OUTF / "team_blend.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
