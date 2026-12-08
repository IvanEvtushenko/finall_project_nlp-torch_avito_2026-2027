"""Развилка «здравое решение против лучшего по метрике»: AUC вариантов на всём val и на его хвостах.
Запуск из корня репозитория: python scratch/prod/fork.py -> scratch/prod/fork.csv. Метки val — только в AUC."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[2]; P = ROOT / "scratch/prod"; ST = ROOT / "data/strict/stages"
TEAM = ROOT.parent / "final_project_team_strict/strict_compare/team_strict_pred_V.parquet"
val = pd.read_parquet(ROOT / "data/raw/val.parquet", columns=["row_id", "day_index", "hour", "minute", "clicked"])
t = val.day_index.astype("int64") * 1440 + val.hour.astype("int64") * 60 + val.minute.astype("int64"); val["t"] = t - t.min() + 2880
val = val.set_index("row_id")
rk = lambda x: rankdata(x) / len(x)
def frame(win):
    meta = pd.read_parquet(P / f"pred/meta_{win}.parquet"); ids = meta.row_id.values
    st = lambda m, k: pd.read_parquet(ST / m / k / f"pred_{win}.parquet").set_index("row_id").p.reindex(ids).values.astype(float)
    npy = lambda k: np.load(P / f"pred/{k}_{win}.npy").astype(float)
    M = dict(nn1=npy("nn1"), lgb1=npy("lgb1"), cat1=npy("cat1"), xgb1=npy("xgb1"), nn8=st("nn", "9bb6208b0a88"), lgb3=st("lgb", "25025d1d5341"),
             xgb3=st("xgb", "d203d0f6e7a8"), cat2=st("cat", "49a613d0afc1"), xgb9=st("xgb", "07101dd6d6e1"), nn16=st("nn", "63b06416ba63"),
             lgb6=st("lgb", "5524cf92d316"), cat3=st("cat", "c4c877d39ed6"))
    if win == "V":
        tm = pd.read_parquet(TEAM).set_index("row_id").reindex(ids); M["v_cat"] = tm.p_cat.values.astype(float); M["v_nn"] = tm.p_nn.values.astype(float)
    v = val.reindex(ids); return M, v.clicked.values.astype(float), v.t.values
mix = lambda M, ws: sum(w * rk(M[k]) for k, w in ws.items()) / sum(ws.values())
C = [  # имя, роль, состав, только V?
    ("Виталий: широкий CatBoost по правилам", "их", dict(v_cat=1), True),
    ("Виталий: нейросеть по правилам", "их", dict(v_nn=1), True),
    ("Виталий: пара его моделей по правилам", "их", dict(v_cat=1, v_nn=1), True),
    ("Пара Виталия + одна наша сеть (1 сид)", "их + минимум", dict(v_cat=1, v_nn=1, nn1=2), True),
    ("Пара Виталия + наша сеть (8 сидов)", "их + минимум", dict(v_cat=1, v_nn=1, nn8=2), True),
    ("Один CatBoost на общих признаках", "их + минимум", dict(cat1=1), False),
    ("Один LightGBM на общих признаках", "их + минимум", dict(lgb1=1), False),
    ("Одна сеть на общих признаках", "их + минимум", dict(nn1=1), False),
    ("Сеть + LightGBM (2 модели)", "оптимум", dict(nn1=1, lgb1=1), False),
    ("Смесь из 16 моделей (наш файл)", "лучшие", dict(nn8=1, xgb3=1, lgb3=1, cat2=1), False),
    ("Сеть ×8 + LightGBM ×3", "лучшие", dict(nn8=1, lgb3=1), False),
    ("Сеть 1/2 + LightGBM 1/4 + XGBoost d9 1/4", "лучшие", dict(nn8=2, lgb3=1, xgb9=1), False),
    ("Больше сидов: 28 моделей поровну", "лучшие", dict(nn16=1, xgb9=1, lgb6=1, cat3=1), False),
    ("Сеть ×8 + LightGBM ×3 + пара Виталия", "лучшие", dict(nn8=2, lgb3=2, v_cat=1, v_nn=1), True),
]
rows = []
for win in ("V", "V8"):
    M, y, tt = frame(win); o = np.argsort(tt, kind="stable")
    masks = {"всё окно": np.ones(len(y), bool), "последние 3 часа": tt >= 3660, "последние 50 тыс. строк": np.isin(np.arange(len(y)), o[-50000:])}
    for name, role, ws, vonly in C:
        if vonly and win != "V": continue
        s = mix(M, ws)
        for mn, m in masks.items():
            rows.append(dict(name=name, role=role, window=win, part=mn, n=int(m.sum()), auc=roc_auc_score(y[m], s[m])))
d = pd.DataFrame(rows); d.to_csv(P / "fork.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 46)
for win in ("V", "V8"):
    x = d[d.window == win].pivot(index=["role", "name"], columns="part", values="auc")[["всё окно", "последние 3 часа", "последние 50 тыс. строк"]]
    print(f"\n=== {win}: n = " + ", ".join(f"{k}: {v}" for k, v in d[d.window == win].groupby("part").n.first().items()))
    print(x.round(5).to_string())
