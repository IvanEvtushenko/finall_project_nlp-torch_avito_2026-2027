"""Состав смеси из готовых прогнозов этапов: AUC на окне с отступом и на всём val, разность с нынешней смесью s6
(четыре модели поровну) с интервалом по парному бутстрепу. Метки val идут только в подсчёт AUC."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
from member_eval import ST, RAW, rk, boot_diff

M = {  # участник: папка с pred_<окно>.parquet
    "nn8": ST / "nn/9bb6208b0a88", "nn16": ST / "nn/63b06416ba63",
    "xgb3": ST / "xgb/d203d0f6e7a8", "xgb6": ST / "xgb/e5a07a85e393", "xgb6d9": ST / "xgb/07101dd6d6e1",
    "lgb3": ST / "lgb/25025d1d5341", "lgb6": ST / "lgb/5524cf92d316",
    "cat2": ST / "cat/49a613d0afc1", "cat3": ST / "cat/c4c877d39ed6",
}
for a in sys.argv[1:]:          # доп. участники: имя=папка
    k, v = a.split("="); M[k] = Path(v)
C = {  # состав: {участник: вес}
    "s6 (нынешний): 4 поровну": dict(nn8=1, xgb3=1, lgb3=1, cat2=1),
    "больше сидов + XGB глубины 9, 4 поровну": dict(nn16=1, xgb6d9=1, lgb6=1, cat3=1),
    "сеть 1/2 + три дерева по 1/6 (s6)": dict(nn8=3, xgb3=1, lgb3=1, cat2=1),
    "сеть 1/2 + три дерева по 1/6 (сиды, d9)": dict(nn16=3, xgb6d9=1, lgb6=1, cat3=1),
    "сеть + LightGBM (s6)": dict(nn8=1, lgb3=1),
    "сеть + LightGBM (сиды)": dict(nn16=1, lgb6=1),
    "сеть 1/2 + LGB 1/4 + XGB d9 1/4": dict(nn16=2, lgb6=1, xgb6d9=1),
    "сеть 1/2 + LGB 1/4 + XGB d9 1/4 (сеть 8 сидов)": dict(nn8=2, lgb6=1, xgb6d9=1),
    "сеть 2 + LGB 2 + XGB d9 1": dict(nn16=2, lgb6=2, xgb6d9=1),
    "сеть 2 + LGB 2 + XGB d9 1 + Cat 1": dict(nn16=2, lgb6=2, xgb6d9=1, cat3=1),
}
val = pd.read_parquet(RAW, columns=["row_id", "user_id", "clicked"]).set_index("row_id")
rows = []
for win in ("V8", "V"):
    P = {m: pd.read_parquet(d / f"pred_{win}.parquet").set_index("row_id").p for m, d in M.items()}
    idx = P["lgb3"].index
    P = {m: rk(s.reindex(idx).values.astype(float)) for m, s in P.items()}
    v = val.reindex(idx); y = v.clicked.values.astype(float); users = pd.factorize(v.user_id)[0]
    S = {c: sum(w * P[m] for m, w in ws.items()) / sum(ws.values()) for c, ws in C.items()}
    base = S["s6 (нынешний): 4 поровну"]
    if win == "V8":
        print("одиночные AUC:", {m: round(roc_auc_score(y, p), 5) for m, p in P.items()})
    for c, s in S.items():
        se, lo, hi = boot_diff(s, base, y, users) if s is not base else (0, 0, 0)
        rows.append(dict(состав=c, окно=win, auc=roc_auc_score(y, s), разность=roc_auc_score(y, s) - roc_auc_score(y, base), lo=lo, hi=hi))
r = pd.DataFrame(rows).pivot(index="состав", columns="окно", values=["auc", "разность", "lo", "hi"])
r.columns = [f"{a}_{b}" for a, b in r.columns]
r = r[["auc_V8", "разность_V8", "lo_V8", "hi_V8", "auc_V", "разность_V", "lo_V", "hi_V"]].sort_values("разность_V8", ascending=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
print(r.to_string(float_format=lambda x: f"{x:.5f}"))
