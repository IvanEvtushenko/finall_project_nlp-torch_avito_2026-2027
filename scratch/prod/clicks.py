"""Доля кликов в лучших 20 % показов и условные клики в сутки; шум разностей — парный бутстреп по строкам.
Запуск из корня репозитория после cost.py:  python scratch/prod/clicks.py  ->  scratch/prod/clicks.json"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
ROOT = Path(__file__).resolve().parents[2]; P = ROOT / "scratch/prod"; ST = ROOT / "data/strict/stages"
meta = pd.read_parquet(P / "pred/meta_V8.parquet"); y = meta.y.values; n = len(y)
npy = lambda k: np.load(P / f"pred/{k}_V8.npy").astype(float)
stage = lambda m, k: pd.read_parquet(ST / m / k / "pred_V8.parquet").set_index("row_id").p.reindex(meta.row_id).values.astype(float)
rk = lambda x: rankdata(x) / len(x)
nn8, lgb3, xgb3, cat2 = stage("nn", "9bb6208b0a88"), stage("lgb", "25025d1d5341"), stage("xgb", "d203d0f6e7a8"), stage("cat", "49a613d0afc1")
S = {"только поля строки": npy("lgb1_A"), "+ история и граф": npy("lgb1_A+H+G"), "+ клики прошлых суток": npy("lgb1_A+H+G+L+C"),
     "+ лента показов": npy("lgb1_A+H+G+L+C+S"), "+ признаки команды (один LightGBM, все признаки)": npy("lgb1"),
     "один CatBoost": npy("cat1"), "одна сеть": npy("nn1"), "сеть + LightGBM": (rk(npy("nn1")) + rk(npy("lgb1"))) / 2,
     "смесь из 16 моделей": (rk(nn8) + rk(lgb3) + rk(xgb3) + rk(cat2)) / 4}
SHOWS, SHARE = 10_000_000, 0.2                     # условный сервис: показов-кандидатов в сутки, доля показываемых
def ctr_top(p, yy, share=SHARE):
    k = int(len(p) * share); idx = np.argpartition(-p, k)[:k]; return yy[idx].mean()
res = {"n": n, "ctr_all": float(y.mean()), "shows_per_day": SHOWS, "share": SHARE, "variants": {}}
for k, p in S.items():
    c = ctr_top(p, y); res["variants"][k] = {"ctr_top20": float(c), "clicks_per_day": float(c * SHOWS * SHARE)}
res["random"] = {"ctr_top20": float(y.mean()), "clicks_per_day": float(y.mean() * SHOWS * SHARE)}
PAIRS = [("+ клики прошлых суток", "+ история и граф"), ("+ лента показов", "+ клики прошлых суток"),
         ("+ признаки команды (один LightGBM, все признаки)", "+ лента показов"),
         ("сеть + LightGBM", "+ признаки команды (один LightGBM, все признаки)"), ("смесь из 16 моделей", "сеть + LightGBM"),
         ("сеть + LightGBM", "один CatBoost"), ("сеть + LightGBM", "одна сеть")]
rng = np.random.default_rng(0); B = 400; D = {p: [] for p in PAIRS}
for _ in range(B):
    ix = rng.integers(0, n, n); yy = y[ix]; c = {k: ctr_top(S[k][ix], yy) for k in S}
    for a, b in PAIRS:
        D[(a, b)].append(c[a] - c[b])
res["diffs"] = {}
for (a, b), d in D.items():
    d = np.array(d); pt = res["variants"][a]["ctr_top20"] - res["variants"][b]["ctr_top20"]
    res["diffs"][f"{a} | против | {b}"] = {"ctr": float(pt), "clicks_per_day": float(pt * SHOWS * SHARE),
                                           "lo": float(np.percentile(d, 2.5) * SHOWS * SHARE), "hi": float(np.percentile(d, 97.5) * SHOWS * SHARE)}
(P / "clicks.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
print("CTR всего", round(res["ctr_all"], 4), "| случайный отбор:", round(res["random"]["clicks_per_day"]))
for k, v in res["variants"].items(): print(f"  {k:52s} CTR в лучших 20 % {v['ctr_top20']:.4f}  кликов в сутки {v['clicks_per_day']:,.0f}")
for k, v in res["diffs"].items(): print(f"  {k}: {v['clicks_per_day']:+,.0f} [{v['lo']:+,.0f}; {v['hi']:+,.0f}]")
