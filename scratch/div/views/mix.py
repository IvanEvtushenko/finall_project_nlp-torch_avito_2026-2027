"""Смесь видов (среднее рангов готовых прогнозов вариантов) и корреляции рангов с моделями s6 — без меток.

  python scratch/div/views/mix.py corr <вариант> ...            — корреляции на окне с отступом
  python scratch/div/views/mix.py mix <имя> <вариант> ...       — scratch/div/views/<имя>/pred_<окно>.parquet
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

OUT = Path(__file__).resolve().parent
ST = Path(__file__).resolve().parents[3] / "data/strict/stages"
S6 = dict(nn="9bb6208b0a88", xgb="d203d0f6e7a8", lgb="25025d1d5341", cat="49a613d0afc1")


def rk(x):
    return rankdata(x) / len(x)


def corr(names):
    base = {m: pd.read_parquet(ST / m / k / "pred_V8.parquet").set_index("row_id").p for m, k in S6.items()}
    idx = base["lgb"].index
    R = {m: rk(s.values) for m, s in base.items()}
    R.update({n: rk(pd.read_parquet(OUT / n / "pred_V8.parquet").set_index("row_id").p.reindex(idx).values) for n in names})
    keys = list(S6) + names
    C = pd.DataFrame(np.corrcoef([R[k] for k in keys]), index=keys, columns=keys)
    print(C.round(3).to_string())


def mix(name, parts):
    d = OUT / name
    d.mkdir(exist_ok=True)
    for w in ("V8", "V", "TEST"):
        P = [pd.read_parquet(OUT / n / f"pred_{w}.parquet") for n in parts]
        for p in P[1:]:
            assert (p.row_id.values == P[0].row_id.values).all()
        P[0][["rid", "row_id"]].assign(p=np.mean([rk(p.p.values) for p in P], axis=0)).to_parquet(d / f"pred_{w}.parquet", index=False)
    (d / "log.txt").write_text(f"{name}: среднее рангов {', '.join(parts)}\n")


if __name__ == "__main__":
    if sys.argv[1] == "corr":
        corr(sys.argv[2:])
    else:
        mix(sys.argv[2], sys.argv[3:])
