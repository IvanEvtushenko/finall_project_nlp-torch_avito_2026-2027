"""Файлы прогноза из выходов knn.py: среднее варианта по нескольким пространствам (сидам).
Запуск: python scratch/div/local/mk.py <вариант, напр. u1000> <папка> emb0 emb1 emb2
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent
C = D / "cache"
VARS = ["u20", "u50", "u100", "u200", "u500", "u1000", "g50", "g200"]
var, out, sps = sys.argv[1], D / sys.argv[2], sys.argv[3:]
out.mkdir(exist_ok=True)
for w in ("V8", "V", "TEST"):
    p = np.mean([np.load(C / f"knn_{sp}_{w}.npy")[:, VARS.index(var)] for sp in sps], 0)
    pd.read_parquet(C / f"meta_{w}.parquet").assign(p=p.astype(np.float32)).to_parquet(out / f"pred_{w}.parquet", index=False)
tail = np.mean([np.load(C / f"knn_{sp}_tail.npy")[:, VARS.index(var)] for sp in sps], 0)
from sklearn.metrics import roc_auc_score
print(out.name, "хвост train AUC", round(roc_auc_score(np.load(C / "y_train.npy")[729270:], tail), 5))
