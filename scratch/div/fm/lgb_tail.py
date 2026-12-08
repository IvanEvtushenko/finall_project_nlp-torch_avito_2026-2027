"""Опорный LightGBM для отбора внутри train: учится на train без последнего блока (параметры s6, сид 0),
прогноз хвоста (последние 266 478 строк) -> data/lgb_tail.npy. Метки val не используются. Процессор, 3 потока."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "3")
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
TAIL = 266_478
tr = pd.read_parquet(ROOT / "data/strict/stages/matrices/2a11a62f0764/mat_train.parquet")
y = tr.pop("y").values
spec = yaml.safe_load((ROOT / "config/strict.yaml").read_text())["models"]["lgb"]
n = len(tr) - TAIL
m = lgb.train(dict(spec["params"], seed=0, num_threads=3), lgb.Dataset(tr.iloc[:n], y[:n]), num_boost_round=spec["rounds"])
p = m.predict(tr.iloc[n:], num_threads=3)
np.save(Path(__file__).resolve().parent / "data/lgb_tail.npy", p)
print("LightGBM на хвосте train: AUC", round(roc_auc_score(y[n:], p), 5))
