"""Стенд на хвосте train: нынешняя сеть (1 сид) и XGBoost (1 сид, карта) учатся на первых 4 блоках train,
прогноз на последнем блоке (последние 266 478 строк). Метки val/test не трогаются.
Запуск: scratch/div/gpu.sh python scratch/div/tabdl/ref.py
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from sklearn.metrics import roc_auc_score

torch.set_num_threads(3)
pa.set_cpu_count(3)
torch.backends.cuda.matmul.allow_tf32 = True
MAT = ROOT / "data/strict/stages/matrices/2a11a62f0764"
OUT = Path(__file__).resolve().parent / "bench"
TAIL = 266_478

tr = pd.read_parquet(MAT / "mat_train.parquet")
feats = [c for c in tr.columns if c != "y"]
y = tr.y.values.astype(np.float32)
n_head = len(tr) - TAIL
Xh, Xt = tr[feats].iloc[:n_head], tr[feats].iloc[n_head:]
yh, yt = y[:n_head], y[n_head:]
np.save(OUT / "tail_y.npy", yt)
print("head", Xh.shape, "tail", Xt.shape, "доля кликов", yh.mean(), yt.mean(), flush=True)

from src.models import nn as mlp
t0 = time.time()
p = mlp.fit_predict(Xh, yh, [Xt], seeds=(0,))[0][0]
np.save(OUT / "tail_nn.npy", p)
print(f"nn: AUC хвоста {roc_auc_score(yt, p):.5f}, {time.time() - t0:.0f} c", flush=True)
torch.cuda.empty_cache()

import xgboost as xgb
t0 = time.time()
params = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": "cuda", "eta": 0.03,
          "max_depth": 7, "min_child_weight": 40, "subsample": 0.8, "colsample_bytree": 0.4, "reg_lambda": 30.0,
          "max_bin": 256, "nthread": 3, "seed": 0}
dtr = xgb.QuantileDMatrix(Xh, yh, max_bin=256)
dte = xgb.QuantileDMatrix(Xt, ref=dtr)
m = xgb.train(params, dtr, num_boost_round=500)
q = m.predict(dte)
np.save(OUT / "tail_xgb.npy", q)
print(f"xgb: AUC хвоста {roc_auc_score(yt, q):.5f}, {time.time() - t0:.0f} c", flush=True)
from scipy.stats import spearmanr
print("корреляция рангов nn-xgb на хвосте", spearmanr(p, q).correlation)
