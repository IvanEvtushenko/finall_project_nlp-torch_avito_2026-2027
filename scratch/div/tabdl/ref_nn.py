"""Стенд на хвосте: ещё сиды нынешней сети (1..5) на первых 4 блоках train, прогноз хвоста в bench/tail_nn_s<сид>.npy."""
import os, sys
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "3")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, pyarrow as pa, torch
torch.set_num_threads(3); pa.set_cpu_count(3); torch.backends.cuda.matmul.allow_tf32 = True
from src.models import nn as mlp
OUT = Path(__file__).resolve().parent / "bench"
tr = pd.read_parquet(ROOT / "data/strict/stages/matrices/2a11a62f0764/mat_train.parquet")
feats = [c for c in tr.columns if c != "y"]; n = len(tr) - 266_478
res = mlp.fit_predict(tr[feats].iloc[:n], tr.y.values[:n].astype(np.float32), [tr[feats].iloc[n:]], seeds=(1, 2, 3, 4, 5))
for s, r in zip((1, 2, 3, 4, 5), res):
    np.save(OUT / f"tail_nn_s{s}.npy", r[0])
print("готово")
