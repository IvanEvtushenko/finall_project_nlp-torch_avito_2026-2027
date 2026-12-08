"""Пространство для kNN из самых важных признаков LightGBM (важность по выигрышу, модель lgb/25025d1d5341 seed0).

Берутся NTOP числовых колонок (категории `_code` без порядка, их нет), каждая -> эмпирический ранг по train в [0, 1],
пропуск -> -0.25 (отдельная точка), колонка умножается на корень из доли выигрыша. Все статистики только по train.
Запуск: python scratch/div/local/lgbsp.py 40   -> cache/lgb40_<набор>.npy
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
C = Path(__file__).resolve().parent / "cache"
NTOP = int(sys.argv[1])
feats = (C / "feats.txt").read_text().split("\n")
m = lgb.Booster(model_file=str(ROOT / "data/strict/stages/lgb/25025d1d5341/models/seed0.txt"))
assert m.feature_name() == feats, "порядок колонок модели и матрицы разный"
g = m.feature_importance("gain")
order = [j for j in np.argsort(-g) if not feats[j].endswith("_code")][:NTOP]
share = g[order] / g[order].sum()
print([(feats[j], round(float(s), 3)) for j, s in zip(order, share)])
X = {s: np.load(C / f"X_{s}.npy", mmap_mode="r") for s in ("train", "V8", "V", "TEST")}
out = {s: np.zeros((len(x), NTOP), np.float16) for s, x in X.items()}
for k, j in enumerate(order):
    tr = np.asarray(X["train"][:, j], np.float64)
    srt = np.sort(tr[~np.isnan(tr)])
    for s, x in X.items():
        z = np.asarray(x[:, j], np.float64)
        r = (np.searchsorted(srt, z, "left") + np.searchsorted(srt, z, "right")) / (2 * len(srt))
        out[s][:, k] = np.where(np.isnan(z), -0.25, r) * np.sqrt(share[k])
for s, a in out.items():
    np.save(C / f"lgb{NTOP}_{s}.npy", a)
