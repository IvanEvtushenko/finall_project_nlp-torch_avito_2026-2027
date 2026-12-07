"""CatBoost на процессоре по готовым матрицам mat_<тег>_*: четвёртое семейство для смеси, категории — родные.

Запуск: python scratch/geo/cat_cpu.py <тег>
Обучающие строки у всех фолдов одни и те же (только train), поэтому модель учится один раз на сид и оценивает
V8, V и TEST. Число деревьев фиксировано; кривая AUC по V8 и V печатается только для справки.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score

OUT = Path(os.environ.get("GEO_OUT", Path(__file__).resolve().parent / "out"))   # как в geo.py
SEEDS = (0, 1)
ROUNDS = 600
PARAMS = dict(learning_rate=0.05, depth=7, l2_leaf_reg=30.0, border_count=128, rsm=0.4, thread_count=12, verbose=0)
FOLDS = ("V8", "V", "TEST")
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def main():
    tag = sys.argv[1]
    tr = pd.read_parquet(OUT / f"mat_{tag}_V8_train.parquet")
    feats = [c for c in tr.columns if c != "y"]
    cats = [c for c in feats if c.endswith("_code")]

    def prep(X):
        X = X[feats].copy()
        for c in cats:
            X[c] = X[c].fillna(-1).astype(np.int32).astype(str)
        return X

    ptr = Pool(prep(tr), tr.y.values, cat_features=cats)
    evs = {f: pd.read_parquet(OUT / f"mat_{tag}_{f}_eval.parquet") for f in FOLDS}
    pools = {f: Pool(prep(e), cat_features=cats) for f, e in evs.items()}
    preds = {f: [] for f in FOLDS}
    for seed in SEEDS:
        m = CatBoostClassifier(iterations=ROUNDS, random_seed=seed, **PARAMS).fit(ptr)
        for f in FOLDS:
            preds[f].append(m.predict_proba(pools[f])[:, 1])
            if f != "TEST":
                y = evs[f].y.values
                curve = {k: round(float(roc_auc_score(y, m.predict_proba(pools[f], ntree_end=k)[:, 1])), 5) for k in (200, 400, 600)}
                log("cat", f, "сид", seed, curve)
    for f in FOLDS:
        p = np.mean(preds[f], axis=0)
        evs[f][["rid", "row_id"]].assign(p=p.astype("float32")).to_parquet(OUT / f"pred_{tag}_cat_{f}.parquet", index=False)
        if f != "TEST":
            log("cat", f, "среднее сидов AUC", round(float(roc_auc_score(evs[f].y.values, p)), 5))


if __name__ == "__main__":
    main()
