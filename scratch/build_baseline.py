"""Считает базовые AUC стенда и сохраняет их в кеш.

Запуск: python scratch/build_baseline.py [--null]
Три набора (A, B, C), два фолда (V, T3), три сида: 18 фитов, несколько минут.
С флагом --null дополнительно меряет нулевой прирост на случайных колонках (ещё 24 фита).
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import lab

SEEDS = (0, 1, 2)
NULL_TRIALS = 3
NULL_COLS = 6


def build_baseline():
    """AUC каждого набора на каждом фолде по сидам; прогнозы сида 0 сохраняются для разбора."""
    result = {}
    for fold in lab.FOLDS:
        result[fold] = {}
        for feature_set in lab.SETS:
            Xtr, ytr, Xte, yte = lab.load_xy(fold, feature_set)
            result[fold][feature_set] = {}
            for seed in SEEDS:
                pred, _ = lab.fit_predict(Xtr, ytr, Xte, seed=seed)
                result[fold][feature_set][str(seed)] = round(lab.auc(yte, pred), 6)
                if seed == 0:
                    out = pd.DataFrame({"rid": Xte.index.values, "p": pred.astype("float32")})
                    out.to_parquet(lab.CACHE / f"pred_{fold}_{feature_set}.parquet", index=False)
            print(f"фолд {fold} набор {feature_set}: {result[fold][feature_set]}", flush=True)
    (lab.CACHE / "baseline.json").write_text(json.dumps(result))
    return result


def measure_null():
    """Прирост от случайных колонок: столько даёт шум. Половина колонок помечена как взгляд вперёд."""
    rng = np.random.RandomState(123)
    index = np.concatenate([lab.block(b, []).index.values for b in ("T1", "T2", "T3", "V")])
    for trial in range(NULL_TRIALS):
        names = [f"noise{trial}_{j}" for j in range(NULL_COLS)]
        noise = pd.DataFrame(rng.randn(len(index), NULL_COLS).astype("float32"), index=index, columns=names)
        lab.evaluate(noise, lookahead_cols=names[: NULL_COLS // 2], folds=("V", "T3"), sets=("B", "C"),
                     seeds=(0, 1), label=f"шум {trial}")


if __name__ == "__main__":
    started = time.time()
    build_baseline()
    if "--null" in sys.argv:
        measure_null()
    print(f"готово за {time.time() - started:.0f} с")
