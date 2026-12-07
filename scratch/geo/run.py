"""Общие куски прогонов: сборка матрицы для раскладки блоков, обучение LightGBM, замер AUC.

Фолды:
  V   : обучение на блоках до 2880, проверка на val целиком (метки до 2880) — сравнимо с цифрами команды на V;
  V8  : обучение на блоках до 3360, проверка на val 08:00–16:00 (метки до 3360) — 8 часов без меток, как у test;
  T3  : обучение на блоках до 2400, проверка на вечере 20.10 (метки до 2400) — те же часы суток, что у test.
"""
import json
import os
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geo

FOLDS = {"V": (2880, 3840), "V8": (3360, 3840), "T3": (2400, 2880), "TEST": (3840, 4320)}
LGB = dict(objective="binary", learning_rate=0.04, num_leaves=63, min_data_in_leaf=150, feature_fraction=0.5,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=20.0, max_bin=255, verbose=-1, num_threads=int(os.environ.get("GEO_THREADS", "6")))


class Data:
    """Строки, ключи, лента и поля строки. Признаки меток достраиваются по блокам."""

    def __init__(self):
        self.a = geo.load()
        self.keys = geo.make_keys(self.a)
        self.S = geo.build_stream(self.a, self.keys)
        if not os.environ.get("GEO_OWNREQ"):   # правило организаторов: строки той же минуты, включая свой запрос, не используем
            self.S = self.S[[c for c in self.S.columns if not c.startswith("req_")]]
        meta = json.loads((geo.CACHE / "meta.json").read_text())
        self.A = meta["groups"]["A"]
        # Коды категорий в кеше стенда упорядочены по частоте по train+val+test: для модели это взгляд на более поздние
        # строки. Перекодируем по частоте только в train; значение, которого в train не было, получает NaN.
        # В self.a коды остаются прежними: по ним идут только сравнения на равенство (ключи и история).
        self.Af = self.a[self.A].copy()
        in_train = self.a.split.values == 0
        for c in self.A:
            if c.endswith("_code"):
                order = self.a.loc[in_train, c].value_counts().index
                self.Af[c] = self.a[c].map(pd.Series(np.arange(len(order), dtype=np.float32), index=order)).astype("float32")
        self.extra = {}
        geo.log("data", self.a.shape, "stream", self.S.shape, "A", len(self.A))

    def add(self, name, frame):
        """Подключить не зависящие от блока признаки (индекс rid)."""
        self.extra[name] = frame.astype("float32")

    def matrix(self, blocks, rule="full", purge=True, use=("A", "S", "L"), block_feats=None):
        """Матрица признаков для блоков. Возвращает (X, y, rid, b0)."""
        a = self.a
        L = geo.build_labels(a, self.keys, blocks, rule)
        rid = L.index.values
        parts = []
        if "A" in use:
            parts.append(self.Af.loc[rid].reset_index(drop=True))
        if "S" in use:
            parts.append(self.S.loc[rid].reset_index(drop=True))
        if "L" in use:
            parts.append(L.drop(columns=["b0", "cut"]).reset_index(drop=True))
        for name, frame in self.extra.items():
            if name in use:
                parts.append(frame.reindex(rid).reset_index(drop=True))
        if block_feats is not None:
            for fn in block_feats:
                f = fn(self, blocks)
                assert (f.index.values == rid).all()
                parts.append(f.reset_index(drop=True))
        X = pd.concat(parts, axis=1)
        y = a.y.values[rid]
        b0 = L.b0.values
        if purge:   # сессии, начавшиеся до границы блока: в test таких нет
            keep = a.s_start.values[rid] >= b0
            X, y, rid, b0 = X[keep].reset_index(drop=True), y[keep], rid[keep], b0[keep]
        return X, y, rid, b0


def fit(Xtr, ytr, Xte, yte=None, rounds=800, seed=0, params=None, every=100, verbose=True, weight=None):
    """LightGBM. Возвращает (прогноз на Xte, модель, {число деревьев: AUC})."""
    p = dict(LGB, seed=seed)
    if params:
        p.update(params)
    dtr = lgb.Dataset(Xtr, ytr, weight=weight, free_raw_data=False)
    m = lgb.train(p, dtr, num_boost_round=rounds)
    curve = {}
    if yte is not None:
        for k in range(every, rounds + 1, every):
            curve[k] = float(roc_auc_score(yte, m.predict(Xte, num_iteration=k)))
        if verbose:
            geo.log("  кривая", {k: round(v, 5) for k, v in curve.items()})
    return m.predict(Xte), m, curve


def auc(y, p):
    return float(roc_auc_score(y, p))
