"""Общие куски прогонов: сборка матрицы для раскладки блоков, обучение LightGBM, замер AUC.

Перенесено из scratch/geo/run.py без изменения логики. Окна проверки и параметры LightGBM задаются в конфиге
(windows, models.lgb); число потоков LGB["num_threads"] выставляет pipeline.configure.
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import geo

LGB = dict(objective="binary", learning_rate=0.04, num_leaves=63, min_data_in_leaf=150, feature_fraction=0.5,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=20.0, max_bin=255, verbose=-1, num_threads=6)


def row_fields(a):
    """Семейство A: поля строки (список колонок и таблица) — вынесено из Data.__init__ без изменений, нужно и audit."""
    meta = json.loads((geo.CACHE / "meta.json").read_text())
    A = meta["groups"]["A"]
    # Коды категорий в кеше стенда упорядочены по частоте по train+val+test: для модели это взгляд на более поздние
    # строки. Перекодируем по частоте только в train; значение, которого в train не было, получает NaN.
    # В a коды остаются прежними: по ним идут только сравнения на равенство (ключи и история).
    Af = a[A].copy()
    in_train = a.split.values == 0
    for c in A:
        if c.endswith("_code"):
            order = a.loc[in_train, c].value_counts().index
            Af[c] = a[c].map(pd.Series(np.arange(len(order), dtype=np.float32), index=order)).astype("float32")
    return A, Af


class Data:
    """Строки, ключи, лента и поля строки. Признаки меток достраиваются по блокам."""

    def __init__(self):
        self.a = geo.load()
        self.keys = geo.make_keys(self.a)
        self.S = geo.build_stream(self.a, self.keys)
        # правило организаторов: строки той же минуты, включая свой запрос, не используем
        self.S = self.S[[c for c in self.S.columns if not c.startswith("req_")]]
        self.A, self.Af = row_fields(self.a)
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


def fit(Xtr, ytr, rounds=800, seed=0, params=None, weight=None):
    """LightGBM. Возвращает модель (прогноз и кривые по окнам считает вызывающий)."""
    p = dict(LGB, seed=seed)
    if params:
        p.update(params)
    dtr = lgb.Dataset(Xtr, ytr, weight=weight, free_raw_data=False)
    return lgb.train(p, dtr, num_boost_round=rounds)


def auc(y, p):
    return float(roc_auc_score(y, p))
