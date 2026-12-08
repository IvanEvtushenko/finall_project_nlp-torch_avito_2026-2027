"""Объединение с признаками команды: наши признаки + их входы, разрешённые правилами, в двух составах обучающих строк.

Их входы: 141 инженерный вход широкого CatBoost из research/ (без сырых полей), выгружены по row_id скриптом
final_project_team_strict/strict_compare/export_strict_features.py. Делятся на две части:
  без меток (109) — считаются по показам из прошлых минут и выданной истории; годятся для любого окна и для test;
  по меткам (32)  — заморожены на начало своего блока: у строк val это метки всего train. На окне V8 (метки обрезаны
                    на 16:00 20.10) они свежее, чем будут у test, поэтому с ними меряем только весь val.
Составы обучающих строк: G16 — как в итоге (3 блока, метки отстают на 16–24 ч); G0 — весь train после первых 8 часов,
метки свежие (отставание 0–8 ч).
Запуск: GEO_OUT=scratch/geo/out_full python scratch/geo/exp_union.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feats8
import geo
import harness

SRC = Path("/home/ivan/Desktop/MIPT_2026-2027_hw/final_project_team_strict/strict_compare")
names = json.loads((SRC / "strict_features.json").read_text())
MOVE = ["tm_context_ctr_item_state", "tm_context_n_item_state"]      # на всякий случай считаем зависящими от меток
LF = [c for c in names["label_free"] if c not in MOVE]
LB = names["label_based"] + MOVE
raw = pd.read_parquet(geo.CACHE / "raw.parquet", columns=["rid", "row_id"])
tm = raw.merge(pd.read_parquet(SRC / "strict_features.parquet").drop(columns="block"), on="row_id", how="left",
               validate="one_to_one").drop(columns="row_id").set_index("rid").sort_index()
assert len(tm) == len(raw) and tm[LF].notna().any(axis=1).mean() > 0.99
geo.log(f"их входы: без меток {len(LF)}, по меткам {len(LB)}, строк {len(tm)}")

G16 = list(harness.TRAIN)
G0 = [(b, b + 480, b) for b in range(480, 2880, 480)]
BASE_DROP = list(harness.DROP)
C = [feats8.content_feats]
RUNS = [  # имя, обучающие блоки, их колонки, окна, что выбросить
    ("наши, как в итоге", G16, None, ("V8", "V"), []),
    ("наши + их без меток", G16, LF, ("V8", "V"), []),
    ("наши + все их", G16, LF + LB, ("V",), []),
    ("весь train: наши + их без меток", G0, LF, ("V8", "V"), []),
    ("весь train: наши + все их", G0, LF + LB, ("V",), []),
    ("весь train: наши", G0, None, ("V8", "V"), []),
    ("весь train: наши + их б/м, без t_from_b0", G0, LF, ("V8", "V"), ["t_from_b0"]),
]
D = harness.data()
for name, blocks, cols, folds, drop in RUNS:
    harness.TRAIN = blocks
    harness.DROP = BASE_DROP + drop
    harness.measure(D, name, block_feats=C, static=None if cols is None else {"TM": tm[cols]}, folds=folds)
