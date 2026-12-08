"""Состав обучающих строк: весь train со свежими метками против строгой геометрии (метки отстают на 16–24 ч, как у test).

Проверочные окна те же, что везде: V8 — вторая половина val с метками до 16:00 20.10 (отставание как у test),
V — весь val с метками до конца train. Признаки проверочных строк во всех вариантах одинаковые, меняются только обучающие.
Запуск: GEO_OUT=scratch/geo/out_full python scratch/geo/exp_fulltrain.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feats8
import harness

G16 = list(harness.TRAIN)                                       # 3 блока, 541 тыс. строк, отставание 16–24 ч
G0 = [(b, b + 480, b) for b in range(480, 2880, 480)]           # 5 блоков, весь train после первых 8 часов, отставание 0–8 ч
G8 = [(b, b + 480, b - 480) for b in range(960, 2880, 480)]
BASE_DROP = list(harness.DROP)
VARIANTS = [
    ("как в итоге: 16–24 ч", G16, []),
    ("весь train, свежие метки", G0, []),
    ("весь train, свежие, без t_from_b0", G0, ["t_from_b0"]),
    ("весь train, три отставания", G0 + G8 + G16, []),
]
D = harness.data()
for name, blocks, drop in VARIANTS:
    harness.TRAIN = blocks
    harness.DROP = BASE_DROP + drop
    harness.measure(D, name, block_feats=[feats8.content_feats], folds=("V8", "V"))
