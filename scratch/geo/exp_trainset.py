"""Состав обучающих строк в строгой постановке g2: добавлять ли ранние блоки train, у которых меток мало или нет.

У test метки отстают на 16–24 часа, обучающие блоки G16 повторяют это, но их всего три (541 тыс. строк).
Варианты добавляют ранние строки train с другим отставанием (признак t_from_b0 сообщает его модели). Дублей строк нет.
Запуск: python scratch/geo/exp_trainset.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness

G16 = list(harness.TRAIN)
VARIANTS = {
    "G16 + ранние без меток": G16 + [(480, 960, 0), (960, 1440, 0)],
    "G16 + ранние, метки до 480": G16 + [(480, 960, 480), (960, 1440, 480)],
    "G16 + блок 960 с метками до 480": G16 + [(960, 1440, 480)],
}
D = harness.data()
for name, blocks in VARIANTS.items():
    harness.TRAIN = blocks
    harness.measure(D, name, folds=("V8", "E16"))
