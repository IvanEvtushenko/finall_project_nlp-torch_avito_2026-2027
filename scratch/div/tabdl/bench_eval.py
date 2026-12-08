"""Оценка на хвосте train для готовых прогнозов: python scratch/div/tabdl/bench_eval.py <файл.npy или папка> ...
Папка — среднее её seed*_tail.npy. «control» — сиды 3..5 нынешней сети как участник (прирост от «ещё той же сети»)."""
import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tabdl import BENCH, tail_report

for a in sys.argv[1:]:
    if a == "control":
        p = np.mean([np.load(BENCH / f"tail_nn_s{s}.npy") for s in (3, 4, 5)], 0)
    elif Path(a).is_dir():
        fs = sorted(glob.glob(f"{a}/seed*_tail.npy"))
        p = np.mean([np.load(f) for f in fs], 0)
        a = f"{a} ({len(fs)} сид.)"
    else:
        p = np.load(a)
    print(tail_report(p, f"{a}: "))
