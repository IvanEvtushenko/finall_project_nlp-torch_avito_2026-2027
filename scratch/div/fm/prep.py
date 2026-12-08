"""Поля для факторизационных машин: каждая колонка матрицы -> дискретный код, плюс сырые id устройства и объявления.

Числа -> квантильные корзины (границы только по train, пропуск — корзина 0). Категории *_code (уже перекодированы
по частоте в train, новые значения — NaN) -> пропуск 0, редкие (< MINC в train) 1, остальные 2+.
id устройства (u) и объявления (i) из кеша стенда по rid; редкость id считает train_fm.py по своим обучающим строкам.
Запуск из корня репозитория: python scratch/div/fm/prep.py   (процессор, ~2 мин)
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "3")
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import yaml

pa.set_cpu_count(3)
ROOT = Path(__file__).resolve().parents[3]
MAT = ROOT / "data/strict/stages/matrices/2a11a62f0764"
CACHE = ROOT / "data/strict/cache"
OUT = Path(__file__).resolve().parent / "data"
NB = 32          # корзин на число
MINC = 20        # порог редкости значения категории (по train)


def train_rids():
    """rid строк mat_train: как run.Data().matrix(blocks) — строки блока по rid, без сессий, начатых до b0."""
    a = pd.read_parquet(CACHE / "base.parquet", columns=["rid", "t", "s"])
    assert (a.rid.values == np.arange(len(a))).all()
    t = a.t.values
    s_start = a.groupby("s").t.transform("min").values
    blocks = yaml.safe_load((ROOT / "config/strict.yaml").read_text())["train_blocks"]
    out = []
    for b0, b1, _ in blocks:
        rows = np.flatnonzero((t >= b0) & (t < b1))
        out.append(rows[s_start[rows] >= b0])
    return np.concatenate(out)


def main():
    OUT.mkdir(exist_ok=True)
    tr = pd.read_parquet(MAT / "mat_train.parquet")
    feats = [c for c in tr.columns if c != "y"]
    ytr = tr.y.values.astype(np.float32)
    rid_tr = train_rids()
    assert len(rid_tr) == len(tr), (len(rid_tr), len(tr))
    base = pd.read_parquet(CACHE / "base.parquet", columns=["rid", "u", "i", "price", "hour", "cat"])
    lab = pd.read_parquet(CACHE / "labels.parquet").set_index("rid").clicked
    # сверка порядка: поля строки и метка совпадают
    for c in ("price", "hour"):
        x, z = tr[c].values, base[c].values[rid_tr].astype(np.float32)
        assert np.array_equal(np.isnan(x), np.isnan(z)) and np.allclose(x[~np.isnan(x)], z[~np.isnan(z)]), c
    assert np.array_equal(lab.reindex(rid_tr).values.astype(np.float32), ytr)
    print("порядок строк train сверен:", len(rid_tr))

    evs = {w: pd.read_parquet(MAT / f"mat_{w}_eval.parquet") for w in ("V8", "V", "TEST")}
    codes = {w: [] for w in ["train"] + list(evs)}
    names, cards = [], []
    for c in feats:
        x = tr[c].values
        if c.endswith("_code"):
            vc = pd.Series(x[~np.isnan(x)]).value_counts()
            keep = vc.index[vc.values >= MINC].values
            m = pd.Series(np.arange(2, 2 + len(keep)), index=keep)
            f = lambda v: np.where(np.isnan(v), 0, pd.Series(v).map(m).fillna(1).values).astype(np.int32)
            card = 2 + len(keep)
        else:
            xv = x[~np.isnan(x)]
            u = np.unique(xv)
            if len(u) <= NB:
                edges = u[1:]                       # каждое значение — своя корзина
            else:
                edges = np.unique(np.quantile(xv, np.linspace(0, 1, NB + 1)[1:-1]))
            f = lambda v, e=edges: np.where(np.isnan(v), 0, np.searchsorted(e, v, side="right") + 1).astype(np.int32)
            card = len(edges) + 2
        z = f(x)
        if len(np.unique(z)) < 2:
            continue                                # постоянное поле
        names.append(c); cards.append(card)
        codes["train"].append(z.astype(np.int16))
        for w, ev in evs.items():
            codes[w].append(f(ev[c].values).astype(np.int16))
    print("полей из матрицы:", len(names), "сумма словарей:", sum(cards))
    np.save(OUT / "X_train.npy", np.stack(codes["train"], 1))
    np.save(OUT / "y_train.npy", ytr)
    np.save(OUT / "ids_train.npy", base[["u", "i"]].values[rid_tr].astype(np.int64))
    np.save(OUT / "rid_train.npy", rid_tr)
    for w, ev in evs.items():
        np.save(OUT / f"X_{w}.npy", np.stack(codes[w], 1))
        np.save(OUT / f"ids_{w}.npy", base[["u", "i"]].values[ev.rid.values].astype(np.int64))
        ev[["rid", "row_id", "y"]].to_parquet(OUT / f"meta_{w}.parquet", index=False)
    pd.DataFrame({"field": names, "card": cards}).to_csv(OUT / "fields.csv", index=False)
    print({w: len(ev) for w, ev in evs.items()})


if __name__ == "__main__":
    main()
