"""Подготовка входов сети seq (только процессор): строки, лента прошлых показов устройства, выданная история, поля A.

Запуск из корня репозитория: python scratch/div/seq/prep.py  -> scratch/div/seq/cache/prep.npz (около минуты)

Правила (что обеспечивает этот файл):
  - обучающие строки — блоки [480, 2880) по 480 мин из config/strict.yaml с тем же отсевом сессий, начавшихся до
    начала блока (src/strict/run.py: Data.matrix, purge); порядок как в mat_train, проверяется по y и полям A;
  - строки окон V8, V, TEST — rid из готовых eval-матриц (purge=False), меток val/test здесь нет вовсе;
  - лента: последние LB показов того же устройства с минутой строго меньше минуты строки (assert ниже);
  - «повтор пары» у события ленты — повтор того же (устройство, объявление) за 1..4 минуты; сеть видит его только
    у событий с t' + 4 < t, т.е. сам повтор тоже строго раньше минуты строки (флаг echo_ok считается в seq.py);
  - метки (clicked) не читаются этим файлом совсем: в последовательностях их нет.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "3")
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.strict.geo import Key  # noqa: E402  (ключ «устройство/пара × минута» с быстрым поиском прошлого)

CACHE = ROOT / "data/strict/cache"
MAT = ROOT / "data/strict/stages/matrices/2a11a62f0764"
OUT = Path(__file__).resolve().parent / "cache"
BLOCKS = [(b, b + 480) for b in range(480, 2880, 480)]       # config/strict.yaml: train_blocks
ECHO = 4
LB, LA = 30, 30                                              # длина ленты и выданной истории
A = ['price', 'image_count', 'delivery_available', 'seller_rating', 'seller_reviews', 'seller_is_pro', 'has_image',
     'history_count', 'hour', 'category_code', 'subcategory_code', 'product_kind_code', 'clothing_kind_code',
     'listing_kind_code', 'sale_kind_code', 'condition_clothing_code', 'condition_furniture_code', 'color_code',
     'availability_code', 'shoe_size_code', 'size_code', 'brand_code', 'audience_code', 'shoe_kind_women_code',
     'shoe_kind_men_code', 'bag_kind_code', 'material_code', 'product_type_code', 'materials_code',
     'lighting_kind_code', 'season_code', 'condition_code']
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    a = pd.read_parquet(CACHE / "base.parquet", columns=["rid", "split", "t", "hour", "price", "u", "s", "i"])
    assert (a.rid.values == np.arange(len(a))).all()
    t, u, s, i = (a[c].values.astype(np.int64) for c in ("t", "u", "s", "i"))
    n_all, n_items = len(a), 140823
    s_start = a.groupby("s").t.transform("min").values

    # обучающие строки в порядке mat_train
    tr = []
    for b0, b1 in BLOCKS:
        r = np.flatnonzero((t >= b0) & (t < b1))
        tr.append(r[s_start[r] >= b0])
    rid_tr = np.concatenate(tr)
    mt = pd.read_parquet(MAT / "mat_train.parquet", columns=A + ["y"])
    assert len(mt) == len(rid_tr), (len(mt), len(rid_tr))
    assert t[rid_tr].max() < 2880
    lab = pd.read_parquet(CACHE / "labels.parquet").clicked.values       # только для сверки порядка строк train
    assert np.array_equal(lab[rid_tr].astype(np.float32), mt.y.values.astype(np.float32))
    assert np.array_equal(a.hour.values[rid_tr], mt.hour.values)
    assert np.allclose(np.nan_to_num(a.price.values[rid_tr].astype(np.float64), nan=-1),
                       np.nan_to_num(mt.price.values.astype(np.float64), nan=-1))
    log("train", len(rid_tr), "порядок совпал с mat_train")
    del lab

    # лента: ключ устройства
    K = Key(u, t)
    Kui = Key(pd.MultiIndex.from_arrays([u, i]).factorize()[0], t)
    nxt = Kui.next_t(t + 1)
    echo = ((nxt - t) <= ECHO).astype(np.int8)                    # NaN -> 0; повтор пары у события ленты

    def feed(rid):
        tq = t[rid]
        p = K.pos(tq, rid)                                         # всё левее в порядке ключа — то же u и t' < t
        st = K.pos(np.zeros_like(tq), rid)
        j = p[:, None] - 1 - np.arange(LB)[None]
        ok = j >= st[:, None]
        b = np.where(ok, K.order[np.maximum(j, 0)], n_all)
        real = b < n_all
        bb = np.where(real, b, 0)
        assert (u[bb][real] == np.broadcast_to(u[rid][:, None], b.shape)[real]).all()
        assert (t[bb][real] < np.broadcast_to(tq[:, None], b.shape)[real]).all()
        return b.astype(np.int32)

    # выданная история
    H = pd.read_parquet(CACHE / "hist.parquet", columns=["u", "h_i", "rank", "hours"]).sort_values(["u", "rank"])
    H = H[H["rank"] <= LA]
    us = np.unique(H.u.values)
    hu = np.searchsorted(us, H.u.values)
    pos = H.groupby("u").cumcount().values
    HA_item = np.full((len(us) + 1, LA), n_items, np.int32)
    HA_side = np.zeros((len(us) + 1, LA, 2), np.float32)
    HA_item[hu, pos] = H.h_i.values
    HA_side[hu, pos, 0] = np.log1p(H.hours.values.clip(0)) / np.log1p(168.0)
    HA_side[hu, pos, 1] = H["rank"].values / LA
    hidx = np.full(int(u.max()) + 1, len(us), np.int64)
    hidx[us] = np.arange(len(us))

    out = dict(ev_item=i.astype(np.int32), ev_t=t.astype(np.int32), ev_s=s.astype(np.int32), ev_echo=echo,
               HA_item=HA_item, HA_side=HA_side)
    sets = {"tr": (rid_tr, mt)}
    for w in ("V8", "V", "TEST"):
        m = pd.read_parquet(MAT / f"mat_{w}_eval.parquet", columns=A + ["rid", "row_id"])
        sets[w] = (m.rid.values.astype(np.int64), m)
        lo, hi = {"V8": (3360, 3840), "V": (2880, 3840), "TEST": (3840, 4320)}[w]
        assert t[m.rid.values].min() >= lo and t[m.rid.values].max() < hi
        out[f"row_id_{w}"] = m.row_id.values
    for k, (rid, m) in sets.items():
        out[f"rid_{k}"] = rid
        out[f"b_{k}"] = feed(rid)
        out[f"h_{k}"] = hidx[u[rid]].astype(np.int32)
        out[f"A_{k}"] = m[A].to_numpy(np.float32)
        log(k, len(rid), "с лентой", round(float((out[f"b_{k}"][:, 0] < n_all).mean()), 3),
            "с историей", round(float((out[f"h_{k}"] < len(us)).mean()), 3),
            "событий ленты в среднем", round(float((out[f"b_{k}"] < n_all).sum(1).mean()), 2))
    out["y_tr"] = mt.y.values.astype(np.float32)
    out["t_tr"] = t[rid_tr].astype(np.int32)
    np.savez(OUT / "prep.npz", **out)
    log("записано", OUT / "prep.npz")


if __name__ == "__main__":
    main()
