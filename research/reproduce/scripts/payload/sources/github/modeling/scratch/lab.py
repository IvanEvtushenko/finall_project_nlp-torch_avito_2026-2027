"""Стенд для проверки признаков в блочной схеме с обрезкой будущего.

Геометрия блока (b0, b1, cut) в минутах от начала train:
  - строки блока: b0 <= t < b1, их метки НЕИЗВЕСТНЫ (как у test);
  - лента без меток видна для всех строк с t < cut (в том числе самого блока и всего прошлого);
  - метки известны только у строк с t < b0.
Так устроен настоящий test: b0 = 16:00 третьего дня, cut = конец третьего дня.

Блоки: T0 (день 0, 00-16), T1 (день 0, 16-24), T2 (день 1, 00-16), T3 (день 1, 16-24),
       V (val: день 2, 00-16, будущее обрезано в 16:00), TEST (день 2, 16-24, меток нет).
Фолды: "V"  = учимся на T1+T2+T3, проверяем на V;
       "T3" = учимся на T1+T2,    проверяем на T3 (те же часы суток, что у test).

Кеш строится скриптом build_cache.py, базовые AUC скриптом build_baseline.py.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

STAND = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("STAND_CACHE", STAND / "cache"))
FEATS = Path(os.environ.get("STAND_FEATS", STAND / "feats"))
META = json.loads((CACHE / "meta.json").read_text())
BLOCKS = {k: tuple(v) for k, v in META["blocks"].items()}
GROUPS = META["groups"]  # A, causal, look, lab
FOLDS = {"V": (["T1", "T2", "T3"], "V"), "T3": (["T1", "T2"], "T3")}
SETS = {
    "A": GROUPS["A"],                                                      # только поля строки
    "B": GROUPS["A"] + GROUPS["causal"] + GROUPS["lab"],                   # плюс прошлое
    "C": GROUPS["A"] + GROUPS["causal"] + GROUPS["lab"] + GROUPS["look"],  # плюс взгляд вперёд
}
THREADS = int(os.environ.get("STAND_THREADS", "4"))
HGB = dict(max_iter=500, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=100, l2_regularization=1.0)
N_ITEMS = META["n_items"]

# Замер нуля: 6 случайных колонок, 3 повтора, среднее двух сидов. Столько даёт шум, а не сигнал.
NULL_DELTA = {"V": {"B": [-0.0002, -0.0004, -0.0005], "C": [-0.0003, -0.0002, -0.0002]},
              "T3": {"B": [0.0007, 0.0001, 0.0014], "C": [0.0001, -0.0001, 0.0000]}}
# Отсюда правило: прирост настоящий, если он не меньше +0.001 на V и на T3 в наборе C (или на V в наборе B).
# Фолд T3 в наборе B шумный (база по сидам 0.6726, 0.6702, 0.6764): ему верить только при приросте от +0.004.


# ----------------------------------------------------------------- данные
def base(columns=None):
    """Все строки train+val+test БЕЗ меток, индекс rid.

    Поля: split (0 train, 1 val, 2 test), t, day_index, hour, minute, u, r, s, i (целые коды пользователя,
    запроса, сессии, объявления; i = номер строки в эмбеддингах), cat, числовые поля и *_code категориальных.
    """
    cols = None if columns is None else list(dict.fromkeys(["rid"] + list(columns)))
    return pd.read_parquet(CACHE / "base.parquet", columns=cols).set_index("rid")


def rows(block, columns=None):
    """Строки блока (без меток)."""
    b0, b1, _ = BLOCKS[block]
    d = base(None if columns is None else list(columns) + ["t"])
    return d[(d.t >= b0) & (d.t < b1)]


def timeline(block, columns=None):
    """Всё, что видно для блока без меток: строки с t < cut."""
    cut = BLOCKS[block][2]
    d = base(None if columns is None else list(columns) + ["t"])
    return d[d.t < cut]


def labelled(block, columns=None):
    """Размеченное прошлое блока: строки с t < b0 и колонкой clicked."""
    b0 = BLOCKS[block][0]
    d = base(None if columns is None else list(columns) + ["t"])
    d = d[d.t < b0]
    lab = pd.read_parquet(CACHE / "labels.parquet").set_index("rid").clicked
    d = d.assign(clicked=lab.reindex(d.index).values)
    return d[d.clicked.notna()]


def block(name, columns=None):
    """Базовые признаки блока, индекс rid, колонка y (NaN у TEST)."""
    cols = None if columns is None else list(dict.fromkeys(["rid", "y"] + list(columns)))
    return pd.read_parquet(CACHE / f"blk_{name}.parquet", columns=cols).set_index("rid")


def hist():
    """История просмотров до начала train, одна копия на пользователя: u, h_i, rank (1 = самый свежий), hours, поля товара."""
    return pd.read_parquet(CACHE / "hist.parquet")


def items():
    """Атрибуты объявлений, строка i = код объявления (включая объявления, которые есть только в истории)."""
    return pd.read_parquet(CACHE / "items.parquet")


def text_emb():
    """Эмбеддинги текста, (n_items, 384) float16, строка = код объявления."""
    return np.load(CACHE / "text.npy", mmap_mode="r")


def img_emb():
    """Эмбеддинги фото, (n_items, 512) float16, 0.01 нулевых."""
    return np.load(CACHE / "img.npy", mmap_mode="r")


def raw(columns):
    """Сырые строковые поля по rid: row_id, user_id, request_id, session_id, item_id и категориальные как в исходнике."""
    return pd.read_parquet(CACHE / "raw.parquet", columns=["rid"] + list(columns)).set_index("rid")


# ----------------------------------------------------------------- оценка
def auc(y, p):
    return float(roc_auc_score(y, p))


def fit_predict(Xtr, ytr, Xte, seed=0, **params):
    """Обучить бустинг и вернуть (прогнозы, модель). params перекрывают настройки HGB."""
    kw = dict(HGB)
    kw.update(params)
    with threadpool_limits(limits=THREADS, user_api="openmp"):
        m = HistGradientBoostingClassifier(random_state=seed, **kw).fit(Xtr, ytr)
        return m.predict_proba(Xte)[:, 1], m


def load_xy(fold, feature_set="C", extra=None, lookahead_cols=(), train_blocks=None):
    """(Xtr, ytr, Xte, yte) для фолда.

    extra: DataFrame с индексом rid. Колонки lookahead_cols добавляются только к набору C.
    """
    tr_blocks, te_block = FOLDS[fold]
    if train_blocks is not None:
        tr_blocks = list(train_blocks)
    cols = SETS[feature_set]
    tr = pd.concat([block(b, cols) for b in tr_blocks])
    te = block(te_block, cols)
    ytr, yte = tr.pop("y").values, te.pop("y").values
    if extra is not None:
        ex_cols = [c for c in extra.columns if feature_set == "C" or c not in set(lookahead_cols)]
        clash = set(ex_cols) & set(cols)
        if clash:
            raise ValueError(f"имена совпадают с базовыми признаками: {sorted(clash)}")
        miss_te = (~te.index.isin(extra.index)).mean()
        miss_tr = (~tr.index.isin(extra.index)).mean()
        if miss_te > 0 or miss_tr > 0:
            print(f"ВНИМАНИЕ: в extra нет части строк (train {miss_tr:.3f}, test {miss_te:.3f}), там будут NaN")
        ex = extra[ex_cols].astype("float32")
        tr = tr.join(ex.reindex(tr.index))
        te = te.join(ex.reindex(te.index))
    return tr, ytr, te, yte


def baseline():
    """AUC базовых наборов по сидам: {'V': {'A': {'0': ..}, 'B': {...}, 'C': {...}}, 'T3': {...}}."""
    return json.loads((CACHE / "baseline.json").read_text())


def base_pred(fold, feature_set="C"):
    """Прогнозы базовой модели на проверочном блоке фолда (сид 0), Series с индексом rid."""
    return pd.read_parquet(CACHE / f"pred_{fold}_{feature_set}.parquet").set_index("rid").p


def evaluate(extra, lookahead_cols=(), folds=("V",), sets=("C",), seeds=(0,), label="", verbose=True):
    """Прирост AUC от добавления extra к базовому набору, среднее по сидам (сравнение с базой на тех же сидах).

    Быстрый режим по умолчанию: фолд V, набор C, один сид (1 фит).
    Полный: folds=("V", "T3"), sets=("B", "C"), seeds=(0, 1) (8 фитов).
    Порог шума смотри в NULL_DELTA: прирост в пределах этого разброса считать нулём.
    """
    bl = baseline()
    out = {}
    for f in folds:
        out[f] = {}
        for s in sets:
            Xtr, ytr, Xte, yte = load_xy(f, s, extra, lookahead_cols)
            n_extra = Xtr.shape[1] - len(SETS[s])
            b = float(np.mean([bl[f][s][str(k)] for k in seeds]))
            if n_extra == 0:
                out[f][s] = {"base": round(b, 5), "new": None, "delta": None, "n_extra": 0}
                continue
            aucs = [auc(yte, fit_predict(Xtr, ytr, Xte, seed=k)[0]) for k in seeds]
            a = float(np.mean(aucs))
            per_seed = [round(x - bl[f][s][str(k)], 5) for x, k in zip(aucs, seeds)]
            out[f][s] = {"base": round(b, 5), "new": round(a, 5), "delta": round(a - b, 5),
                         "n_extra": int(n_extra), "per_seed_delta": per_seed}
            if verbose:
                print(f"[{label}] фолд {f} набор {s}: база {b:.4f} -> {a:.4f} "
                      f"(прирост {a - b:+.4f}, по сидам {per_seed}, новых колонок {n_extra})", flush=True)
    return out


# ----------------------------------------------------------------- обмен признаками
def save_features(key, df, lookahead_cols=(), note=""):
    """Сохранить признаки (индекс rid, блоки T1, T2, T3, V; по возможности TEST) под ключом key."""
    FEATS.mkdir(exist_ok=True)
    df = df.astype("float32")
    df.index.name = "rid"
    df.reset_index().to_parquet(FEATS / f"{key}.parquet", index=False)
    meta = {"lookahead_cols": list(lookahead_cols), "cols": list(df.columns), "note": note}
    (FEATS / f"{key}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))


def load_features(key):
    """Вернуть (признаки с индексом rid, список колонок со взглядом вперёд)."""
    df = pd.read_parquet(FEATS / f"{key}.parquet").set_index("rid")
    meta = json.loads((FEATS / f"{key}.json").read_text())
    return df, meta["lookahead_cols"]
