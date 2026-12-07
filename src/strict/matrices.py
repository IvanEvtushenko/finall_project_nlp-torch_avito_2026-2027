"""Признаки и матрицы: обучающая матрица по блокам train и матрицы окон проверки (V8, V, TEST).

Перенесено из scratch/geo/final.py (main до обучения моделей и --dump) без изменения логики. Семейства:
A (поля строки), S (лента показов из строго более ранних минут), L (метки прошлого до границы cut),
H (выданная история), G (граф совместных просмотров, часть про объявление), C (прогноз доли кликов объявления
по его векторам и атрибутам), TM (109 признаков команды без меток, готовая таблица).
Устаревшие семейства final.py (T, T2, T30, TB, R, ctx, K, E, GEO_DROP_DRIFT) не перенесены.

Обучающие блоки одни и те же для всех окон (в final.py TRAIN[fold] совпадал для всех фолдов), поэтому обучающая
матрица одна: mat_train.parquet; окна — mat_<окно>_eval.parquet (колонки y, rid, row_id в конце). Папку задаёт
pipeline.py: paths.stages/matrices/<ключ>.
"""
import json
from pathlib import Path

import pandas as pd

from . import feats2, feats3, feats8, geo, run


def team_columns(table_cols):
    """Колонки tm_* без меток по описи src/strict/team/inputs_strict.csv: вход оставлен (kept) и в пометке причины
    нет «в» (счётчики по меткам). Две колонки контекста состояния объявления помечены там как зависящие от меток."""
    inp = pd.read_csv(Path(__file__).resolve().parent / "team" / "inputs_strict.csv")
    letters = inp.reason.str.extract(r"^\(([а-г,]+)\)")[0].fillna("")
    label_free = set(inp.input[inp.kept.astype(bool) & ~letters.str.contains("в")])
    return [c for c in table_cols if c.startswith("tm_") and c[3:] in label_free]


def team_feats(team_dir):
    """Инженерные входы широкого CatBoost команды (research/), которые считаются только по показам из более ранних минут
    и выданной истории: 109 колонок с приставкой tm_. Входы по меткам и входы с размером запроса сюда не входят.
    Таблица — готовая (team.mode: table) или собранная их кодом (team.mode: build, этап team), см. src/strict/team."""
    import pyarrow.parquet as pq
    src = Path(team_dir) / "strict_features.parquet"
    cols = team_columns(pq.ParquetFile(src).schema_arrow.names)
    raw = pd.read_parquet(geo.CACHE / "raw.parquet", columns=["rid", "row_id"])
    f = raw.merge(pd.read_parquet(src, columns=["row_id"] + cols), on="row_id", how="left", validate="one_to_one")
    assert len(f) == len(raw)
    return f.drop(columns="row_id").set_index("rid").sort_index()


def graph_item(D_, blocks):
    """Граф совместных просмотров: только объявленческая часть, персональная прироста не дала."""
    return feats3.graph_feats(D_, blocks)[list(feats3.ITEM)]


def stand_data():
    """run.Data с выданной историей (H), как harness.data() в scratch/geo; для ноутбуков (analysis/mlp.ipynb)."""
    D = run.Data()
    D.add("H", feats2.history_feats(D.a))
    return D


def stand_matrices(D, cfg, window, block_feats=(), static=None, base=("A", "S", "L", "H"), base_graph=True):
    """Как harness.matrices в scratch/geo: обучающая матрица по cfg["train_blocks"] и матрица окна window.
    Семейства base + static ({имя: DataFrame по rid}), граф G (если base_graph) и block_feats.
    Возвращает (Xtr, ytr, rid_tr, Xte, yte, rid_te) без колонок cfg["drop"]."""
    for name, frame in (static or {}).items():
        D.add(name, frame)
    use = tuple(base) + tuple(static or {})
    bf = ([graph_item] if base_graph else []) + list(block_feats)
    Xtr, ytr, rid_tr, _ = D.matrix([tuple(b) for b in cfg["train_blocks"]], use=use, block_feats=bf)
    Xte, yte, rid_te, _ = D.matrix([tuple(cfg["windows"][window])], use=use, block_feats=bf, purge=False)
    for name in (static or {}):
        D.extra.pop(name)
    drop = [c for c in cfg["drop"] if c in Xtr.columns]
    return Xtr.drop(columns=drop), ytr, rid_tr, Xte.drop(columns=drop), yte, rid_te


def build(cfg, work):
    """Собрать матрицы по конфигу и записать в work. Возвращает {окно: число строк} и размер обучающей матрицы."""
    from .pipeline import team_dir
    use = cfg["families"]
    D = run.Data()
    if "H" in use:
        D.add("H", feats2.history_feats(D.a))
    bf = []
    if "G" in use:
        bf.append(graph_item)
    if "C" in use:   # прогноз доли кликов объявления по его векторам и атрибутам (цель на уровне объявления)
        bf.append(feats8.content_feats)
    if "TM" in use:  # входы команды из research/, разрешённые правилами и не зависящие от меток (см. team_feats)
        D.add("TM", team_feats(team_dir(cfg)))
    raw = pd.read_parquet(geo.CACHE / "raw.parquet", columns=["rid", "row_id"]).set_index("rid").row_id
    drop = cfg["drop"]
    blocks = [tuple(b) for b in cfg["train_blocks"]]
    Xtr, ytr, rid_tr, _ = D.matrix(blocks, use=use, block_feats=bf)
    Xtr = Xtr.drop(columns=drop)
    geo.log("train", Xtr.shape)
    Xtr.assign(y=ytr).to_parquet(work / "mat_train.parquet", index=False)
    sizes = {"train": [int(Xtr.shape[0]), int(Xtr.shape[1])]}
    for name, w in cfg["windows"].items():
        Xte, yte, rid, _ = D.matrix([tuple(w)], use=use, block_feats=bf, purge=False)
        Xte = Xte.drop(columns=drop)
        assert list(Xte.columns) == list(Xtr.columns)
        geo.log(name, "eval", Xte.shape)
        Xte.assign(y=yte, rid=rid, row_id=raw.reindex(rid).values).to_parquet(work / f"mat_{name}_eval.parquet", index=False)
        sizes[name] = [int(Xte.shape[0]), int(Xte.shape[1])]
    (work / "matrices.json").write_text(json.dumps(sizes, indent=1))
    return sizes
