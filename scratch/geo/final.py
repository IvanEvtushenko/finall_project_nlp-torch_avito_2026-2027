"""Собрать признаки, обучить LightGBM и сохранить матрицы и прогнозы для V, V8 и TEST в строгой постановке.

Запуск: GEO_GEOM=g2 python scratch/geo/final.py <тег> <семейства через запятую> <модели через запятую> [фолды] [--dump]
Пример: GEO_GEOM=g2 python scratch/geo/final.py s2 A,S,L,H,G lgb V,V8,TEST --dump

Семейства: A (поля строки), S (лента показов из строго более ранних минут), L (метки прошлого до границы cut),
H (выданная история), G (граф совместных просмотров, часть про объявление), C (прогноз доли кликов объявления
по его векторам и атрибутам), K (кластеры объявлений по векторам).
Остальные семейства (T, T2, T30, TB — учитель; R — соседи по запросу; ctx; E) оставлены только как запись
отрицательных или запрещённых правилами вариантов и в итоговый прогон не идут.
Обучающие строки только из train, число деревьев фиксировано заранее. --dump пишет матрицы для nn.py и gbm_gpu.py.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feats2
import feats3
import feats5
import feats6
import feats8
import geo
import run
import teacher

# Геометрия (правила организаторов: val в обучение не идёт; строки той же минуты не используются, см. run.Data).
#   g1    — метки val можно использовать в счётчиках для строк test: граница меток у test = начало test (16:00 21.10);
#   g2    — метки val не используются нигде, кроме выбора модели: граница меток у test = конец train, отставание 16–24 ч;
#   g2mix — как g2, но обучающие строки идут с отставанием 0–8, 8–16 и 16–24 ч (признак t_from_b0 говорит модели, какое);
#   g3    — как g2, но доли кликов объявления у обучающих строк считаются «вне фолда» по всему train (см. g3_blocks).
#   g2f   — как g2, но обучающие строки — весь train после первых 8 часов со свежими метками (отставание 0–8 ч);
#           у проверочных строк и test метки те же, что в g2. Обучающих строк 996 тыс. вместо 541 тыс.
# Блок = (начало, конец, граница известных меток). Обучающие строки во всех вариантах только из train.
GEOM = os.environ.get("GEO_GEOM", "g2")
END = 2880
G0 = [(b, b + 480, b) for b in range(480, END, 480)]
G8 = [(b, b + 480, b - 480) for b in range(960, END, 480)]
G16 = [(b, b + 480, b - 960) for b in range(1440, END, 480)]
if GEOM == "g1":   # V8: вторая половина val с метками утра val в счётчиках — те же условия, что у test
    run.FOLDS = {"V": (2880, 3840, 2880), "V8": (3360, 3840, 3360), "TEST": (3840, 4320, 3840)}
else:              # V8: вторая половина val, метки известны только до 16:00 20.10 — то же отставание 16–24 ч, что у test
    run.FOLDS = {"V": (2880, 3840, 2880), "V8": (3360, 3840, 2400), "TEST": (3840, 4320, 2880)}


def g3_blocks(pool, end=END):
    """g3: в обучении все блоки train. Доли кликов объявления считаются «вне фолда» по меткам train до pool
    (кроме своего блока и часа вокруг), ключи устройства — строго по прошлому с отставанием 16 часов."""
    return [(b, b + 480, max(b - 960, 0), pool) for b in range(480, end, 480)]   # первый блок без графа и меток не берём


if GEOM == "g3":   # граница меток проверочного блока она же конец меток для долей «вне фолда»
    run.FOLDS = {f: b + (b[2],) for f, b in run.FOLDS.items()}
    TRAIN = {f: g3_blocks(b[2]) for f, b in run.FOLDS.items()}
else:
    TRAIN_BLOCKS = {"g1": G0, "g2": G16, "g2mix": G0 + G8 + G16, "g2f": G0}[GEOM]
    TRAIN = {fold: TRAIN_BLOCKS for fold in run.FOLDS}
SEEDS = (0, 1, 2)
DROP = ["lab_hours", "lab_prior"]   # зависят от номера блока, в test выходят за диапазон обучения
MODELS = {
    "lgb": dict(kind="lgb", rounds=600, params=dict(learning_rate=0.02, num_leaves=63, min_data_in_leaf=300,
                                                    feature_fraction=0.4, lambda_l2=50.0)),
    "lgbx": dict(kind="lgb", rounds=700, params=dict(learning_rate=0.02, num_leaves=95, min_data_in_leaf=300,
                                                     feature_fraction=0.4, lambda_l2=50.0, extra_trees=True)),
    "cat": dict(kind="cat", rounds=1200, params=dict(learning_rate=0.05, depth=7, l2_leaf_reg=30.0)),
}


PEER = ["i_ctr", "i_ctr24", "i_lift", "i_n", "g_nb_ctr", "g_pop", "tp_i_mean", "i_before", "ui_before", "i_echo_share", "price"]


def add_peers(X, r):
    """Кандидат относительно соседей по запросу: отклонение от среднего по запросу и место в запросе.
    Состав текущего запроса известен в момент показа; у запросов из одной строки отклонение 0, место 1."""
    cols = [c for c in PEER if c in X.columns]
    g = X[cols].groupby(r, sort=False)
    mean, rank = g.transform("mean"), g.rank(pct=True)
    out = {}
    for c in cols:
        out[f"pr_{c}_rel"] = (X[c] - mean[c]).astype("float32")
        out[f"pr_{c}_rank"] = rank[c].astype("float32")
    shown = (X.ui_before > 0).astype("float32")
    out["pr_shown_share"] = shown.groupby(r, sort=False).transform("mean")
    quick = (X.ui_dt_prev <= geo.ECHO).astype("float32")
    out["pr_quick_share"] = quick.groupby(r, sort=False).transform("mean")
    out["pr_ctr_max"] = g["i_ctr"].transform("max").astype("float32")
    out["pr_ctr_sum"] = g["i_ctr"].transform("sum").astype("float32")
    return pd.concat([X, pd.DataFrame(out)], axis=1)


def fit_cat(Xtr, ytr, Xte, yte, rounds, seed, params, cats):
    from catboost import CatBoostClassifier, Pool
    def prep(X):
        X = X.copy()
        for c in cats:
            X[c] = X[c].fillna(-1).astype(np.int32).astype(str)
        return X
    Xtr, Xte = prep(Xtr), prep(Xte)
    m = CatBoostClassifier(iterations=rounds, random_seed=seed, task_type="GPU", devices="0", verbose=0,
                           border_count=128, **params)
    m.fit(Pool(Xtr, ytr, cat_features=cats))
    curve = {}
    pool = Pool(Xte, cat_features=cats)
    if yte is not None and not np.isnan(yte).any():
        for k in range(200, rounds + 1, 200):
            curve[k] = run.auc(yte, m.predict_proba(pool, ntree_end=k)[:, 1])
        geo.log("  кривая cat", {k: round(v, 5) for k, v in curve.items()})
    return m.predict_proba(pool)[:, 1], curve


def team_feats():
    """Инженерные входы широкого CatBoost команды (research/), которые считаются только по показам из более ранних минут
    и выданной истории: 109 колонок с приставкой tm_. Входы по меткам и входы с размером запроса сюда не входят.
    Таблица выгружена по row_id скриптом export_strict_features.py из пересчёта конвейера команды; путь — GEO_TEAM."""
    src = Path(os.environ.get("GEO_TEAM", Path(__file__).resolve().parents[3] / "final_project_team_strict/strict_compare"))
    names = json.loads((src / "strict_features.json").read_text())
    cols = [c for c in names["label_free"] if c not in ("tm_context_ctr_item_state", "tm_context_n_item_state")]
    raw = pd.read_parquet(geo.CACHE / "raw.parquet", columns=["rid", "row_id"])
    f = raw.merge(pd.read_parquet(src / "strict_features.parquet", columns=["row_id"] + cols), on="row_id", how="left",
                  validate="one_to_one")
    assert len(f) == len(raw)
    return f.drop(columns="row_id").set_index("rid").sort_index()


def main():
    tag, use, models = sys.argv[1], sys.argv[2].split(","), sys.argv[3].split(",")
    folds = sys.argv[4].split(",") if len(sys.argv) > 4 and not sys.argv[4].startswith("--") else ["V", "V8", "TEST"]
    models = [m for m in models if m != "none"]
    D = run.Data()
    if "H" in use:
        D.add("H", feats2.history_feats(D.a))
    if "T" in use:
        D.add("T", teacher.teacher_feats(D))
    if "T2" in use:    # учитель, который видит и метки прошлого с историей; его суммы и гибридные счётчики кликов
        D.add("T2", teacher.teacher_feats(D, gpu=True, rich=True).add_prefix("r_"))
    if "T30" in use:   # второй учитель с окном 30 минут: точнее, но оценка «созревает» позже
        D.add("T30", teacher.teacher_feats(D, w=30, gpu=True).add_prefix("w30_"))
    bf = []
    if "ctx" in use:
        bf.append(feats2.context_feats)
    if "G" in use:   # граф совместных просмотров: только объявленческая часть, персональная прироста не дала
        bf.append(lambda D_, blocks: feats3.graph_feats(D_, blocks)[list(feats3.ITEM)])
    if "T2" in use:
        bf.append(teacher.hybrid_feats)
    if "TB" in use:   # учитель блока: обучен только на метках до начала блока
        bf.append(teacher.block_teacher_feats)
    if "C" in use:   # прогноз доли кликов объявления по его векторам и атрибутам (цель на уровне объявления)
        bf.append(feats8.content_feats)
    if "K" in use:   # кластеры объявлений по векторам как ключи
        bf.append(feats5.cluster_feats)
    if "E" in use:   # главные компоненты векторов кандидата
        D.add("E", feats5.content_pca(D.a))
    if "TM" in use:  # входы команды из research/, разрешённые правилами и не зависящие от меток (см. team_feats)
        D.add("TM", team_feats())
    cats = [c for c in D.A if c.endswith("_code")]
    raw = pd.read_parquet(geo.CACHE / "raw.parquet", columns=["rid", "row_id"]).set_index("rid").row_id
    report = {}
    for fold in folds:
        Xtr, ytr, rid_tr, _ = D.matrix(TRAIN[fold], use=use, block_feats=bf)
        Xte, yte, rid, _ = D.matrix([run.FOLDS[fold]], use=use, block_feats=bf, purge=False)
        Xtr, Xte = Xtr.drop(columns=DROP), Xte.drop(columns=DROP)
        if os.environ.get("GEO_DROP_DRIFT"):   # без накопленных счётчиков: в test их масштаб больше, чем в обучении
            drift = [c for c in feats6.DRIFT if c in Xtr.columns]
            Xtr, Xte = Xtr.drop(columns=drift), Xte.drop(columns=drift)
        if "R" in use:
            Xtr, Xte = add_peers(Xtr, D.a.r.values[rid_tr]), add_peers(Xte, D.a.r.values[rid])
        known = fold != "TEST"
        geo.log(fold, "train", Xtr.shape, "eval", Xte.shape)
        if "--dump" in sys.argv:   # матрицы для моделей, которые учатся отдельно (нейросеть)
            Xtr.assign(y=ytr).to_parquet(geo.OUT / f"mat_{tag}_{fold}_train.parquet", index=False)
            Xte.assign(y=yte, rid=rid, row_id=raw.reindex(rid).values).to_parquet(geo.OUT / f"mat_{tag}_{fold}_eval.parquet", index=False)
        for name in models:
            spec = MODELS[name]
            rounds = spec["rounds"]   # обучающие строки одни и те же для всех фолдов: только train
            preds = []
            for seed in SEEDS:
                if spec["kind"] == "lgb":
                    p, _, curve = run.fit(Xtr, ytr, Xte, yte if known else None, rounds=rounds, seed=seed,
                                          params=spec["params"], every=50, verbose=seed == 0)
                else:
                    p, curve = fit_cat(Xtr, ytr, Xte, yte if known else None, rounds, seed, spec["params"], cats)
                preds.append(p)
                if known:
                    geo.log(f"  {name} {fold} сид {seed}: AUC {run.auc(yte, p):.5f}")
            p = np.mean(preds, axis=0)
            pd.DataFrame({"rid": rid, "row_id": raw.reindex(rid).values, "p": p.astype("float32")}).to_parquet(
                geo.OUT / f"pred_{tag}_{name}_{fold}.parquet", index=False)
            if known:
                report[f"{name}/{fold}"] = run.auc(yte, p)
                geo.log(f"{name} {fold} среднее {len(SEEDS)} сидов: AUC {report[f'{name}/{fold}']:.5f}")
            (geo.OUT / f"final_{tag}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
