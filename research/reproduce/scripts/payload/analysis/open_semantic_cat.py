"""Recheck the semantic/graph contrast in native categorical CatBoost with warm-up."""

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score, log_loss
from threadpoolctl import threadpool_limits

from discovery import compare
from open_semantic import CACHE, FOLDS, ROOT, FEATURE_SETS, get_matrix

OUT = CACHE / "open_semantic_cat"
GRID = [100, 160, 240]


def prepare_cat():
    x, names, cats, block, y, ids, _, basic = get_matrix()
    d = pd.DataFrame(x, columns=names)
    cats = [names[i] for i in cats]
    for c in cats:
        d[c] = d[c].fillna(-1).astype("int32")
    cats = [c for c in cats if c in basic]
    paths = [
        "open_projection/T0.parquet",
        "full67.parquet",
        "open_projection/TEST.parquet",
    ]
    meta = pd.concat(
        [pd.read_parquet(CACHE / p, columns=["row_id", "time_minute"]) for p in paths],
        ignore_index=True,
    )
    assert np.array_equal(ids, meta.row_id)
    return d, cats, block, y, ids, basic, meta.time_minute.to_numpy()


def fit(data, fold, family, ns):
    d, cats, block, y, ids, basic, t = data
    ix = np.flatnonzero(np.isin(block, list(FOLDS)[: list(FOLDS).index(fold)]))
    ix = ix[np.argsort(t[ix], kind="stable")]
    held = np.flatnonzero(block == fold)
    assert t[ix].max() < t[held].min()
    cols = basic + FEATURE_SETS[family]
    train = Pool(d.iloc[ix][cols], y[ix], cat_features=cats, thread_count=2)
    val = Pool(d.iloc[held][cols], cat_features=cats, thread_count=2)
    model = CatBoostClassifier(
        iterations=max(ns),
        depth=7,
        learning_rate=0.080,
        l2_leaf_reg=24.0,
        random_strength=2,
        random_seed=42,
        one_hot_max_size=32,
        max_ctr_complexity=1,
        has_time=True,
        counter_calc_method="SkipTest",
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(train)
    rows = []
    for n in ns:
        p = model.predict_proba(val, ntree_end=n, thread_count=2)[:, 1]
        assert np.isfinite(p).all()
        pd.DataFrame(
            {"row_id": ids[held], "prediction": p.astype("float32")}
        ).to_parquet(OUT / f"{family}_{fold}_{n}.parquet", index=False)
        if fold != "TEST":
            rows.append(
                dict(
                    fold=fold,
                    family=family,
                    trees=n,
                    fit_rows=len(ix),
                    held_rows=len(held),
                    columns=len(cols),
                    auc=roc_auc_score(y[held], p),
                    logloss=log_loss(y[held], p),
                )
            )
    print(fold, family, [(z["trees"], round(z["auc"], 6)) for z in rows], flush=True)
    return rows


def save_contrasts(n):
    results = []
    for fold in ["T3", "V"]:
        held = pd.read_parquet(CACHE / f"held_{fold}.parquet").set_index("row_id")
        forecasts = {}
        for variant in ["base", "both"]:
            frame = pd.read_parquet(OUT / f"{variant}_{fold}_{n}.parquet").set_index(
                "row_id"
            )
            forecasts[variant] = frame.loc[held.index].prediction.to_numpy()
        delta, lo, hi = compare(
            held.clicked.to_numpy(),
            forecasts["base"],
            forecasts["both"],
            held.user_code.to_numpy(),
        )
        results.append(
            dict(
                fold=fold,
                trees=n,
                rows=len(held),
                delta_auc=delta,
                ci95_lo=lo,
                ci95_hi=hi,
            )
        )
    pd.DataFrame(results).to_csv(
        ROOT / "results/open_semantic_cat_contrasts.csv", index=False
    )


def run():
    data = prepare_cat()
    rows = []
    output = ROOT / "results/open_semantic_cat.csv"
    for family in ["base", "both"]:
        rows.extend(fit(data, "T3", family, GRID))
        pd.DataFrame(rows).to_csv(output, index=False)
    winner = max(rows, key=lambda x: x["auc"])
    n = winner["trees"]
    (OUT / "selection.json").write_text(
        json.dumps({"selected_on": "T3", "family": winner["family"], "trees": n})
    )
    for family in ["base", "both"]:
        rows.extend(fit(data, "V", family, [n]))
        pd.DataFrame(rows).to_csv(output, index=False)
    save_contrasts(n)
    fit(data, "TEST", winner["family"], [n])
    paths = {
        f: str((OUT / f"{winner['family']}_{f}_{n}.parquet").relative_to(ROOT))
        for f in ["T3", "V", "TEST"]
    }
    for fold, file in paths.items():
        pred = pd.read_parquet(ROOT / file)
        ref = (
            pd.read_csv(ROOT / "data/sample_submission.csv", usecols=["row_id"])
            if fold == "TEST"
            else pq.read_table(
                CACHE / f"held_{fold}.parquet", columns=["row_id"]
            ).to_pandas()
        )
        assert (
            len(ref) == len(pred)
            and pred.row_id.is_unique
            and ref.row_id.isin(pred.row_id).all()
            and pred.prediction.between(0, 1).all()
        )
    (OUT / "nominees.json").write_text(
        json.dumps(
            [
                {
                    "name": f"semantic_cat_{winner['family']}_{n}",
                    "family": "semantic_cat",
                    **paths,
                }
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(2):
        run()
