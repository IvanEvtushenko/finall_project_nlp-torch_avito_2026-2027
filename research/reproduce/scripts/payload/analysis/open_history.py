"""Profile/covisitation feature ablations on T3 with a frozen transfer to V."""

import argparse
import gc
import json
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score, log_loss
from threadpoolctl import threadpool_limits

from open_history_features import ROOT, OUT, PROFILE, GRAPH, prep
from open_history_graph import EXTRA as PROPAGATION, run as prepare_propagation

SOURCE = ROOT / "data/research_cache"
RESULTS = ROOT / "results/open_history_results.csv"
CONFIG = yaml.safe_load(
    (ROOT / "sources/github/modeling/config/boosting.yaml").read_text()
)
BASE = CONFIG["scalar_features"]
CONTEXT = ["prev_requests", "prev_rows", "prev_category_share", "prev_pair_seen"]
COS = ["text_view_mean", "image_view_mean"]
ECHO = [
    f"{key}_past_share_{event}"
    for key in ["item", "device", "user_category"]
    for event in ["quick", "same_min_pair", "single", "ever_repeat"]
]
GROUPS = {
    "base": [],
    "interest": PROFILE,
    "covis": GRAPH,
    "both": PROFILE + GRAPH,
    "compact": [
        "hc_unique",
        "hc_days",
        "hc_last5",
        "hs_last5",
        "hi_best_rank",
        "graph_item_users",
        "graph_cos_max",
        "graph_co_sum",
    ],
    "expanded": PROFILE + GRAPH + CONTEXT + COS,
    "propagate": PROPAGATION,
}
GROUPS["echo_graph"] = ECHO + PROPAGATION + GROUPS["compact"] + CONTEXT + COS
CANDIDATES = {
    "d7": (7, 0.09, 32, [80, 125, 175, 240]),
    "d9": (9, 0.08651996769322427, 31.387093268732322, [100, 157, 210]),
}
LOG = []
MANIFEST = OUT / "selection.json"


def extra(rows, cols):
    for path, fields in [
        (OUT / "features.parquet", PROFILE + GRAPH),
        (SOURCE / "context.parquet", CONTEXT),
        (SOURCE / "profiles.parquet", COS),
        (OUT / "graph_propagation.parquet", PROPAGATION),
        (SOURCE / "open_context/features.parquet", ECHO),
    ]:
        names = [c for c in cols if c in fields]
        if names:
            frame = pd.read_parquet(
                path, columns=["row_id", *names], dtype_backend="pyarrow"
            ).set_index("row_id")
            index = frame.index.get_indexer(rows.row_id)
            assert (index >= 0).all() and frame.index.is_unique
            for name in names:
                rows[name] = frame[name].to_numpy(dtype="float32", na_value=np.nan)[
                    index
                ]


def read(blocks):
    test = blocks == ["TEST"]
    path = (
        SOURCE / "open_projection/TEST.parquet" if test else SOURCE / "full67.parquet"
    )
    cols = ["row_id", "time_minute", *BASE] + ([] if test else ["clicked"])
    df = pq.read_table(
        path, columns=cols, filters=None if test else [("block", "in", blocks)]
    ).to_pandas(types_mapper=pd.ArrowDtype)
    df = df.sort_values("time_minute", kind="stable", ignore_index=True)
    cats = []
    for c in BASE:
        if pd.api.types.is_string_dtype(df[c]):
            df[c] = df[c].astype("category")
            cats.append(c)
        else:
            df[c] = df[c].to_numpy(dtype="float32", na_value=np.nan)
    return df, cats


def save_predictions(ids, pred, path):
    frame = pd.DataFrame({"row_id": ids, "prediction": pred})
    assert frame.row_id.is_unique and np.isfinite(pred).all()
    tmp = path.with_suffix(".tmp")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)


def score(rows, check, cats, group, shape, seed, tree_limits, fold, include_benchmark):
    names = BASE + GROUPS[group]
    if group == "base" and shape == "d9" and tree_limits == [157]:
        # The project already saved this exact fit. Check the on-disk ID order
        # and a byte-for-byte replication on the screening window before reuse.
        replay = pd.read_parquet(OUT / "T3_base_d9_s42_n157.parquet")
        with np.load(SOURCE / "pred_T3_42_full67.npz") as anchor:
            assert np.array_equal(replay.prediction.to_numpy(), anchor["prediction"])
        order = pd.read_parquet(SOURCE / f"held_{fold}.parquet", columns=["row_id"])
        assert np.array_equal(order.row_id, check.row_id)
        with np.load(SOURCE / f"pred_{fold}_{seed}_full67.npz") as cache:
            pred = cache["prediction"]
        path = OUT / f"{fold}_base_d9_s{seed}_n157.parquet"
        save_predictions(check.row_id, pred, path)
        rec = dict(
            fold=fold,
            group=group,
            shape=shape,
            seed=seed,
            trees=157,
            columns=len(names),
            pred=str(path.relative_to(ROOT)),
            rows=len(check),
            auc=roc_auc_score(check.clicked, pred),
            logloss=log_loss(check.clicked, pred),
            seconds=0.0,
            role="verified_project_cache",
        )
        LOG.append(rec)
        pd.DataFrame(LOG).to_csv(RESULTS, index=False)
        return [rec]
    pool = Pool(rows[names], rows.clicked.to_numpy(), cat_features=cats, thread_count=2)
    hold = Pool(check[names], cat_features=cats, thread_count=2)
    d, rate, l2, _ = CANDIDATES[shape]
    settings = CONFIG["model"] | dict(
        thread_count=2,
        random_seed=seed,
        depth=d,
        learning_rate=rate,
        l2_leaf_reg=l2,
        iterations=max(tree_limits),
        allow_writing_files=False,
    )
    m = CatBoostClassifier(**settings)
    start = perf_counter()
    m.fit(pool)
    y = check.clicked.to_numpy()
    scored = []
    for trees in tree_limits:
        pred = m.predict_proba(hold, ntree_end=trees, thread_count=2)[:, 1]
        tag = f"{group}_{shape}_s{seed}_n{trees}"
        path = OUT / f"{fold}_{tag}.parquet"
        save_predictions(check.row_id, pred, path)
        rec = dict(
            fold=fold,
            group=group,
            shape=shape,
            seed=seed,
            trees=trees,
            columns=len(names),
            pred=str(path.relative_to(ROOT)),
            rows=len(y),
            auc=roc_auc_score(y, pred),
            logloss=log_loss(y, pred),
            seconds=round(perf_counter() - start, 1),
            role=include_benchmark,
        )
        scored.append(rec)
        LOG.append(rec)
        print(fold, tag, round(rec["auc"], 8), round(rec["seconds"], 1), flush=True)
    pd.DataFrame(LOG).to_csv(RESULTS, index=False)
    return scored


def predict_test(base_only=False):
    plan = json.loads(MANIFEST.read_text())
    group, shape, trees = plan["group"], plan["shape"], plan["trees"]
    if base_only:
        group = "base"
    train, cats = read(["T1", "T2", "T3", "V"])
    test, _ = read(["TEST"])
    assert len(test) == 200000 and train.time_minute.max() < test.time_minute.min()
    for f in [train, test]:
        extra(f, GROUPS[group])
    cols = BASE + GROUPS[group]
    tr = Pool(train[cols], train.clicked.to_numpy(), cat_features=cats, thread_count=2)
    te = Pool(test[cols], cat_features=cats, thread_count=2)
    d, rate, l2, _ = CANDIDATES[shape]
    base = CONFIG["model"] | dict(
        depth=d, learning_rate=rate, l2_leaf_reg=l2, iterations=trees, thread_count=2
    )
    predictions = []
    for seed in [42, 91]:
        path = OUT / f"TEST_{group}_{shape}_s{seed}_n{trees}.parquet"
        if path.exists():
            stored = pd.read_parquet(path)
            assert np.array_equal(stored.row_id, test.row_id)
            pred = stored.prediction.to_numpy()
        else:
            m = CatBoostClassifier(**(base | {"random_seed": seed}))
            m.fit(tr)
            pred = m.predict_proba(te, thread_count=2)[:, 1]
            save_predictions(test.row_id, pred, path)
        predictions.append(pred)
    save_predictions(
        test.row_id,
        np.mean(predictions, axis=0),
        OUT / ("TEST_base_mean.parquet" if base_only else "TEST_selected_mean.parquet"),
    )


def run(stage):
    if not (OUT / "features.parquet").exists():
        prep()
    if not (OUT / "graph_propagation.parquet").exists():
        prepare_propagation()
    if stage in ("test", "test-base"):
        return predict_test(stage == "test-base")
    if RESULTS.exists():
        LOG.extend(pd.read_csv(RESULTS).to_dict("records"))
    if stage == "screen":
        train, cats = read(["T1", "T2"])
        ev, _ = read(["T3"])
        for f in [train, ev]:
            extra(f, PROFILE + GRAPH + CONTEXT + COS + PROPAGATION + ECHO)
        # One matched contrast for each feature family, then depth/tree choice for compact + expanded models.
        grid = [
            (g, "d7")
            for g in [
                "base",
                "interest",
                "covis",
                "both",
                "compact",
                "expanded",
                "propagate",
            ]
        ] + [(g, "d9") for g in ["base", "compact", "expanded", "echo_graph"]]
        for group, shape in grid:
            if any(
                r["fold"] == "T3"
                and r["group"] == group
                and r["shape"] == shape
                and r["seed"] == 42
                for r in LOG
            ):
                continue
            score(
                train, ev, cats, group, shape, 42, CANDIDATES[shape][-1], "T3", "screen"
            )
        sel = pd.DataFrame(LOG)
        sel = sel[(sel.fold == "T3") & (sel.seed == 42)]
        selected = sel[sel.group != "base"].sort_values("auc", ascending=False).iloc[0]
        group, shape, trees = selected.group, selected["shape"], int(selected.trees)
        plan = {
            "group": group,
            "shape": shape,
            "trees": trees,
            "selected_on": "T3_seed_42",
        }
        MANIFEST.write_text(json.dumps(plan, indent=2))
    else:
        plan = json.loads(MANIFEST.read_text())
        group, shape, trees = plan["group"], plan["shape"], plan["trees"]
        for fold, blocks, tries in [
            ("T3", ["T1", "T2"], [91]),
            ("V", ["T1", "T2", "T3"], [42, 91]),
        ]:
            train, cats = read(blocks)
            ev, _ = read([fold])
            for f in [train, ev]:
                extra(f, GROUPS[group])
            for g in ["base", group]:
                for seed in tries:
                    if any(
                        r["fold"] == fold
                        and r["group"] == g
                        and r["shape"] == shape
                        and r["seed"] == seed
                        and r["trees"] == trees
                        for r in LOG
                    ):
                        continue
                    score(
                        train,
                        ev,
                        cats,
                        g,
                        shape,
                        seed,
                        [trees],
                        fold,
                        "T3_selected_recipe",
                    )
            del train, ev
            gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["screen", "confirm", "test", "test-base"])
    with threadpool_limits(2):
        run(parser.parse_args().stage)
