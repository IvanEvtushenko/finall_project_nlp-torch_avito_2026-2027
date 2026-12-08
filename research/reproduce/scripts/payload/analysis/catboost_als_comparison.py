"""Reproduce the two CatBoost arms from modeling/boosting.ipynb on T3 and V."""

import gc
import json
from pathlib import Path
import sys
import tempfile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
TEAM = ROOT / "sources" / "github" / "modeling"
sys.path.insert(0, str(TEAM))
from src import data, features
from src.models import als, boosting
from discovery import compare


def build_projection(path, config):
    """Keep the original feature definitions and on-disk row order, compute only the selected ALS."""
    raw = ROOT / "data"
    rows = data.read_rows(raw)
    items = pd.Index(
        pq.read_table(raw / "item_embeddings.parquet", columns=["item_id"])["item_id"].to_pylist()
    )
    indexes = data.add_codes(rows, items)
    history = data.read_history(raw, indexes)
    pair_count = features.add_timeline_features(rows)
    labeled, _ = features.label_availability(rows, pair_count)
    history_last = features.history_features(rows, history)
    events, _ = als.interaction_events(rows, history, labeled)
    first_minute = rows.groupby("user_code", sort=False).time_minute.min()
    scalar = config["scalar_features"]
    export = ["row_id", "block", "time_minute", "clicked", "user_code", *scalar]
    with tempfile.TemporaryDirectory() as tmp:
        writer = None
        try:
            for index in range(1, 5):
                block_name = data.BLOCK_NAMES[index]
                cutoff, end = data.BLOCK_EDGES[index : index + 2]
                block = rows.loc[rows.block_index.eq(index)]
                available = labeled.loc[labeled.available_minute.lt(cutoff)]
                aggregates = features.block_label_features(
                    block, available, cutoff, history_last[block.index]
                )
                earlier = events.loc[events.available_minute.lt(end)]
                known = first_minute.index[first_minute.lt(cutoff)]
                basis = als.fit_basis(
                    earlier.loc[
                        earlier.available_minute.lt(cutoff) & earlier.user_code.isin(known)
                    ],
                    cutoff,
                    False,
                )
                current = earlier.loc[earlier.user_code.isin(block.user_code)]
                scores = als.score_updated_users(
                    block, current, cutoff, basis, False, False, Path(tmp) / "vectors.npz"
                )
                frame = pd.concat([block, aggregates], axis=1)
                frame[boosting.BASE_ALS] = scores
                for field in data.CATEGORICAL_FEATURES:
                    frame[field] = frame[field].fillna(features.CATEGORICAL_MISSING)
                frame = frame.sort_values("item_code", kind="stable")[export]
                table = pa.Table.from_pandas(frame, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(path, table.schema, compression="zstd")
                writer.write_table(table)
                print("Prepared", block_name, len(table), flush=True)
        finally:
            if writer is not None:
                writer.close()


def run():
    config = boosting.load_config(TEAM / "config" / "boosting.yaml")
    journal = json.loads((TEAM / "results" / "boosting_experiments.json").read_text())
    tabular = next(
        r for r in journal["comparisons"] if r["phase"] == "similarity" and r["name"] == "tabular"
    )
    n_base, n_als = tabular["trees"], config["iterations"]
    params = config["model"]
    sizes = {"T3": (560186, 269481), "V": (829667, 200000)}
    metrics = []
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=1, user_api="blas"):
        path = Path(tmp) / "projection.parquet"
        build_projection(path, config)
        gc.collect()
        for fold, blocks in [("T3", ["T1", "T2"]), ("V", config["train_blocks"])]:
            train, cols, cats = boosting.configured_rows(path, blocks, config)
            held, _, _ = boosting.configured_rows(path, [fold], config)
            assert (len(train), len(held)) == sizes[fold] and held.row_id.is_unique
            user_map = pd.read_parquet(
                path, columns=["row_id", "user_code"], filters=[("block", "==", fold)]
            ).set_index("row_id")
            users = user_map.user_code.reindex(held.row_id).to_numpy()
            y = held.clicked.to_numpy()
            preds = {}
            for arm, trees in [("tabular", n_base), ("als", n_als)]:
                inputs = cols if arm == "als" else [c for c in cols if c != boosting.BASE_ALS]
                pool = boosting.make_pool(train, inputs, cats, params["thread_count"])
                model = boosting.fit_fixed(pool, params, trees)
                val = boosting.make_pool(
                    held, inputs, cats, params["thread_count"], with_target=False
                )
                for ntree in sorted({trees, n_als}):
                    pred = model.predict_proba(
                        val, ntree_end=ntree, thread_count=params["thread_count"]
                    )[:, 1]
                    preds[arm, ntree] = pred
                    print(fold, arm, ntree, f"{roc_auc_score(y, pred):.8f}", flush=True)
                del model, pool, val
            for protocol, n in [("T3_selected_trees", n_base), ("fixed_trees", n_als)]:
                a, b = preds["tabular", n], preds["als", n_als]
                delta, lo, hi = compare(y, a, b, users)
                metrics.append(
                    dict(
                        fold=fold,
                        protocol=protocol,
                        train_rows=len(train),
                        eval_rows=len(y),
                        seed=params["random_seed"],
                        trees_without=n,
                        trees_with=n_als,
                        auc_without=roc_auc_score(y, a),
                        auc_with=roc_auc_score(y, b),
                        delta=delta,
                        user_ci_low=lo,
                        user_ci_high=hi,
                    )
                )
            del train, held, preds
            gc.collect()
    dest = ROOT / "results" / "catboost_als_comparison.csv"
    pd.DataFrame(metrics).to_csv(dest, index=False)
    print(dest, flush=True)


if __name__ == "__main__":
    run()
