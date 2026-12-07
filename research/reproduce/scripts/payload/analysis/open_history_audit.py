"""Measure coverage and raw ranking signal on the frozen history inputs."""

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
from open_history_features import ROOT, OUT, DATA, PROFILE, GRAPH, SPLITS


def verify_static_items():
    """Compare every occurrence of each device's profile with its first list."""
    items = pq.read_table(DATA / "item_embeddings.parquet", columns=["item_id"])[
        "item_id"
    ].combine_chunks()
    references = {}
    records = []
    for split in SPLITS:
        rows = compared = reordered = different = 0
        source = pq.ParquetFile(DATA / f"{split}.parquet")
        for batch in source.iter_batches(
            columns=["user_id", "history.list.element.item_id"], batch_size=16384
        ):
            hist = batch.column("history")
            offsets = hist.offsets.to_numpy()
            codes = pc.index_in(pc.list_flatten(hist).field("item_id"), value_set=items)
            assert codes.null_count == 0
            item_index = codes.to_numpy()
            for user, start, end in zip(
                batch.column("user_id").to_pylist(), offsets, offsets[1:]
            ):
                ids = item_index[start:end]
                signature = ids.tobytes()
                if user not in references:
                    references[user] = signature
                    continue
                compared += 1
                if signature != references[user]:
                    previous = np.frombuffer(references[user], dtype=ids.dtype)
                    if np.array_equal(np.unique(ids), np.unique(previous)):
                        reordered += 1
                    else:
                        different += 1
            rows += len(batch)
        records.append(
            dict(
                split=split,
                rows=rows,
                rows_with_previous_device=compared,
                different_order_same_set=reordered,
                different_item_set=different,
                cumulative_devices=len(references),
            )
        )
    return records


def audit():
    feat = pd.read_parquet(OUT / "features.parquet", dtype_backend="pyarrow").set_index(
        "row_id"
    )
    graph = pd.read_parquet(
        OUT / "graph_propagation.parquet", dtype_backend="pyarrow"
    ).set_index("row_id")
    records = []
    graph_rows = []
    segments = []
    for fold in ["T3", "V"]:
        h = pd.read_parquet(
            ROOT / f"data/research_cache/held_{fold}.parquet",
            columns=["row_id", "clicked", "history_count"],
            dtype_backend="pyarrow",
        )
        ix = feat.index.get_indexer(h.row_id)
        assert ix.min() >= 0 and h.row_id.is_unique and feat.index.is_unique
        y = h.clicked.to_numpy()
        gi = graph.index.get_indexer(h.row_id)
        assert np.all(gi >= 0) and graph.index.is_unique
        for c in graph.columns:
            values = graph[c].to_numpy(dtype="float32", na_value=np.nan)[gi]
            assert np.all(np.isfinite(values))
            graph_rows.append(
                dict(
                    fold=fold,
                    column=c,
                    rows=len(y),
                    standalone_auc=roc_auc_score(y, values),
                )
            )
        history = h.history_count.to_numpy()
        with_history = history > 0
        baseline = []
        for seed in [42, 91]:
            with np.load(
                ROOT / f"data/research_cache/pred_{fold}_{seed}_full67.npz"
            ) as cached:
                baseline.append(cached["prediction"])
        baseline = np.mean(baseline, axis=0)
        signals = [
            ("at_least_two_other_category_items", "hc_unique", np.greater_equal, 2),
            ("other_category_views_on_two_days", "hc_days", np.greater_equal, 2),
            ("edge_to_a_different_viewed_item", "graph_edge_fraction", np.greater, 0),
        ]
        for name, col, compare, threshold in signals:
            values = feat[col].to_numpy(dtype="float64", na_value=np.nan)[ix]
            has_signal = compare(values, threshold)
            for present in [False, True]:
                subset = with_history & (has_signal == present)
                segments.append(
                    dict(
                        fold=fold,
                        among="nonempty_history",
                        signal=name,
                        present=present,
                        rows=int(subset.sum()),
                        clicks=int(y[subset].sum()),
                        ctr=y[subset].mean(),
                        base_mean=baseline[subset].mean(),
                    )
                )
        for col in PROFILE + GRAPH:
            v = feat[col].to_numpy(dtype="float32", na_value=np.nan)[ix]
            for label, mask in [
                ("all", np.ones(len(y), bool)),
                ("with_history", history > 0),
                ("no_history", history == 0),
            ]:
                finite = mask & np.isfinite(v)
                if np.any(np.isinf(v)):
                    raise ValueError(f"{col}: infinite")
                if not finite.any() or np.unique(v[finite]).size < 2:
                    auc = np.nan
                else:
                    auc = roc_auc_score(y[finite], v[finite])
                pos = finite & (v > 0)
                records.append(
                    dict(
                        fold=fold,
                        column=col,
                        population=label,
                        rows=int(mask.sum()),
                        finite=int(finite.sum()),
                        nonzero_positive=int(pos.sum()),
                        auc_on_finite=auc,
                        ctr_positive=y[pos].mean() if pos.any() else np.nan,
                    )
                )
    pd.DataFrame(graph_rows).to_csv(
        ROOT / "results/open_history_propagation_audit.csv", index=False
    )
    pd.DataFrame(records).to_csv(
        ROOT / "results/open_history_feature_audit.csv", index=False
    )
    pd.DataFrame(segments).to_csv(
        ROOT / "results/open_history_interest_segments.csv", index=False
    )
    pd.DataFrame(verify_static_items()).to_csv(
        ROOT / "results/open_history_profile_integrity.csv", index=False
    )


if __name__ == "__main__":
    audit()
