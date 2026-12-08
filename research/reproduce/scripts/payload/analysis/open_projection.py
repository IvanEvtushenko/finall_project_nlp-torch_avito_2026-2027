"""Extend the frozen full67 matrix with TEST and the T0 warm-up, without rewriting it.

Run from the project directory:
    .venv/bin/python analysis/open_projection.py
    .venv/bin/python analysis/open_projection.py --check-submission path/to/predictions.csv
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from catboost_als_comparison import ROOT, TEAM, als, boosting, data, features
from catboost_research import CACHE, PROJECTION, SOURCE_COLUMNS, atomic_file


RAW = ROOT / "data"
OUT = CACHE / "open_projection"


def check_submission(path):
    prediction = pd.read_csv(path, dtype={"row_id": "string"})
    template = pd.read_csv(RAW / "sample_submission.csv", dtype={"row_id": "string"})
    test_ids = pd.read_parquet(RAW / "test.parquet", columns=["row_id"]).row_id
    if list(prediction) != list(template) or not template.row_id.is_unique:
        raise ValueError("Submission or sample schema is invalid")
    if set(template.row_id) != set(test_ids) or not prediction.row_id.equals(
        template.row_id
    ):
        raise ValueError(
            "Prediction rows must match every test row in sample_submission order"
        )
    scores = prediction.click_probability.to_numpy(dtype=np.float64)
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Predictions must be finite probabilities")
    return {
        "rows": len(prediction),
        "min_probability": scores.min(),
        "max_probability": scores.max(),
    }


def build():
    config = boosting.load_config(TEAM / "config" / "boosting.yaml")
    scalar = config["scalar_features"]
    reference_schema = pq.read_schema(PROJECTION)
    meta = ["row_id", "block", "time_minute", "clicked", "user_code"]
    assert len(scalar) == 67 and reference_schema.names == meta + scalar
    template_check = check_submission(RAW / "sample_submission.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = data.read_rows(RAW)
    items = pd.Index(
        pq.read_table(RAW / "item_embeddings.parquet", columns=["item_id"])[
            "item_id"
        ].to_pandas()
    )
    indexes = data.add_codes(rows, items)
    history = data.read_history(RAW, indexes)
    pair_count = features.add_timeline_features(rows)
    labeled, overlapping_sessions = features.label_availability(rows, pair_count)
    last_category_view = features.history_features(rows, history)
    events, _ = als.interaction_events(rows, history, labeled)
    first_minute = rows.groupby("user_code", sort=False).time_minute.min()
    report = {
        "overlapping_sessions": int(overlapping_sessions),
        "sample_submission": template_check,
        "blocks": {},
        "extra_sources": {},
    }
    ids_by_block = {}
    for block_name in ["T0", "TEST"]:
        block_idx = data.BLOCK_NAMES.index(block_name)
        cutoff = data.BLOCK_EDGES[block_idx]
        block = rows.loc[rows.block_index.eq(block_idx)]
        known_labels = labeled.loc[labeled.available_minute.lt(cutoff)]
        assert known_labels.empty or known_labels.time_minute.max() < cutoff
        label_features = features.block_label_features(
            block, known_labels, cutoff, last_category_view[block.index]
        )
        frame = pd.concat([block, label_features], axis=1)
        if block_name == "T0":
            # The original run_als initializes T0 scores as NaN and trains the first model for T1.
            assert known_labels.empty and block.clicked.notna().all()
            frame[boosting.BASE_ALS] = np.full(len(frame), np.nan, dtype="float32")
        else:
            assert block.clicked.isna().all() and len(known_labels) == len(labeled)
            # Snapshot user vectors only see events available before the fixed cutoff.
            past = events.loc[events.available_minute.lt(cutoff)]
            known_users = first_minute.index[first_minute.lt(cutoff)]
            basis = als.fit_basis(
                past.loc[past.user_code.isin(known_users)], cutoff, False
            )
            current = past.loc[past.user_code.isin(block.user_code)]
            with TemporaryDirectory() as tmp:
                frame[boosting.BASE_ALS] = als.score_updated_users(
                    block,
                    current,
                    cutoff,
                    basis,
                    False,
                    False,
                    Path(tmp) / "user_vectors.npz",
                )
        for field in data.CATEGORICAL_FEATURES:
            frame[field] = frame[field].fillna(features.CATEGORICAL_MISSING)
        frame = frame.sort_values("item_code", kind="stable")[reference_schema.names]
        ids = pd.Index(frame.row_id)
        assert ids.is_unique and ids.notna().all()
        ids_by_block[block_name] = ids
        table = pa.Table.from_pandas(
            frame, schema=reference_schema, preserve_index=False
        )
        with atomic_file(OUT / f"{block_name}.parquet") as path:
            pq.write_table(table, path, compression="zstd")
        entry = {
            "rows": len(block),
            "columns": len(scalar),
            "min_minute": int(block.time_minute.min()),
            "max_minute": int(block.time_minute.max()),
            "available_labels": len(known_labels),
            "positive_targets": int(block.clicked.sum())
            if block_name != "TEST"
            else None,
            "available_als": int(frame[boosting.BASE_ALS].notna().sum()),
        }
        report["blocks"][block_name] = entry
        print(block_name, entry, flush=True)

    del rows, history, events, labeled, block, label_features, frame
    for name, columns in SOURCE_COLUMNS.items():
        path = CACHE / (name + ".parquet")
        assert set(columns).issubset(pq.read_schema(path).names)
        source = pd.Index(
            pq.read_table(path, columns=["row_id"]).column("row_id").to_pandas()
        )
        assert source.is_unique
        counts = {
            block: int(ids.isin(source).sum()) for block, ids in ids_by_block.items()
        }
        assert all(counts[block] == len(ids) for block, ids in ids_by_block.items())
        report["extra_sources"][name] = {
            "columns": len(columns),
            "coverage_rows": counts,
        }
    reference = pd.Index(
        pq.read_table(PROJECTION, columns=["row_id"])["row_id"].to_pandas()
    )
    union = reference.append([ids_by_block["T0"], ids_by_block["TEST"]])
    assert union.is_unique and len(union) == sum(
        pq.ParquetFile(RAW / f"{split}.parquet").metadata.num_rows
        for split in data.SPLITS
    )
    with atomic_file(OUT / "coverage.json") as path:
        path.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-submission", type=Path)
    args = parser.parse_args()
    if args.check_submission:
        print(json.dumps(check_submission(args.check_submission)))
    else:
        with threadpool_limits(limits=1, user_api="blas"):
            print(json.dumps(build(), indent=2))
