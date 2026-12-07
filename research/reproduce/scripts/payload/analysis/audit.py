"""Sensitivity of click concentrations to ties, entity unit and request grouping."""

import hashlib
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from events import DATA, OUT, SPLITS, minute_stats, save, summary


def run(d):
    # First occurrence under file order exactly as in the early recon, then under strict time.
    tr = d[d.split.eq("train")].copy()
    tr = tr.sort_values(["user_id", "item_id", "t"], kind="stable")
    pair = tr.groupby(["user_id", "item_id"], sort=False)
    n = pair.t.transform("size")
    tr["selection"] = np.where(
        n.eq(1), "singleton", np.where(pair.cumcount().eq(0), "first_file_order", "rest")
    )
    save("legacy_first", summary(tr, ["selection"]))
    split_summary = []
    for split, part in d.groupby("split", observed=True):
        users = part.drop_duplicates("user_id")
        sessions = part.groupby("session_id").size()
        split_summary.append(
            [
                split,
                len(users),
                users.history_count.gt(0).mean(),
                users.history_count.sum(),
                part.history_count.gt(0).mean(),
                sessions.median(),
                part.session_past.gt(0).mean(),
                part.loc[part.history_count.eq(0) & part.clicked.eq(1), "user_id"].nunique()
                if part.clicked.notna().any()
                else np.nan,
            ]
        )
    save(
        "history_units",
        pd.DataFrame(
            split_summary,
            columns=[
                "split",
                "users",
                "users_with_history",
                "history_events_unique_users",
                "rows_with_history",
                "median_session_rows",
                "rows_with_prior_session",
                "clickers_without_history",
            ],
        ),
    )
    tie_group = d.groupby(["session_id", "t"]).request_id.transform("nunique").gt(1)
    g = summary(
        d.assign(multiple_requests_in_minute=tie_group), ["block", "multiple_requests_in_minute"]
    )
    g["row_share"] = g.rows / g.groupby("block").rows.transform("sum")
    g["click_share"] = g.clicks / g.groupby("block").clicks.transform("sum", min_count=1)
    save("tied_mass", g)
    # Is the high CTR of same-minute-only pairs about mixed labels for repeated exposures?
    for label, part in [("train", tr), ("val", d[d.split.eq("val")])]:
        allpairs = part.groupby(["user_id", "item_id"], sort=False)
        tied = part[
            allpairs.t.transform("min").eq(allpairs.t.transform("max"))
            & allpairs.t.transform("size").gt(1)
        ]
        group = tied.groupby(["user_id", "item_id"]).agg(
            n=("t", "size"),
            clicks=("clicked", "sum"),
            requests=("request_id", "nunique"),
            sessions=("session_id", "nunique"),
        )
        group["n_group"] = group.n.clip(upper=4)
        group["case"] = np.select(
            [group.clicks.eq(0), group.clicks.eq(1), group.clicks.eq(group.n)],
            ["zero", "one", "all"],
            default="other",
        )
        stats = (
            group.groupby(["n_group", "case"])
            .agg(
                pairs=("n", "size"),
                rows=("n", "sum"),
                clicks=("clicks", "sum"),
                same_request=("requests", lambda x: x.eq(1).sum()),
            )
            .reset_index()
        )
        save(f"ties_pairs_{label}", stats)
    thresholds = []
    rep = d[d.same_prev & d.clicked.notna()]
    for minutes in (3, 4, 5, 10):
        counts = summary(rep.assign(short=rep.within_gap.le(minutes)), ["day_index", "short"])
        thresholds.append(counts.assign(threshold_min=minutes))
    save("threshold_sensitivity", pd.concat(thresholds, ignore_index=True))
    numeric = []
    quality = []
    for split in SPLITS:
        path = DATA / f"{split}.parquet"
        cols = [name for name in pq.ParquetFile(path).schema_arrow.names if name != "history"]
        raw = pd.read_parquet(path, columns=cols)
        for col in raw:
            v = raw[col]
            empty = v.isna()
            if pd.api.types.is_object_dtype(v):
                empty = empty | v.eq("")
            quality.append([split, col, len(v), int(empty.sum()), v.nunique(dropna=True)])
        for col in ["price", "image_count", "seller_rating", "seller_reviews", "history_count"]:
            v = raw[col].dropna()
            numeric.append(
                [split, col, len(v), *v.quantile([0, 0.01, 0.5, 0.99, 1]), (v < 0).sum()]
            )
    save(
        "column_quality",
        pd.DataFrame(
            quality, columns=["split", "column", "rows", "missing_or_empty", "distinct_non_null"]
        ),
    )
    save(
        "numeric_quantiles",
        pd.DataFrame(
            numeric,
            columns=["split", "column", "valid", "min", "p01", "median", "p99", "max", "negative"],
        ),
    )
    # Regression check: strict counts and gaps are invariant to a permutation of actual input rows.
    sample = d.loc[d.user_id.isin(d.loc[d.block.eq("T3"), "user_id"].drop_duplicates().head(1500))]
    a = minute_stats(sample, ["user_id", "item_id"], "pair").sort_index()
    b = minute_stats(
        sample.sample(frac=1, random_state=2026), ["user_id", "item_id"], "pair"
    ).sort_index()
    pd.testing.assert_frame_equal(a, b)
    manifest = {"strict_shuffle_rows": len(sample), "strict_shuffle_agrees": True, "inputs": {}}
    for path in [
        *(DATA / f"{s}.parquet" for s in SPLITS),
        DATA / "item_embeddings.parquet",
        DATA / "sample_submission.csv",
    ]:
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        manifest["inputs"][path.name] = {"bytes": path.stat().st_size, "sha256": digest}
        if path.suffix == ".parquet":
            manifest["inputs"][path.name]["rows"] = pq.ParquetFile(path).metadata.num_rows
    (OUT / "input_checks.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    run(pd.read_parquet(DATA / "derived_events.parquet"))
