"""Profile the organizer's Parquet files directly. All frequencies count raw rows."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
SPLITS = ("train", "val", "test")
WINDOWS = {"train": (0, 2880), "val": (2880, 3840), "test": (3840, 4320)}
ID_FORMAT = {
    "row_id": "^[0-9a-f]{32}$",
    **{
        key + "_id": f"^{prefix}_[0-9a-f]{{20}}$"
        for key, prefix in [("user", "u"), ("session", "s"), ("request", "r"), ("item", "i")]
    },
}
NUMERIC = {"price", "image_count", "seller_rating", "seller_reviews", "history_count"}
TIME = {"day_index", "hour", "minute"}
QUANTILES = [0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 1]
Q_NAMES = ["min", "p01", "p05", "p25", "median", "p75", "p95", "p99", "max"]


def role(field):
    if field.name in ID_FORMAT:
        return "identifier"
    if field.name == "clicked":
        return "target"
    if field.name in TIME:
        return "time"
    if field.name in NUMERIC:
        return "numeric"
    if pa.types.is_boolean(field.type):
        return "boolean"
    if pa.types.is_string(field.type):
        return "dimension"
    return "structure"


def true_count(mask):
    return int(pc.sum(mask).as_py() or 0)


def frequency_summary(counts, n, hide_values):
    # The frequencies are useful for opaque identifiers. Their actual values have no interpretation.
    def examples(part):
        entries = [
            {"count": int(row.count), **({} if hide_values else {"value": str(row.value)})}
            for row in part.itertuples(index=False)
        ]
        return json.dumps(entries, ensure_ascii=False)

    if counts.empty:
        return {}
    # Sort only the five output rows after choosing them (ties use first occurrence).
    top = counts.nlargest(5, "count")
    bottom = counts.nsmallest(5, "count")
    return {
        "top5": examples(top),
        "bottom5": examples(bottom),
        "most_common_rows": int(top.iloc[0]["count"]),
        "most_common_share": float(top.iloc[0]["count"] / n),
    }


def scalar_stats(a, n, split, field, numeric):
    observed = pc.drop_null(a)
    freq = pc.value_counts(observed)
    counts = pd.DataFrame(
        {"value": freq.field("values").to_pandas(), "count": freq.field("counts").to_numpy()}
    )
    kind = role(field)
    d = {
        "split": split,
        "field": field.name,
        "role": kind,
        "type": str(field.type),
        "rows": n,
        "nulls": a.null_count,
        "null_rate": a.null_count / n,
        "distinct": len(counts),
        "cardinality_ratio": len(counts) / n,
    }
    d.update(frequency_summary(counts, n, kind == "identifier"))
    if pa.types.is_string(field.type):
        lens = pc.utf8_length(observed)
        trimmed = pc.utf8_trim_whitespace(observed)
        d.update(
            empty=true_count(pc.equal(observed, "")),
            whitespace_only=true_count(pc.and_(pc.not_equal(observed, ""), pc.equal(trimmed, ""))),
            surrounding_whitespace=true_count(pc.not_equal(observed, trimmed)),
            min_length=pc.min(lens).as_py(),
            mean_length=pc.mean(lens).as_py(),
            max_length=pc.max(lens).as_py(),
            normalized_distinct=pc.count_distinct(pc.utf8_lower(trimmed)).as_py(),
            ascii_digits_only=true_count(pc.match_substring_regex(observed, r"^[0-9]+$")),
        )
        if kind == "identifier":
            d["format_mismatch"] = len(observed) - true_count(
                pc.match_substring_regex(observed, ID_FORMAT[field.name])
            )
    if kind in ("boolean", "target"):
        d.update(
            true_count=true_count(pc.equal(observed, 1 if kind == "target" else True)),
            false_count=true_count(pc.equal(observed, 0 if kind == "target" else False)),
        )
        d["true_rate_non_null"] = d["true_count"] / len(observed) if len(observed) else None
    if kind in ("numeric", "time"):
        v = observed.to_numpy(zero_copy_only=False)
        finite = v[np.isfinite(v)]
        stats = {
            "split": split,
            "field": field.name,
            "observed": len(v),
            "nonfinite": len(v) - len(finite),
            "zeros": int((finite == 0).sum()),
            "negative": int((finite < 0).sum()),
        }
        if len(finite):
            stats.update(
                mean=finite.mean(),
                sd_population=finite.std(),
                **dict(zip(Q_NAMES, np.quantile(finite, QUANTILES))),
            )
        numeric.append(stats)
    return d


def category_quality(file, split):
    columns = [
        "category",
        "brand",
        "seller_rating",
        "seller_reviews",
        "price",
        "delivery_available",
    ]
    frame = file.read(columns=columns).to_pandas()
    out = []
    for cat, g in frame.groupby("category", sort=True, dropna=False):
        brand = g.brand.astype("string").str.strip()
        out.append(
            {
                "split": split,
                "category": cat,
                "rows": len(g),
                "brand_missing": int((brand.isna() | brand.eq("")).sum()),
                "seller_rating_missing": int(g.seller_rating.isna().sum()),
                "seller_reviews_missing": int(g.seller_reviews.isna().sum()),
                "seller_rating_missing_share": g.seller_rating.isna().mean(),
                "brand_missing_share": (brand.isna() | brand.eq("")).mean(),
                "delivery_share_non_null": g.delivery_available.mean(),
                "price_zero": int(g.price.eq(0).sum()),
                "price_p50": g.price.median(),
                "price_p99": g.price.quantile(0.99),
                "price_max": g.price.max(),
            }
        )
    return out


def temporal_profile(file, split):
    parts = file.read(columns=["day_index", "hour", "minute"]).to_pandas().astype("int32")
    t = parts.day_index * 1440 + parts.hour * 60 + parts.minute
    hours = pd.Series(np.sort((t // 60).unique()))
    lo, hi = WINDOWS[split]
    in_window = t.between(lo, hi - 1)
    return {
        "split": split,
        "rows": len(t),
        "first_minute": t.min(),
        "last_minute": t.max(),
        "observed_minutes": t.nunique(),
        "expected_minutes": hi - lo,
        "empty_minutes": (hi - lo) - t.loc[in_window].nunique(),
        "rows_outside_window": (~in_window).sum(),
        "hours_with_rows": len(hours),
        "expected_hours": (hi - lo) // 60,
    }


def history_profile(file, split, items):
    cols = ["user_id", "item_id", "category", "history_count"]
    labeled = "clicked" in file.schema_arrow.names
    if labeled:
        cols.append("clicked")
    cols.extend(
        "history.list.element." + name
        for name in ["item_id", "category", "recency_rank", "hours_before_training"]
    )
    stats = defaultdict(int)
    by_group = defaultdict(lambda: [0, 0])
    age_range = []
    rank_range = []
    first_history = {}
    for batch in file.iter_batches(batch_size=16384, columns=cols):
        histories = batch.column("history")
        events = pc.list_flatten(histories)
        owner = pc.list_parent_indices(histories).to_numpy()
        length = pc.list_value_length(histories)
        lens = length.fill_null(0).to_numpy()
        given = batch.column("history_count").to_numpy(zero_copy_only=False)
        candidate = batch.column("item_id")
        category = batch.column("category")
        same_item = pc.equal(events.field("item_id"), pc.take(candidate, owner)).fill_null(False)
        same_category = pc.equal(events.field("category"), pc.take(category, owner)).fill_null(
            False
        )
        n = len(batch)
        candidate_matches = np.bincount(
            owner[same_item.to_numpy(zero_copy_only=False)], minlength=n
        )
        category_matches = np.bincount(
            owner[same_category.to_numpy(zero_copy_only=False)], minlength=n
        )
        stats["rows"] += n
        stats["null_lists"] += histories.null_count
        stats["empty_lists"] += true_count(pc.equal(length, 0))
        stats["list_length_mismatch"] += int(np.count_nonzero(given != lens))
        stats["entries_across_impressions"] += len(events)
        stats["missing_candidate_fk"] += int((items.get_indexer(candidate.to_pandas()) < 0).sum())
        item_codes = items.get_indexer(events.field("item_id").to_pandas())
        stats["missing_history_item_fk"] += int((item_codes < 0).sum())
        rank = events.field("recency_rank").to_numpy(zero_copy_only=False)
        age = events.field("hours_before_training").to_numpy(zero_copy_only=False)
        # Exact byte equality of the ordered (item_id, age) sequence. Check that taking
        # one history per device is justified, independently inside each official split.
        pairs = np.column_stack((item_codes, age))
        ends = np.cumsum(lens)
        for uid, start, end in zip(batch.column("user_id").to_pylist(), ends - lens, ends):
            key = pairs[start:end].tobytes() if start != end else b""
            if uid in first_history:
                stats["history_changed_rows"] += first_history[uid] != key
            else:
                first_history[uid] = key
                stats["entries_once_per_user"] += int(end - start)
        stats["rank_mismatch"] += int(
            (rank != np.arange(len(rank)) - np.repeat(np.cumsum(lens) - lens, lens) + 1).sum()
        )
        stats["missing_age_entries"] += events.field("hours_before_training").null_count
        stats["negative_age_entries"] += int((age < 0).sum())
        if len(age):
            age_range.extend((np.nanmin(age), np.nanmax(age)))
            rank_range.extend((np.nanmin(rank), np.nanmax(rank)))
        labels = (
            batch.column("clicked").to_numpy().astype("int32")
            if labeled
            else np.zeros(n, dtype="int32")
        )
        # Integer comparisons make the 1/2 boundary exact for every list length.
        band = np.select(
            [
                lens == 0,
                category_matches == 0,
                2 * category_matches < lens,
                category_matches < lens,
            ],
            ["empty", "0", "(0,0.5)", "[0.5,1)"],
            default="1",
        )
        group = (
            pd.DataFrame(
                {"category_share_band": band, "exact_item": candidate_matches > 0, "clicks": labels}
            )
            .groupby(["category_share_band", "exact_item"])
            .clicks.agg(["size", "sum"])
        )
        for key, group_row in group.iterrows():
            by_group[key][0] += int(group_row["size"])
            by_group[key][1] += int(group_row["sum"])
    counts = file.read(columns=["request_id", "item_id"]).to_pandas()
    stats["duplicate_request_item_extra_rows"] = int(counts.duplicated().sum())
    stats.update(
        split=split,
        users=len(first_history),
        min_age_hours=min(age_range),
        max_age_hours=max(age_range),
        min_rank=min(rank_range),
        max_rank=max(rank_range),
    )
    details = [
        {
            "split": split,
            "category_share_band": band,
            "exact_item": exact,
            "rows": n,
            "clicks": positives if labeled else None,
            "ctr": positives / n if labeled else None,
        }
        for (band, exact), (n, positives) in sorted(by_group.items())
    ]
    assert sum(row["rows"] for row in details) == file.metadata.num_rows
    return dict(stats), details


def run():
    files, fields, numeric, category, time, histories, matches = [], [], [], [], [], [], []
    vectors = pq.read_table(DATA / "item_embeddings.parquet", columns=["item_id"])
    item_index = pd.Index(vectors.column("item_id").to_pandas())
    assert item_index.is_unique and not item_index.hasnans
    for name in (*SPLITS, "item_embeddings"):
        path = DATA / f"{name}.parquet"
        file = pq.ParquetFile(path)
        n = file.metadata.num_rows
        files.append(
            {
                "file": path.name,
                "rows": n,
                "columns": len(file.schema_arrow),
                "size_bytes": path.stat().st_size,
                "label_present": "clicked" in file.schema_arrow.names,
            }
        )
        for field in file.schema_arrow:
            if role(field) != "structure":
                arr = file.read(columns=[field.name]).column(0).combine_chunks()
                fields.append(scalar_stats(arr, n, name, field, numeric))
                continue
            if field.name == "history":
                continue
            # The published embeddings are fixed-width lists. Profile shape and nulls by batch.
            nulls = sum(
                batch.column(0).null_count for batch in file.iter_batches(columns=[field.name])
            )
            fields.append(
                {
                    "split": name,
                    "field": field.name,
                    "role": "structure",
                    "type": str(field.type),
                    "rows": n,
                    "nulls": nulls,
                    "null_rate": nulls / n,
                    "vector_width": field.type.list_size,
                }
            )
        if name in SPLITS:
            category.extend(category_quality(file, name))
            time.append(temporal_profile(file, name))
            stats, groups = history_profile(file, name, item_index)
            histories.append(stats)
            matches.extend(groups)
            fields.append(
                {
                    "split": name,
                    "field": "history",
                    "role": "structure",
                    "type": "list<struct>",
                    "rows": n,
                    "nulls": stats["null_lists"],
                    "null_rate": stats["null_lists"] / n,
                    "empty": stats["empty_lists"],
                }
            )
    RESULTS.mkdir(exist_ok=True)
    for name, records in [
        ("files", files),
        ("fields", fields),
        ("numeric", numeric),
        ("category", category),
        ("time", time),
        ("history", histories),
        ("history_match", matches),
    ]:
        pd.DataFrame(records).to_csv(RESULTS / f"raw_profile_{name}.csv", index=False)


if __name__ == "__main__":
    run()
