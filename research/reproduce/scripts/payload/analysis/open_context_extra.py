"""Candidate comparisons inside the current request and causal fine-grained user tastes."""

import json
import numpy as np
import pandas as pd
from open_context import CACHE, DATA, PROJECTION, SPLITS, match


def facet_history(rows, facet):
    keys = ["user_id", facet]
    hist = (
        rows.groupby([*keys, "t"], observed=True, sort=True, dropna=False)
        .size()
        .rename("rows")
        .reset_index()
    )
    by = hist.groupby(keys, observed=True, sort=False, dropna=False)
    count = f"profile_{facet}_prior_count"
    gap = f"profile_{facet}_prior_gap"
    hist[count] = by.rows.cumsum() - hist.rows
    hist[gap] = hist.t - by.t.shift()
    extra = match(rows, hist, [*keys, "t"], [count, gap])
    name = f"profile_{facet}_prior_share"
    extra[name] = extra[count] / rows.user_past.replace(0, np.nan).to_numpy()
    return extra


def prepare():
    d = pd.read_parquet(
        DATA / "derived_events.parquet",
        columns=[
            "user_id",
            "request_id",
            "subcategory",
            "brand",
            "t",
            "user_past",
            "price",
            "req_n",
        ],
    )
    ids = pd.concat(
        [pd.read_parquet(DATA / f"{s}.parquet", columns=["row_id"]) for s in SPLITS],
        ignore_index=True,
    )
    d["row_id"] = ids.row_id
    del ids
    d["price_tier"] = np.floor(np.log2(d.price.clip(lower=1))).astype("int16")
    all_feats = {}
    for col in ["subcategory", "brand", "price_tier"]:
        all_feats.update(facet_history(d, col))
    # A missing brand does not reveal a common brand preference.
    for name in all_feats:
        if "brand" in name:
            all_feats[name][d.brand.isna()] = np.nan
    intent = list(all_feats)
    # Candidate-level history scores, already evaluated on the correct boundary, may
    # also be compared with the score of the competing candidates in this same request.
    prior_cols = [
        "item_prior_ctr",
        "item_decay_ctr",
        "item_prior_show_count",
        "user_item_prior_show_count",
        "history_same_item_count",
        "history_same_category_count",
        "als_plain_updated_items_updated_users_snapshot",
    ]
    paths = [
        PROJECTION,
        DATA / "research_cache/open_projection/T0.parquet",
        DATA / "research_cache/open_projection/TEST.parquet",
    ]
    baseline = pd.concat(
        [pd.read_parquet(path, columns=["row_id", *prior_cols]) for path in paths],
        ignore_index=True,
    )
    assert baseline.row_id.is_unique and d.row_id.isin(baseline.row_id).all()
    baseline = baseline.set_index("row_id").reindex(d.row_id)
    baseline.index = d.index
    req = pd.concat([d[["request_id", "req_n"]], baseline], axis=1)
    del baseline
    peers = []
    for col in prior_cols:
        x = req[col]
        by = req.groupby("request_id", sort=False, observed=True)[col]
        n = by.transform("count") - x.notna().astype("int32")
        total = by.transform("sum") - x.fillna(0)
        mean = total / n.replace(0, np.nan)
        for label, values in [("mean", mean), ("gap", x - mean)]:
            k = f"peer_{col}_{label}"
            peers.append(k)
            all_feats[k] = values.to_numpy(dtype="float32")
    out = pd.concat([d[["row_id"]], pd.DataFrame(all_feats, dtype="float32")], axis=1)
    assert out.row_id.is_unique
    out.to_parquet(CACHE / "extra.parquet", index=False)
    (CACHE / "extra_groups.json").write_text(
        json.dumps({"facet": intent, "peerrank": peers}, indent=2)
    )
    print("Extra", out.shape, flush=True)


if __name__ == "__main__":
    prepare()
