"""Count impressions on which shortlisted features can supply information, using organizer data."""
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from discovery import label_release
from events import DATA, OUT


def valid_vectors():
    valid = {"text": set(), "image": set()}
    source = pq.ParquetFile(DATA / "item_embeddings.parquet")
    for batch in source.iter_batches(batch_size=4096):
        keys = np.asarray(batch.column("item_id").to_pylist())
        for modality, items in valid.items():
            col = batch.column(f"{modality}_embedding")
            vectors = pc.list_flatten(col).to_numpy().reshape(len(keys), -1)
            items.update(keys[np.any(vectors != 0, axis=1)])
    return valid


def histories():
    valid = valid_vectors()
    columns = ["hour", "day_index", "item_id", "price", "category",
               "history.list.element.item_id", "history.list.element.price",
               "history.list.element.category"]
    for split, block in [("train", "T3"), ("val", "V"), ("test", "TEST")]:
        counts = Counter()
        for batch in pq.ParquetFile(DATA / f"{split}.parquet").iter_batches(
            batch_size=16384, columns=columns
        ):
            if split == "train":
                mask = pc.and_(pc.equal(batch.column("day_index"), 1),
                               pc.greater_equal(batch.column("hour"), 16))
                batch = batch.filter(mask)
            counts["all"] += len(batch)
            for row in batch.to_pylist():
                item = row["item_id"]
                other = [e for e in row["history"] if e["item_id"] != item]
                prices = [e["price"] for e in other if e["category"] == row["category"]
                          and e["price"] is not None and e["price"] > 0]
                if row["price"] is not None and row["price"] > 0:
                    counts["budget_1_view"] += len(prices) >= 1
                    counts["budget_3_views"] += len(prices) >= 3
                unique = {e["item_id"] for e in other}
                for modality, items in valid.items():
                    n = sum(viewed in items for viewed in unique) if item in items else 0
                    counts[f"{modality}_2_unique"] += n >= 2
                    counts[f"{modality}_4_unique"] += n >= 4
        for key in ["budget_1_view", "budget_3_views", "text_2_unique", "text_4_unique",
                    "image_2_unique", "image_4_unique"]:
            yield block, key, "all", counts[key], counts["all"]


def group_support():
    cols = ["t", "split", "block", "user_id", "session_id", "subcategory", "price",
            "delivery_available", "clicked", "history_count", "request_id", "category", "item_id"]
    d = pd.read_parquet(DATA / "derived_events.parquet", columns=cols)
    d["subcategory"] = d["subcategory"].astype("string").str.strip().replace("", pd.NA)
    release = label_release(d)
    prior = d[d.block.eq("T0") & d.price.gt(0)]
    quartiles = prior.groupby("subcategory").price.quantile([.25, .50, .75]).unstack()
    edges = quartiles.reindex(d.subcategory).to_numpy()
    valid_price = d.price.gt(0) & np.isfinite(edges).all(axis=1)
    d["price_bin"] = ((d.price.to_numpy()[:, None] >= edges).sum(axis=1)).astype(float)
    d.loc[~valid_price, "price_bin"] = np.nan

    for block, cut in [("T3", 2400), ("V", 2880), ("TEST", 3840)]:
        past = d[d.t.lt(cut) & (release < cut) & d.clicked.notna()]
        target = d[d.block.eq(block)].copy()
        for field in ["price_bin", "delivery_available"]:
            keys = ["subcategory", field]
            counts = past.groupby(keys, observed=True).size().rename("support")
            support = target.join(counts, on=keys, validate="m:1").support.fillna(0)
            for name, mask in [("all", np.ones(len(target), dtype=bool)),
                               ("empty_history", target.history_count.eq(0))]:
                yield block, field + "_20_labels", name, int(support[mask].ge(20).sum()), int(mask.sum())
        target["valid_peer"] = target.price.gt(0).astype(int)
        # Exclude every row for this same item, so duplicate impressions cannot provide a peer.
        req_cat = ["request_id", "category"]
        others = (target.groupby(req_cat, observed=True).valid_peer.transform("sum") -
                  target.groupby(req_cat + ["item_id"], observed=True).valid_peer.transform("sum"))
        yield block, "different_priced_peer", "all", int((target.price.gt(0) & others.gt(0)).sum()), len(target)


if __name__ == "__main__":
    counts = pd.DataFrame([*histories(), *group_support()],
                          columns=["block", "condition", "population", "covered", "rows"])
    assert (counts.covered.between(0, counts.rows)).all()
    counts["share"] = counts.covered / counts.rows
    counts.to_csv(OUT / "idea_coverage.csv", index=False)
