"""Static profile and leave-user-out item co-visitation for each impression.

A user's own donated history is available at their first request. The graph uses
only histories of users already observed strictly before each block start. Its
counts are device counts, so the current user's vote can be removed exactly.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy import sparse
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "research_cache/open_history"
CUTS = np.array([0, 960, 1440, 2400, 2880, 3840])
SPLITS = ["train", "val", "test"]
PROFILE = [
    "hc_unique",
    "hc_days",
    "hc_last5",
    "hs_last5",
    "hc_repeat_fraction",
    "hs_share",
    "hb_share",
    "hi_best_rank",
    "hc_best_rank",
    "h_unique",
    "h_active_days",
    "hc_spread_hours",
    "h_top_category_share",
]
GRAPH = [
    "graph_item_users",
    "graph_edge_fraction",
    "graph_co_sum",
    "graph_cos_max",
    "graph_cos_mean",
    "graph_neighbor_rarity",
    "graph_pop_vs_recent",
]


def load_index():
    frames = []
    for split in SPLITS:
        frames.append(
            pd.read_parquet(
                DATA / f"{split}.parquet",
                columns=["row_id", "user_id", "item_id", "hour", "day_index", "minute"],
                dtype_backend="pyarrow",
            )
        )
    rows = pd.concat(frames, ignore_index=True)
    rows["user"], users = pd.factorize(rows.pop("user_id"))
    items = pq.read_table(DATA / "item_embeddings.parquet", columns=["item_id"])[
        "item_id"
    ].combine_chunks()
    item_col = pc.index_in(pa.array(rows.pop("item_id")), value_set=items)
    assert item_col.null_count == 0
    rows["item"] = item_col.to_numpy().astype("int32")
    ts = (
        1440 * rows.pop("day_index").astype("int32")
        + 60 * rows.pop("hour").astype("int32")
        + rows.pop("minute").astype("int32")
    )
    rows["block_i"] = (np.searchsorted(CUTS, ts, side="right") - 1).astype("int8")
    first = np.full(len(users), np.iinfo("int32").max, dtype="int32")
    np.minimum.at(first, rows.user.to_numpy(), np.arange(len(rows), dtype="int32"))
    # first row in file is only for deduplicating the static list. The temporal cutoff uses block minimum.
    first_block = np.full(len(users), len(CUTS), dtype="int8")
    np.minimum.at(first_block, rows.user, rows.block_i)
    return rows, items, first, first_block


def batches():
    pos = 0
    columns = [
        "category",
        "subcategory",
        "brand",
        *[
            "history.list.element." + k
            for k in [
                "item_id",
                "category",
                "subcategory",
                "brand",
                "recency_rank",
                "hours_before_training",
            ]
        ],
    ]
    for split in SPLITS:
        for batch in pq.ParquetFile(DATA / f"{split}.parquet").iter_batches(
            batch_size=16384, columns=columns
        ):
            if len(batch):
                yield pos, batch
            pos += len(batch)


def bin_count(index, n):
    return np.bincount(index, minlength=n)


def fallback(a):
    """Zero denominators represent unavailable profiles."""
    return np.where(a, a, np.nan)


def unique_count(parent, values, n):
    if not len(parent):
        return np.zeros(n, dtype="int32")
    order = np.lexsort((values, parent))
    p, v = parent[order], values[order]
    first = np.r_[True, (p[1:] != p[:-1]) | (v[1:] != v[:-1])]
    return bin_count(p[first], n)


def prep():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, items, first, first_block = load_index()
    n = len(rows)
    out = np.full((n, len(PROFILE)), np.nan, dtype="float32")
    triples = []
    for pos, b in batches():
        size = len(b)
        hist = b.column("history")
        e = pc.list_flatten(hist)
        parent = pc.list_parent_indices(hist).to_numpy()
        original = parent + pos
        user = rows.user.to_numpy()[original]
        idx = pc.index_in(e.field("item_id"), value_set=items)
        assert idx.null_count == 0
        hi = idx.to_numpy().astype("int32")
        ai = rows.item.to_numpy()[original]
        first_time = original == first[user]
        if first_time.any():
            triples.append(np.c_[user[first_time], hi[first_time]].astype("int32"))
        attrs = {}
        for k in ["category", "subcategory", "brand"]:
            attrs[k] = pc.fill_null(
                pc.equal(e.field(k), pc.take(b.column(k), parent)), False
            ).to_numpy(zero_copy_only=False)
        days = e.field("hours_before_training").to_numpy() // 24
        age = e.field("hours_before_training").to_numpy()
        rank = e.field("recency_rank").to_numpy()
        other = hi != ai
        cat = attrs["category"] & other
        sub = attrs["subcategory"] & other
        brand = attrs["brand"] & cat
        count = bin_count(parent[other], size)
        cat_n = bin_count(parent[cat], size)
        cat_unique = unique_count(parent[cat], hi[cat], size)
        short = other & (rank <= 5)
        short_n = bin_count(parent[short], size)

        def extrema(mask, source, how):
            buf = np.full(size, np.inf if how == "min" else -np.inf)
            fn = np.minimum if how == "min" else np.maximum
            fn.at(buf, parent[mask], source[mask])
            buf[~np.isfinite(buf)] = np.nan
            return buf

        cat_codes = pc.dictionary_encode(e.field("category")).indices
        code = pc.fill_null(cat_codes, -1).to_numpy()
        if len(parent):
            order = np.lexsort((code[other], parent[other]))
            pr, cc = parent[other][order], code[other][order]
            dominant = np.zeros(size)
            if len(pr):
                starts = np.flatnonzero(
                    np.r_[True, (pr[1:] != pr[:-1]) | (cc[1:] != cc[:-1])]
                )
                np.maximum.at(dominant, pr[starts], np.diff(np.r_[starts, len(pr)]))
        else:
            dominant = np.zeros(size)
        values = [
            cat_unique,
            unique_count(parent[cat], days[cat], size),
            bin_count(parent[short & cat], size) / fallback(short_n),
            bin_count(parent[short & sub], size) / fallback(short_n),
            1 - cat_unique / fallback(cat_n),
            bin_count(parent[sub], size) / fallback(count),
            bin_count(parent[brand], size) / fallback(count),
            extrema(~other, rank, "min"),
            extrema(cat, rank, "min"),
            unique_count(parent[other], hi[other], size),
            unique_count(parent[other], days[other], size),
            extrema(cat, age, "max") - extrema(cat, age, "min"),
            dominant / fallback(count),
        ]
        out[pos : pos + size] = np.column_stack(values)
    ids = np.vstack(triples)
    history = sparse.csr_matrix(
        (np.ones(len(ids), dtype="float32"), (ids[:, 0], ids[:, 1])),
        shape=(len(first), len(items)),
    )
    history.data[:] = 1
    del ids, triples
    graph_features = np.full((n, len(GRAPH)), np.nan, dtype="float32")
    for block in range(1, len(CUTS)):
        pos = np.flatnonzero(rows.block_i.to_numpy() == block)
        if not len(pos):
            continue
        avail = first_block < block
        source = history[avail]
        counts = np.asarray(source.sum(axis=0)).ravel()
        pairs = (source.T @ source).tocsr()
        past_idx = rows.block_i.to_numpy() < block
        shows = np.bincount(rows.item.to_numpy()[past_idx], minlength=len(items))
        print("graph", block, source.nnz, pairs.nnz, flush=True)
        for st in range(0, len(pos), 12288):
            ix = pos[st : st + 12288]
            u = rows.user.to_numpy()[ix]
            candidate = rows.item.to_numpy()[ix]
            old = avail[u]
            self_vote = old & np.asarray(history[u, candidate]).ravel().astype(bool)
            cand_n = counts[candidate] - self_vote
            h = history[u].tocoo()
            rel = h.row
            good = candidate[rel] != h.col
            rel = rel[good]
            other = h.col[good]
            cand = candidate[rel]
            if len(rel):
                freq = np.asarray(pairs[cand, other]).ravel() - self_vote[rel]
                assert np.min(freq) >= 0
            else:
                freq = np.empty(0)
            other_n = counts[other] - old[rel]
            cs = freq / np.sqrt((cand_n[rel] + 2) * (other_n + 2))
            sz = len(ix)
            nn = bin_count(rel, sz)
            best = np.zeros(sz)
            np.maximum.at(best, rel, cs)
            best[nn == 0] = np.nan
            graph_features[ix] = np.column_stack(
                [
                    np.log1p(cand_n),
                    bin_count(rel[freq > 0], sz) / fallback(nn),
                    np.log1p(np.bincount(rel, weights=freq, minlength=sz)),
                    best,
                    np.bincount(rel, weights=cs, minlength=sz) / fallback(nn),
                    np.bincount(rel, weights=np.log1p(other_n), minlength=sz)
                    / fallback(nn),
                    np.log1p(cand_n) - np.log1p(shows[candidate]),
                ]
            )
    frame = pd.DataFrame(
        np.column_stack([out, graph_features]), columns=PROFILE + GRAPH
    )
    frame.insert(0, "row_id", rows.row_id)
    assert frame.row_id.is_unique
    target = OUT / "features.parquet"
    frame.to_parquet(target.with_suffix(".tmp"), index=False)
    target.with_suffix(".tmp").replace(target)


if __name__ == "__main__":
    with threadpool_limits(2):
        prep()
