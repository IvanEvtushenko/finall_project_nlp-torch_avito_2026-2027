"""Reproduce the second EDA's context features and audits from the organizer Parquets."""

import os

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from sklearn.metrics import log_loss, roc_auc_score

from discovery import CONTEXT, PEERS, build_context, label_release
from events import DATA, SPLITS, add_behavior, load_events, save


CACHE = DATA / "research_cache" / "context.parquet"
CUTS = {"T0": 0, "T1": 960, "T2": 1440, "T3": 2400, "V": 2880, "TEST": 3840}
EVAL_BLOCKS = ["T3", "V", "TEST"]
PRICE = ["hist_price_n", "hist_price_log_ratio"]
PEER_PRICE = ["peer_price_n", "peer_price_log_ratio"]
SUPPORT = ("subcat", "subcat_price", "subcat_delivery")
RATE = [f"{family}_{suffix}" for family in SUPPORT for suffix in ("ctr", "n")]
OUTPUT = [*PRICE, *RATE, *CONTEXT, *PEERS, *PEER_PRICE]
ALPHA = 20


def compare_history_prices():
    """Each historical view is one observation. Never compare a candidate to itself."""
    row_ids, counts, ratios = [], [], []
    columns = [
        "row_id",
        "item_id",
        "category",
        "price",
        "history.list.element.item_id",
        "history.list.element.category",
        "history.list.element.price",
    ]
    for split in SPLITS:
        for batch in pq.ParquetFile(DATA / f"{split}.parquet").iter_batches(
            batch_size=32_768, columns=columns
        ):
            hist = batch.column("history")
            viewed = pc.list_flatten(hist)
            parents = pc.list_parent_indices(hist)
            current = pc.take(batch.column("item_id"), parents)
            category = pc.take(batch.column("category"), parents)
            price = batch.column("price").to_numpy(zero_copy_only=False)
            eligible = pc.and_kleene(
                pc.not_equal(viewed.field("item_id"), current),
                pc.equal(viewed.field("category"), category),
            )
            eligible = pc.and_kleene(eligible, pc.greater(viewed.field("price"), 0))
            use = pc.fill_null(eligible, False)
            examples = pd.DataFrame(
                {
                    "pos": pc.filter(parents, use).to_numpy(),
                    "price": pc.filter(viewed.field("price"), use).to_numpy(),
                }
            )
            stats = examples.groupby("pos").price.agg(["size", "median"])
            n = np.zeros(len(batch), dtype=np.int16)
            ratio = np.full(len(batch), np.nan, dtype=np.float64)
            ix = stats.index.to_numpy(dtype=np.int64)
            ix = ix[price[ix] > 0]
            n[ix] = stats.loc[ix, "size"].to_numpy()
            ratio[ix] = np.log(price[ix] / stats.loc[ix, "median"].to_numpy())
            row_ids.append(batch.column("row_id"))
            counts.append(n)
            ratios.append(ratio)
    keys = pd.Series(pd.arrays.ArrowExtensionArray(pa.chunked_array(row_ids)))
    assert keys.is_unique and keys.notna().all()
    return keys, np.concatenate(counts), np.concatenate(ratios)


def request_prices(d):
    """Median of valid other items of the same category in the current observed request."""
    keys = ["request_id", "category"]
    valid = d.loc[d.price.gt(0) & d.req_n.gt(1), keys + ["item_id", "price"]].copy()
    assert not valid.duplicated(keys + ["item_id"]).any()
    pairs = valid.reset_index(names="impression").merge(valid, on=keys, suffixes=("", "_other"))
    pairs = pairs.loc[pairs.item_id.ne(pairs.item_id_other)]
    stats = pairs.groupby("impression").price_other.agg(["size", "median"])
    d["peer_price_n"] = 0
    d.loc[stats.index, "peer_price_n"] = stats["size"]
    d["peer_price_log_ratio"] = np.log(d.price.loc[stats.index] / stats["median"])


def add_hierarchical_ctr(d):
    """T0 quartiles, fixed block snapshots and two levels of smoothing with weight 20."""
    d["subcategory"] = d.subcategory.astype("string").str.strip().replace("", pd.NA)
    warm = d.loc[d.block.eq("T0") & d.price.gt(0)]
    quartiles = warm.groupby("subcategory").price.quantile([0.25, 0.50, 0.75]).unstack()
    edges = quartiles.reindex(d.subcategory).to_numpy()
    valid = d.price.gt(0) & np.isfinite(edges).all(axis=1)
    d["price_bin"] = ((d.price.to_numpy()[:, None] >= edges).sum(axis=1)).astype(float)
    d.loc[~valid, "price_bin"] = np.nan
    release = label_release(d)
    for name in RATE:
        d[name] = np.float32(0 if name.endswith("_n") else np.nan)

    audits = []
    for block, cut in CUTS.items():
        past = d.loc[d.t.lt(cut) & d.clicked.notna()]
        eligible = past.loc[release[past.index] < cut]
        idx = d.index[d.block.eq(block)]
        stats = {
            "block": block,
            "cutoff": cut,
            "total_past": len(past),
            "released": len(eligible),
            "mean_released_ctr": eligible.clicked.mean(),
            "latest_used_show": eligible.t.max(),
            "latest_used_release": np.max(release[eligible.index]) if len(eligible) else np.nan,
        }
        audits.append(stats)
        if eligible.empty:
            continue
        assert stats["latest_used_show"] < cut and stats["latest_used_release"] < cut
        for family, keys in [
            ("subcat", ["subcategory"]),
            ("subcat_price", ["subcategory", "price_bin"]),
            ("subcat_delivery", ["subcategory", "delivery_available"]),
        ]:
            groups = eligible.groupby(keys, observed=True).clicked.agg(["sum", "count"])
            joined = d.loc[idx, keys].join(groups, on=keys, validate="m:1")
            n = joined["count"].fillna(0)
            prior = eligible.clicked.mean() if family == "subcat" else d.loc[idx, "subcat_ctr"]
            smoothed = (joined["sum"].fillna(0) + ALPHA * prior) / (n + ALPHA)
            d.loc[idx, family + "_ctr"] = smoothed.to_numpy(dtype="float32")
            d.loc[idx, family + "_n"] = n.to_numpy(dtype="float32")
    return pd.DataFrame(audits)


def summarize(d):
    prices, scores = [], []
    for block in EVAL_BLOCKS:
        frame = d.loc[d.block.eq(block)]
        for source, (support, ratio) in [("history", PRICE), ("request_peer", PEER_PRICE)]:
            bands = pd.cut(
                frame[ratio].astype(float),
                [-np.inf, *np.log([0.5, 0.8, 1.25, 2]), np.inf],
                labels=["<0.5", "0.5-0.8", "0.8-1.25", "1.25-2", "2+"],
                right=False,
            )
            assert bands.notna().equals(frame[ratio].notna())
            cells = pd.DataFrame(
                {
                    "support": np.select(
                        [frame[support].eq(k) for k in (0, 1, 2)], ["0", "1", "2"], default="3+"
                    ),
                    "ratio_band": bands.astype("string").fillna("missing"),
                    "clicked": frame.clicked,
                }
            )
            result = cells.groupby(["support", "ratio_band"], observed=True).clicked.agg(
                rows="size", labelled="count", clicks=lambda y: y.sum(min_count=1)
            )
            result["ctr"] = result.clicks.div(result.labelled.replace(0, np.nan))
            prices.append(result.reset_index().assign(block=block, source=source))
        for population, mask in [
            ("all", np.ones(len(frame), dtype=bool)),
            ("empty_history", frame.history_count.eq(0)),
        ]:
            group = frame.loc[mask]
            for family, predictor in zip(SUPPORT, ["parent", "price", "delivery"]):
                pr = group[family + "_ctr"]
                n = group[family + "_n"]
                assert pr.between(0, 1).all()
                labelled = group.clicked.notna()
                y = group.clicked.loc[labelled]
                scores.append(
                    dict(
                        block=block,
                        predictor=predictor,
                        population=population,
                        rows=len(group),
                        labelled=len(y),
                        clicks=y.sum(min_count=1),
                        mean_score=pr.mean(),
                        supported_20=n.ge(20).sum(),
                        auc=roc_auc_score(y, pr.loc[labelled]) if len(y) else np.nan,
                        logloss=log_loss(y, pr.loc[labelled]) if len(y) else np.nan,
                    )
                )
    return pd.concat(prices, ignore_index=True), pd.DataFrame(scores)


def price_standardization(d):
    """Match composition for two budget groups with at least three eligible historical views."""
    rows = []
    for block in ("T3", "V"):
        g = d.loc[d.block.eq(block) & d.hist_price_n.ge(3)].copy()
        ratio = g.hist_price_log_ratio
        central = ratio.ge(np.log(0.8)) & ratio.lt(np.log(1.25))
        expensive = ratio.ge(np.log(2.0))
        g = g.loc[central | expensive].copy()
        g["price_relation"] = np.where(expensive.loc[g.index], "twice_or_more", "near_median")
        g["four_hour"] = g.t.mod(1440) // 240
        keys = ["subcategory", "price_bin", "four_hour"]
        cells = g.groupby(keys + ["price_relation"], observed=True).clicked.agg(["count", "sum"])
        sizes = cells["count"].unstack("price_relation")
        # Common strata in which both relations have at least five impressions.
        sizes = sizes.loc[sizes.min(axis=1, skipna=False).ge(5)]
        assert not sizes.empty
        weights = sizes.sum(axis=1) / sizes.sum().sum()
        for relation in sizes.columns:
            common = cells.xs(relation, level="price_relation").loc[sizes.index]
            raw = g.loc[g.price_relation.eq(relation), "clicked"]
            rows.append(
                dict(
                    block=block,
                    relation=relation,
                    rows=len(raw),
                    clicks=raw.sum(),
                    raw_ctr=raw.mean(),
                    common_strata=len(sizes),
                    common_rows=common["count"].sum(),
                    common_clicks=common["sum"].sum(),
                    raw_common_ctr=common["sum"].sum() / common["count"].sum(),
                    standardized_ctr=(weights * common["sum"] / common["count"]).sum(),
                )
            )
    return pd.DataFrame(rows)


def compare_coverage(d):
    reference = pd.read_csv(DATA.parent / "results" / "idea_coverage.csv")
    measures = {
        "budget_1_view": d.hist_price_n.ge(1),
        "budget_3_views": d.hist_price_n.ge(3),
        "price_bin_20_labels": d.subcat_price_n.ge(20),
        "delivery_available_20_labels": d.subcat_delivery_n.ge(20),
        "different_priced_peer": d.peer_price_n.gt(0),
    }
    for row in reference.loc[reference.condition.isin(measures)].itertuples():
        mask = d.block.eq(row.block)
        if row.population == "empty_history":
            mask &= d.history_count.eq(0)
        assert mask.sum() == row.rows and (measures[row.condition] & mask).sum() == row.covered, row


def run():
    # Both functions read train/val/test successively, retaining organizer order.
    keys, support, ratio = compare_history_prices()
    raw = add_behavior(load_events(keep_row_id=True))
    expected_ids = raw.pop("row_id").astype("string[pyarrow]")
    assert expected_ids.equals(keys.astype("string[pyarrow]"))
    need = [
        "t",
        "split",
        "block",
        "user_id",
        "session_id",
        "category",
        "subcategory",
        "price",
        "delivery_available",
        "clicked",
        "history_count",
        "request_id",
        "item_id",
        "req_n",
        "within_gap",
        "session_gap",
        "pair_past",
        "short_repeat",
    ]
    d = build_context(raw[need])
    del raw
    d["hist_price_n"], d["hist_price_log_ratio"] = support, ratio
    assert d.hist_price_log_ratio.notna().equals(d.hist_price_n.gt(0))
    request_prices(d)
    assert d.peer_price_log_ratio.notna().equals(d.peer_price_n.gt(0))
    audits = add_hierarchical_ctr(d)
    compare_coverage(d)
    prices, scores = summarize(d)
    frame = d[OUTPUT].astype("float32")
    assert not np.isinf(frame.to_numpy()).any()
    frame.insert(0, "row_id", keys)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    tmp = CACHE.with_suffix(".partial.parquet")
    frame.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, CACHE)
    save("research_context_price", prices)
    save("research_context_price_matched", price_standardization(d))
    save("research_context_ctr", scores)
    save("research_context_audit", audits)
    print("Saved", len(frame), "rows and", len(OUTPUT), "features to", CACHE, flush=True)


if __name__ == "__main__":
    run()
