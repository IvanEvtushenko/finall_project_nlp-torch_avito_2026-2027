"""One row per organizer impression. Compute only strictly preceding-minute counts."""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results"
SPLITS = ("train", "val", "test")
IDS = ["user_id", "item_id", "session_id", "request_id"]
COLS = [
    "row_id",
    *IDS,
    "day_index",
    "hour",
    "minute",
    "category",
    "brand",
    "subcategory",
    "price",
    "seller_rating",
    "seller_reviews",
    "seller_is_pro",
    "image_count",
    "has_image",
    "history_count",
    "delivery_available",
]


def load_events(*, keep_row_id=False):
    blocks = []
    for split in SPLITS:
        cols = COLS + (["clicked"] if split != "test" else [])
        part = pd.read_parquet(DATA / f"{split}.parquet", columns=cols)
        assert not part[["row_id", *IDS]].isna().any().any()
        assert part.row_id.is_unique
        assert part.history_count.between(0, 30).all()
        if split != "test":
            assert part.clicked.isin([0, 1]).all()
        part["split"] = split
        blocks.append(part)
    data = pd.concat(blocks, ignore_index=True)
    assert data.row_id.is_unique
    template = pd.read_csv(DATA / "sample_submission.csv", usecols=["row_id"])
    assert template.row_id.is_unique and set(template.row_id) == set(blocks[-1].row_id)
    for col in IDS:
        data[col] = pd.factorize(data[col], sort=False)[0].astype("int32")
    for col in ["split", "category", "brand", "subcategory"]:
        data[col] = data[col].astype("category")
    data["t"] = 1440 * data.day_index.astype("int32") + 60 * data.hour.astype("int32") + data.minute
    assert data.groupby("request_id").t.nunique().max() == 1
    assert data.groupby("request_id").session_id.nunique().max() == 1
    assert data.groupby("session_id").user_id.nunique().max() == 1
    for col in ["session_id", "request_id"]:
        assert data.groupby(col).split.nunique().max() == 1
    assert (data.loc[data.split.eq("train"), "t"] < 2880).all()
    assert data.loc[data.split.eq("val"), "t"].between(2880, 3839).all()
    assert data.loc[data.split.eq("test"), "t"].between(3840, 4319).all()
    data["block"] = np.select(
        [data.t < 960, data.t < 1440, data.t < 2400, data.t < 2880, data.t < 3840],
        ["T0", "T1", "T2", "T3", "V"],
        default="TEST",
    )
    return data if keep_row_id else data.drop(columns=["row_id"])


def minute_stats(data, keys, prefix):
    """Collapse ties before shift. A same-minute peer never enters past features."""
    g = data.groupby(keys + ["t"], observed=True, sort=True).size().rename("n").reset_index()
    by = g.groupby(keys, observed=True, sort=False)
    g[prefix + "_past"] = by.n.cumsum() - g.n
    g[prefix + "_gap"] = g.t - by.t.shift()
    cols = [prefix + "_past", prefix + "_gap"]
    return (
        data[keys + ["t"]]
        .merge(g[keys + ["t"] + cols], on=keys + ["t"], how="left", sort=False, validate="m:1")[
            cols
        ]
        .set_axis(data.index)
    )


def add_behavior(d):
    d = d.copy()
    for keys, label in [
        (["user_id", "item_id"], "pair"),
        (["user_id", "item_id", "session_id"], "within"),
        (["user_id"], "user"),
        (["item_id"], "item"),
        (["session_id"], "session"),
        (["user_id", "category"], "ucat"),
    ]:
        d = pd.concat([d, minute_stats(d, keys, label)], axis=1)
    d["req_n"] = d.groupby("request_id").t.transform("size")
    d["req_size"] = d.req_n.clip(upper=3)
    d["same_prev"] = d.pair_gap.notna() & d.pair_gap.eq(d.within_gap)
    d["short_repeat"] = d.same_prev & d.pair_gap.le(4)
    d["new_item"] = False
    d["new_user"] = False
    for block, g in d.groupby("block", sort=False):
        past = d[d.t < g.t.min()]
        d.loc[g.index, "new_item"] = ~g.item_id.isin(past.item_id)
        d.loc[g.index, "new_user"] = ~g.user_id.isin(past.user_id)
    # Strictly earlier requests, including when several requests share a minute.
    req = d.drop_duplicates("request_id")[["request_id", "session_id", "t"]].copy()
    req["req_past"] = minute_stats(req, ["session_id"], "q").q_past
    d["req_past"] = d.request_id.map(req.set_index("request_id").req_past)
    d["session_age"] = d.t - d.groupby("session_id").t.transform("min")
    return d


def summary(d, keys):
    g = d.groupby(keys, observed=True, dropna=False).clicked
    tab = g.agg(rows="size", labelled="count", clicks=lambda y: y.sum(min_count=1)).reset_index()
    tab["ctr"] = tab.clicks / tab.labelled.replace(0, np.nan)
    return tab


def save(name, table):
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / (name + ".csv"), index=False)
    return table


def split_inventory(d):
    stats = summary(d, ["split"])
    for col in IDS:
        stats[col] = stats.split.map(d.groupby("split", observed=True)[col].nunique()).astype(int)
    return stats


def request_standardization(d):
    # Direct standardization on shared category x hour strata, within split.
    g = summary(d[d.clicked.notna()], ["split", "category", "hour", "req_size"])
    counts = g.pivot_table(
        index=["split", "category", "hour"], columns="req_size", values="rows", observed=True
    )
    common = counts.dropna().index
    valid = g.set_index(["split", "category", "hour"]).loc[common].reset_index()
    w = counts.loc[common].sum(axis=1).rename("volume").reset_index()
    w["weight"] = w.volume / w.groupby("split", observed=True).volume.transform("sum")
    joined = valid.merge(w, on=["split", "category", "hour"], validate="m:1")
    joined["weighted"] = joined.ctr * joined.weight
    result = (
        joined.groupby(["split", "req_size"], observed=True)
        .agg(
            adjusted_ctr=("weighted", "sum"),
            shared_strata=("weight", "size"),
            in_common=("rows", "sum"),
        )
        .reset_index()
    )
    return g, result.merge(
        summary(d[d.clicked.notna()], ["split", "req_size"]), on=["split", "req_size"]
    )


def audit_ties(d):
    # Replicates the stand's file-order tie-break where the initial order
    # is the first appearance of a request in the organizer file.
    req = d.drop_duplicates("request_id")[["request_id", "session_id", "t"]].copy()
    req = req.sort_values(["session_id", "t"], kind="stable")
    req["old_order"] = req.groupby("session_id").cumcount()
    old = d.request_id.map(req.set_index("request_id").old_order)
    same_minute = req.groupby(["session_id", "t"]).request_id.transform("size").gt(1)
    tmp = d.assign(
        affected=old.ne(d.req_past), tied=d.request_id.isin(req.loc[same_minute, "request_id"])
    )
    return summary(tmp[tmp.block.isin(["T3", "V"])], ["block", "affected", "tied"])


def initial_tables(d):
    save("inventory", split_inventory(d))
    save("hourly", summary(d, ["split", "day_index", "hour"]))
    save("categories", summary(d, ["split", "category"]))
    save(
        "brand",
        d[d.split.eq("train")]
        .groupby("category", observed=True)
        .brand.agg(rows="size", filled="count", brands="nunique")
        .reset_index(),
    )
    sales = d[d.split.eq("train")].groupby(["category", "brand"], observed=True).item_id.nunique()
    save(
        "brand_support",
        sales.groupby("category", observed=True)
        .agg(brands="size", median_listings="median", mean_listings="mean")
        .reset_index(),
    )
    req_strata, adjusted = request_standardization(d)
    save("request_strata", req_strata)
    save("request_standardized", adjusted)
    save(
        "request_session",
        d.groupby("split", observed=True)
        .agg(
            rows=("t", "size"),
            requests=("request_id", "nunique"),
            sessions=("session_id", "nunique"),
        )
        .reset_index(),
    )
    save(
        "cold",
        summary(
            d.assign(has_history=d.history_count.gt(0)),
            ["block", "new_user", "new_item", "has_history"],
        ),
    )
    tr = d[d.split.eq("train")].copy()
    pair = tr.groupby(["user_id", "item_id"]).t
    lo, hi = pair.transform("min"), pair.transform("max")
    tr["pair_role"] = np.select(
        [
            pair.transform("size").eq(1),
            tr.t.eq(lo) & hi.gt(lo),
            tr.t.gt(lo),
            tr.t.eq(lo) & hi.eq(lo),
        ],
        ["singleton", "first_minute_future", "later_minute", "same_minute_only"],
        default="other",
    )
    save("pair_roles", summary(tr, ["pair_role"]))
    d = d.assign(prior_pair=d.pair_past.gt(0))
    save("repeats", summary(d[d.clicked.notna()], ["split", "prior_pair"]))
    rep = d[d.pair_gap.notna() & d.clicked.notna()].copy()
    rep["gap_bin"] = pd.cut(
        rep.pair_gap,
        [0, 1, 2, 4, 5, 10, 30, 120, np.inf],
        labels=["1", "2", "3–4", "5", "6–10", "11–30", "31–120", "121+"],
    )
    save("gap_bins", summary(rep, ["day_index", "same_prev", "gap_bin"]))
    save(
        "repeat_threshold",
        summary(
            rep[rep.same_prev].assign(short=rep[rep.same_prev].pair_gap.le(4)),
            ["day_index", "short"],
        ),
    )
    save("tie_audit", audit_ties(d))
    overlaps = []
    for src, dst in [("train", "val"), ("train", "test"), ("val", "test")]:
        for key in IDS:
            a = d[d.split.eq(src)][key]
            b = d[d.split.eq(dst)][key]
            overlaps.append(
                (src, dst, key, len(b), b.isin(a).mean(), pd.Series(b.unique()).isin(a).mean())
            )
    save(
        "overlap",
        pd.DataFrame(
            overlaps, columns=["source", "target", "key", "rows", "share_rows", "share_ids"]
        ),
    )
