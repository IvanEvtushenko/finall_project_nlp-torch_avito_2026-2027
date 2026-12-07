"""Past-only adaptations of Vanya's label rates and traffic-normalised item popularity."""

import numpy as np
import pandas as pd

from discovery import label_release
from events import DATA, SPLITS, save, summary


CUTS = {"T0": 0, "T1": 960, "T2": 1440, "T3": 2400, "V": 2880, "TEST": 3840}
LABEL_GROUPS = {
    "item": ["item_id"],
    "user": ["user_id"],
    "pair": ["user_id", "item_id"],
    "ucat": ["user_id", "category"],
    "brand": ["brand"],
}
RATE_FEATURES = [f"b_{name}_labels_per_hour" for name in LABEL_GROUPS] + ["b_brand_ctr"]
POPULARITY_FEATURES = [
    "item_subcat_recent_share",
    "item_subcat_previous_share",
    "subcat_recent_shows",
    "subcat_previous_shows",
    "item_subcat_pop_lift",
]


def read_impressions():
    fields = [
        "row_id",
        "user_id",
        "session_id",
        "item_id",
        "brand",
        "subcategory",
        "category",
        "day_index",
        "hour",
        "minute",
    ]
    parts = []
    for split in SPLITS:
        cols = fields if split == "test" else fields + ["clicked"]
        frame = pd.read_parquet(
            DATA / f"{split}.parquet", columns=cols, dtype_backend="pyarrow"
        )
        parts.append(frame.assign(split=split))
    rows = pd.concat(parts, ignore_index=True)
    assert rows.row_id.is_unique and rows.row_id.notna().all()
    for col in [
        "user_id",
        "session_id",
        "item_id",
        "brand",
        "subcategory",
        "category",
        "split",
    ]:
        rows[col] = rows[col].astype("category")
    for col in ["user_id", "session_id", "item_id"]:
        assert rows[col].notna().all()
        rows[col] = rows[col].cat.codes
    rows["clicked"] = rows.clicked.to_numpy(dtype=float, na_value=np.nan)
    rows["t"] = (
        1440 * rows.day_index.astype("int32")
        + 60 * rows.hour.astype("int32")
        + rows.minute.astype("int32")
    )
    rows["block"] = pd.cut(
        rows.t, [*CUTS.values(), 4320], right=False, labels=list(CUTS)
    )
    assert rows.block.notna().all()
    return rows


def window_counts(codes, times):
    """Count shows for each key in [t-60,t) and [t-420,t-60), excluding all same-minute rows."""
    times = np.asarray(times, dtype=np.int64)
    stride = int(times.max()) + 1
    base = np.asarray(codes, dtype=np.int64) * stride
    keys = np.sort(base + times)
    positions = [
        np.searchsorted(keys, base + np.maximum(0, times - lag), side="left")
        for lag in (0, 60, 420)
    ]
    return positions[0] - positions[1], positions[1] - positions[2]


def ratio(numerator, denominator):
    return np.divide(
        numerator,
        denominator,
        out=np.full(len(numerator), np.nan),
        where=denominator > 0,
    )


def popularity(rows):
    # A changed subcategory on a listing must not add traffic to its old subcategory.
    assert rows.subcategory.notna().all()
    subcat_codes = rows.subcategory.cat.codes
    item_subcats = rows.groupby(
        ["subcategory", "item_id"], observed=True, sort=False
    ).ngroup()
    item_recent, item_previous = window_counts(item_subcats, rows.t)
    sub_recent, sub_previous = window_counts(subcat_codes, rows.t)
    assert np.all(item_recent <= sub_recent) and np.all(item_previous <= sub_previous)
    expected = ratio(item_previous * sub_recent, sub_previous)
    log_lift = np.log1p(item_recent) - np.log1p(expected)
    out = pd.DataFrame(
        {
            "item_subcat_recent_share": ratio(item_recent, sub_recent),
            "item_subcat_previous_share": ratio(item_previous, sub_previous),
            "subcat_recent_shows": sub_recent,
            "subcat_previous_shows": sub_previous,
            "item_subcat_pop_lift": np.where(sub_recent > 0, log_lift, np.nan),
        },
        dtype="float32",
    )
    valid = (sub_recent > 0) & (sub_previous > 0)
    # The factor-of-two boundaries are fixed before examining either validation block.
    band = np.select(
        [
            ~valid,
            (item_recent == 0) & (item_previous == 0),
            log_lift <= -np.log(2),
            log_lift >= np.log(2),
        ],
        ["no_traffic_reference", "no_item_shows", "half_or_less", "double_or_more"],
        default="middle",
    )
    audit = rows.loc[
        rows.block.isin(["T3", "V", "TEST"]),
        ["block", "hour", "subcategory", "clicked"],
    ].copy()
    audit["band"] = band[audit.index]
    audit["recent_item_shows"] = item_recent[audit.index]
    audit["previous_item_shows"] = item_previous[audit.index]
    tab = summary(audit, ["block", "band"]).merge(
        audit.groupby(["block", "band"], observed=True)[
            ["recent_item_shows", "previous_item_shows"]
        ]
        .mean()
        .reset_index(),
        on=["block", "band"],
        validate="1:1",
    )
    tab["share_of_block"] = tab.rows / tab.groupby(
        "block", observed=True
    ).rows.transform("sum")
    save("research_context_popularity", tab)
    # Common composition of hour x subcategory for the three observed intensity bands.
    # Require at least 10 impressions from each band; report discarded mass explicitly.
    group_names = ["half_or_less", "middle", "double_or_more"]
    labeled = audit[audit.clicked.notna() & audit.band.isin(group_names)]
    adjusted = []
    for block, g in labeled.groupby("block", observed=True):
        strata = (
            g.groupby(["subcategory", "hour", "band"], observed=True)
            .clicked.agg(["size", "mean"])
            .unstack()
        )
        support = strata["size"].reindex(columns=group_names)
        strata = strata.loc[support.ge(10).all(axis=1)]
        weights = strata["size"].sum(axis=1)
        for group in group_names:
            ctr = (
                np.average(strata["mean"][group], weights=weights)
                if len(weights)
                else np.nan
            )
            adjusted.append(
                (
                    block,
                    group,
                    int(strata["size"][group].sum()),
                    len(g),
                    int(weights.sum()),
                    len(weights),
                    ctr,
                )
            )
    save(
        "research_stand_popularity_adjusted",
        pd.DataFrame(
            adjusted,
            columns=[
                "block",
                "band",
                "rows",
                "eligible_rows",
                "common_rows",
                "shared_strata",
                "adjusted_ctr",
            ],
        ),
    )
    return out


def available_label_rates(rows):
    release = label_release(rows)
    out = pd.DataFrame(np.nan, index=rows.index, columns=RATE_FEATURES, dtype="float32")
    audit = []
    for block, cutoff in CUTS.items():
        if not cutoff:
            continue
        target = rows.loc[rows.block.eq(block)]
        past = rows.loc[rows.t.lt(cutoff) & rows.clicked.notna()]
        observed = past.loc[release[past.index] < cutoff]
        assert observed.t.max() < cutoff
        global_ctr = observed.clicked.mean()
        for name, keys in LABEL_GROUPS.items():
            counts = observed.groupby(keys, observed=True).clicked.agg(["size", "sum"])
            matches = target[keys].join(counts, on=keys, validate="m:1")
            valid = matches[keys].notna().all(axis=1)
            n = matches["size"].fillna(0).where(valid)
            out.loc[target.index, f"b_{name}_labels_per_hour"] = (
                n / (cutoff / 60)
            ).to_numpy(dtype="float32")
            if name == "brand":
                # Stand's fixed prior is replaced by the empirically available block prior.
                rate = (matches["sum"].fillna(0) + 50 * global_ctr) / (n + 50)
                out.loc[target.index, "b_brand_ctr"] = rate.to_numpy(dtype="float32")
            audit.append(
                (
                    block,
                    name,
                    len(target),
                    int(valid.sum()),
                    len(past),
                    len(observed),
                    int(n.gt(0).sum()),
                    n.mean(),
                    global_ctr,
                )
            )
    tab = pd.DataFrame(
        audit,
        columns=[
            "block",
            "entity",
            "rows",
            "valid_keys",
            "past_labels",
            "available_labels",
            "rows_with_support",
            "mean_available_labels_per_valid_key_impression",
            "available_global_ctr",
        ],
    )
    save("research_stand_labels", tab)
    return out


def run():
    # Hand check the strict boundary and ties independently of file ordering.
    toy_t = np.array([3, 63, 63, 64, 423, 424, 0, 63])
    toy_id = np.array([0, 0, 0, 0, 0, 0, 1, 1])
    for perm in [np.arange(len(toy_t)), np.array([5, 1, 3, 6, 2, 0, 4, 7])]:
        group, minute = toy_id[perm], toy_t[perm]
        cols = window_counts(group, minute)
        for counts, (far, near) in zip(cols, [(60, 0), (420, 60)]):
            expected = [
                np.sum((group == k) & (minute >= t - far) & (minute < t - near))
                for k, t in zip(group, minute)
            ]
            np.testing.assert_array_equal(counts, expected)
    rows = read_impressions()
    features = pd.concat(
        [rows[["row_id"]], popularity(rows), available_label_rates(rows)], axis=1
    )
    target = DATA / "research_cache" / "stand.parquet"
    target.parent.mkdir(exist_ok=True)
    pending = target.with_suffix(".partial.parquet")
    features.to_parquet(pending, index=False, compression="zstd")
    pending.replace(target)
    print(
        f"{target.name}: {len(features):,} unique rows, {features.shape[1] - 1} features"
    )


if __name__ == "__main__":
    run()
