"""Recompute context features on sampled complete histories up to the exact scoring minute."""

import numpy as np
import pandas as pd

from open_context import CACHE, DATA, FEATURES, OUT, SPLITS, BLOCKS
from discovery import label_release


def close(got, want):
    return bool(np.isclose(got, want, equal_nan=True, rtol=1e-5, atol=1e-6))


def run():
    cols = [
        "user_id",
        "session_id",
        "request_id",
        "item_id",
        "t",
        "split",
        "block",
        "clicked",
        "req_n",
        "short_repeat",
        "user_past",
        "subcategory",
        "brand",
        "price",
        "pair_past",
    ]
    rows = pd.read_parquet(DATA / "derived_events.parquet", columns=cols)
    rows["row_id"] = pd.concat(
        [pd.read_parquet(DATA / f"{s}.parquet", columns=["row_id"]) for s in SPLITS],
        ignore_index=True,
    ).row_id
    alignment = []
    for identifier in ("user_id", "request_id", "session_id", "item_id"):
        original = pd.concat(
            [
                pd.read_parquet(DATA / f"{s}.parquet", columns=[identifier])[identifier]
                for s in SPLITS
            ],
            ignore_index=True,
        )
        codes, _ = pd.factorize(original, sort=False)
        assert np.array_equal(codes, rows[identifier].to_numpy())
        alignment.append({"field": identifier, "matching_rows": len(rows)})
    pd.DataFrame(alignment).to_csv(OUT / "open_context_row_alignment.csv", index=False)
    release = label_release(rows)
    rows["same_min_pair"] = (
        rows.groupby(["user_id", "item_id", "t"], sort=False).t.transform("size").gt(1)
    )
    raw = pd.read_parquet(FEATURES).set_index("row_id")
    extra = pd.read_parquet(CACHE / "extra.parquet").set_index("row_id")
    records = []
    for fold in ["T3", "V", "TEST"]:
        window = rows[rows.block.eq(fold)]
        probes = pd.concat(
            [
                window.sample(4, random_state=151),
                window.loc[window.short_repeat].sample(6, random_state=153),
                window.loc[window.req_n.gt(1)].sample(6, random_state=155),
            ]
        )
        hist = rows.loc[
            (release < BLOCKS[fold]) & rows.t.lt(BLOCKS[fold]) & rows.clicked.notna()
        ]
        for r in probes.itertuples():
            past = rows.loc[rows.t.lt(r.t)]
            session = past[past.session_id.eq(r.session_id)]
            pair = past[past.user_id.eq(r.user_id) & past.item_id.eq(r.item_id)]
            dev = past[past.user_id.eq(r.user_id)]
            item = past[past.item_id.eq(r.item_id)]
            peer = window[
                window.request_id.eq(r.request_id) & window.row_id.ne(r.row_id)
            ]
            checks = {
                "session_last_min_smallest": session.loc[
                    session.t.eq(session.t.max()), "req_n"
                ].min(),
                "pair_last_min_rows": pair.loc[pair.t.eq(pair.t.max()), "t"].size
                if len(pair)
                else np.nan,
                "device_past_share_same_min_pair": dev.same_min_pair.mean(),
                "item_past_share_quick": item.short_repeat.mean(),
                "peer_average_quick": peer.short_repeat.mean(),
            }
            h = hist.loc[
                hist.item_id.eq(r.item_id)
                & hist.req_n.clip(upper=4).eq(min(r.req_n, 4))
            ]
            checks["context_ctr_item_shape"] = (
                h.clicked.sum() + 24 * hist.clicked.mean()
            ) / (len(h) + 24)
            for name, want in checks.items():
                got = raw.at[r.row_id, name]
                records.append(
                    {"fold": fold, "feature": name, "matches": close(got, want)}
                )
            pers = dev[dev.subcategory.eq(r.subcategory)]
            records.append(
                {
                    "fold": fold,
                    "feature": "profile_subcategory_prior_count",
                    "matches": close(
                        extra.at[r.row_id, "profile_subcategory_prior_count"], len(pers)
                    ),
                }
            )
    report = (
        pd.DataFrame(records)
        .groupby(["fold", "feature"])
        .matches.agg(["sum", "size"])
        .reset_index()
    )
    report.to_csv(OUT / "open_context_audit.csv", index=False)
    assert report["sum"].eq(report["size"]).all(), report[
        report["sum"].ne(report["size"])
    ]
    print(report.to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
