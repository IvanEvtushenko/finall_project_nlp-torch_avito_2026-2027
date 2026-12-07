"""Retrospective matched diagnostic. Pair membership and labels never enter a model."""

import pandas as pd
from events import DATA, save


def run(d):
    result = []
    contrast = []
    for split in ["train", "val"]:
        part = d.loc[d.split.eq(split)].copy()
        grouped = part.groupby(["user_id", "item_id"], sort=False)
        valid = grouped.t.transform("size").eq(2) & grouped.t.transform("min").eq(
            grouped.t.transform("max")
        )
        two = part.loc[valid].copy()
        counts = two.groupby(["user_id", "item_id"]).clicked.transform("sum")
        mixed = two[counts.eq(1)]
        keys = ["user_id", "item_id"]
        positive = mixed[mixed.clicked.eq(1)].set_index(keys)
        negative = mixed[mixed.clicked.eq(0)].set_index(keys).reindex(positive.index)
        assert positive.index.is_unique and negative.index.is_unique and negative.t.notna().all()
        same_request_size = positive.req_n.eq(negative.req_n)
        # Compare *available values* rather than pos/neg row order.
        same_context = positive.session_id.eq(negative.session_id) & same_request_size
        prefer_smaller = positive.req_n.lt(negative.req_n).astype(float) + 0.5 * same_request_size
        result.append(
            [
                split,
                len(two) // 2,
                len(positive),
                len(positive) / (len(two) // 2),
                positive.request_id.ne(negative.request_id).mean(),
                positive.session_id.eq(negative.session_id).mean(),
                same_request_size.mean(),
                same_context.mean(),
                prefer_smaller.mean(),
                prefer_smaller[~same_request_size].mean(),
                1 - 0.5 * same_request_size.mean(),
            ]
        )
        for name, mask in {
            "smaller": positive.req_n.lt(negative.req_n),
            "equal": same_request_size,
            "larger": positive.req_n.gt(negative.req_n),
        }.items():
            contrast.append([split, name, int(mask.sum())])
    save(
        "matched_pairs",
        pd.DataFrame(
            result,
            columns=[
                "split",
                "two_row_same_minute_pairs",
                "mixed_pairs",
                "share_one_click",
                "different_request",
                "same_session",
                "same_request_size",
                "same_session_and_size",
                "smaller_size_concordance",
                "smaller_size_different_only",
                "size_oracle_upper_bound",
            ],
        ),
    )
    save(
        "matched_request_sizes",
        pd.DataFrame(contrast, columns=["split", "clicked_request_size", "pairs"]),
    )


if __name__ == "__main__":
    run(pd.read_parquet(DATA / "derived_events.parquet"))
