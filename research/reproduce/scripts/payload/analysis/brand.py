"""Time-block replay of ordinary and decayed brand/category CTR on identical rows."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from events import DATA, save
from discovery import label_release, compare


def run(d):
    release = label_release(d)
    d = d.copy()
    d["brand"] = d.brand.astype("string").str.strip().replace("", pd.NA)
    scores = []
    for block, cut in [("T3", 2400), ("V", 2880)]:
        past = d[(release < cut) & d.clicked.notna() & (d.t < cut)].copy()
        target = d[d.block.eq(block) & d.brand.notna()].copy()
        prior = past.clicked.mean()
        past["weight"] = np.exp2(-(cut - past.t) / 360)
        past["weighted_click"] = past.weight * past.clicked
        keys = ["brand", "category"]
        stats = (
            past.groupby(keys, observed=True)
            .agg(
                n=("t", "size"),
                clicks=("clicked", "sum"),
                mass=("weight", "sum"),
                events=("weighted_click", "sum"),
                items=("item_id", "nunique"),
            )
            .reset_index()
        )
        z = target.merge(stats, on=keys, how="left", validate="m:1")
        z["plain"] = (20 * prior + z.clicks.fillna(0)) / (20 + z.n.fillna(0))
        z["decay"] = (20 * prior + z.events.fillna(0)) / (20 + z.mass.fillna(0))
        for seg, mask in {
            "all_brand_present": np.ones(len(z), bool),
            "0–2": z["items"].fillna(0).le(2),
            "3+": z["items"].gt(2),
        }.items():
            g = z[mask]
            y = g.clicked.to_numpy().astype(int)
            delta, lo, hi = compare(y, g.plain.to_numpy(), g.decay.to_numpy(), g.user_id.to_numpy())
            scores.append(
                [
                    block,
                    seg,
                    len(g),
                    roc_auc_score(y, g.plain),
                    roc_auc_score(y, g.decay),
                    delta,
                    lo,
                    hi,
                ]
            )
    save(
        "brand_recency",
        pd.DataFrame(
            scores,
            columns=[
                "block",
                "segment",
                "rows",
                "plain_auc",
                "decay_auc",
                "delta",
                "ci_low",
                "ci_high",
            ],
        ),
    )


if __name__ == "__main__":
    run(pd.read_parquet(DATA / "derived_events.parquet"))
