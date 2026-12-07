"""Check the short-repeat cutoff on 19 October and transfer the fitted CTRs to 20 October.

For each candidate cutoff, fit two Bernoulli probabilities (short and long CTR)
using 19 October only. Score the same probabilities on both days. The source note
describes the grid, objective and winner; the two-bin predictor is this local
reconstruction. The baseline uses the single overall repeat CTR of 19 October.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from events import DATA, save


def run(events):
    repeats = events.loc[
        events.same_prev & events.day_index.isin([0, 1]) & events.clicked.notna(),
        ["day_index", "within_gap", "clicked"],
    ]
    first_day = repeats.loc[repeats.day_index.eq(0)]
    fallback_ctr = first_day.clicked.mean()
    records = []
    for threshold in range(1, 31):
        is_short = first_day.within_gap.le(threshold)
        short_ctr = first_day.loc[is_short, "clicked"].mean()
        long_ctr = first_day.loc[~is_short, "clicked"].mean()
        for day_index, group in repeats.groupby("day_index", sort=True):
            short = group.within_gap.le(threshold)
            target = group.clicked.to_numpy()
            scores = np.where(short, short_ctr, long_ctr)
            records.append(
                {
                    "october_day": 19 + int(day_index),
                    "threshold_min": threshold,
                    "short_shows": int(short.sum()),
                    "short_clicks": int(group.loc[short, "clicked"].sum()),
                    "long_shows": int((~short).sum()),
                    "long_clicks": int(group.loc[~short, "clicked"].sum()),
                    "short_prediction": short_ctr,
                    "long_prediction": long_ctr,
                    "log_loss": log_loss(target, scores),
                    "single_rate_loss": log_loss(target, np.full(len(group), fallback_ctr)),
                }
            )
    return save("repeat_cutoff", pd.DataFrame.from_records(records))


if __name__ == "__main__":
    columns = ["day_index", "same_prev", "within_gap", "clicked"]
    run(pd.read_parquet(DATA / "derived_events.parquet", columns=columns))
