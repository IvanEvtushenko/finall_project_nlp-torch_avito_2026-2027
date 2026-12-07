"""Measure which past outcomes are available at each prediction boundary."""

import pandas as pd

from discovery import label_release
from events import DATA, save, summary


def run(events):
    released = pd.Series(label_release(events), index=events.index)
    blocks = {"T1": 960, "T2": 1440, "T3": 2400, "V": 2880, "TEST": 3840}
    parts = []
    for target, cutoff in blocks.items():
        past = events[(events.t < cutoff) & events.clicked.notna()].copy()
        past["label_available"] = released.loc[past.index] < cutoff
        counts = summary(past, ["label_available"])
        counts["past_share"] = counts.rows / len(past)
        counts["target_block"] = target
        parts.append(counts)
    save("label_coverage", pd.concat(parts, ignore_index=True))


if __name__ == "__main__":
    columns = ["t", "split", "session_id", "user_id", "clicked"]
    run(pd.read_parquet(DATA / "derived_events.parquet", columns=columns))
