"""Reproduce the past-label visibility contrast between the stand and team features."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

from discovery import label_release


ROOT = Path(__file__).resolve().parents[1]
WINDOWS = {"T1": (960, 1440), "T2": (1440, 2400), "T3": (2400, 2880), "V": (2880, 3840)}
WEIGHTS = {"item": 20, "user": 5, "user_item": 2, "user_category": 5}


def read_events(encode_item=True):
    parts = []
    for split in ("train", "val", "test"):
        columns = [
            "row_id",
            "user_id",
            "session_id",
            "item_id",
            "category",
            "day_index",
            "hour",
            "minute",
        ]
        if split != "test":
            columns.append("clicked")
        table = pq.read_table(ROOT / "data" / f"{split}.parquet", columns=columns)
        frame = table.to_pandas(types_mapper=pd.ArrowDtype)
        frame["t"] = (
            frame.day_index.astype("int32") * 1440
            + frame.hour.astype("int32") * 60
            + frame.minute
        )
        frame["split"] = split
        parts.append(frame.drop(columns=["minute", "hour", "day_index"]))
    data = pd.concat(parts, ignore_index=True)
    if not data.row_id.is_unique:
        raise ValueError("Nonunique row_id")
    for name in (("item_id",) if encode_item else ()) + (
        "user_id",
        "session_id",
        "category",
    ):
        data[name] = pd.factorize(data[name], sort=False)[0].astype("int32")
    return data


def categorical_keys(data):
    user = data.user_id.to_numpy(dtype="int64")
    item = data.item_id.to_numpy(dtype="int64")
    category = data.category.to_numpy(dtype="int64")
    return {
        "item": item,
        "user": user,
        "user_item": pd.factorize(user * (item.max() + 1) + item, sort=False)[0],
        "user_category": user * (category.max() + 1) + category,
    }


def audit():
    data = read_events()
    t = data.t.to_numpy()
    y = data.clicked.to_numpy(dtype=float, na_value=np.nan)
    session_end = data.groupby("session_id").t.transform("max").to_numpy()
    released = np.asarray(label_release(data))
    keys = categorical_keys(data)
    result = []
    for fold, (start, end) in WINDOWS.items():
        validation = (t >= start) & (t < end)
        past = (t < start) & np.isfinite(y)
        crossing = past & (session_end >= start)
        fields = ["row_id"] + [f"{name}_prior_ctr" for name in WEIGHTS]
        cached = (
            pd.read_parquet(
                ROOT / "data" / "research_cache" / "full67.parquet",
                columns=fields,
                filters=[("block", "==", fold)],
            )
            .set_index("row_id")
            .reindex(data.loc[validation, "row_id"])
        )
        if cached.isna().any().any():
            raise ValueError(f"{fold} reference has missing rows or scores")
        for rule, usable in {
            "next_session": past & (released < start),
            "all_past": past,
        }.items():
            prior = y[usable].mean()
            for name, ids in keys.items():
                support = np.bincount(ids[usable], minlength=int(ids.max()) + 1)[
                    ids[validation]
                ]
                clicks = np.bincount(
                    ids[usable], weights=y[usable], minlength=int(ids.max()) + 1
                )[ids[validation]]
                score = (clicks + WEIGHTS[name] * prior) / (support + WEIGHTS[name])
                reference = cached[f"{name}_prior_ctr"].to_numpy()
                if rule == "next_session":
                    np.testing.assert_allclose(score, reference, rtol=2e-6, atol=1e-7)
                result.append(
                    {
                        "fold": fold,
                        "rule": rule,
                        "feature": name,
                        "held_rows": validation.sum(),
                        "past_rows": past.sum(),
                        "past_used": usable.sum(),
                        "past_used_ctr": prior,
                        "past_rows_in_crossing_sessions": crossing.sum(),
                        "crossing_sessions": data.loc[crossing, "session_id"].nunique(),
                        "held_supported_rows": (support > 0).sum(),
                        "auc_as_single_score": roc_auc_score(y[validation], score),
                    }
                )
    pd.DataFrame(result).to_csv(
        ROOT / "results" / "open_visibility_audit.csv", index=False
    )


if __name__ == "__main__":
    audit()
