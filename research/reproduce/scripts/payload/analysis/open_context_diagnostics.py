"""Measure label-free repeat/size echoes on observed populations; conditionally standardize CTR."""

import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from open_context import CACHE, OUT, PROJECTION, GROUPS


def run():
    names = json.loads(GROUPS.read_text())["echo"]
    f = pd.read_parquet(CACHE / "features.parquet", columns=["row_id", *names])
    valid = pd.read_parquet(
        PROJECTION,
        columns=[
            "row_id",
            "clicked",
            "block",
            "category",
            "hour",
            "request_show_count",
            "item_prior_show_count",
        ],
        filters=[("block", "in", ["T3", "V"])],
    )
    d = valid.merge(f, on="row_id", validate="1:1")
    reports = []
    for name in names:
        for fold, part in d.groupby("block", observed=True):
            x = part[name].dropna()
            y = part.clicked.loc[x.index]
            reports.append(
                {
                    "fold": fold,
                    "feature": name,
                    "n": len(x),
                    "coverage": len(x) / len(part),
                    "auc_finite": roc_auc_score(y, x),
                    "fraction_positive": (x > 0).mean(),
                }
            )
    pd.DataFrame(reports).to_csv(OUT / "open_context_echo_audit.csv", index=False)
    tables = []
    for fold, df in d.groupby("block", observed=True):
        df = df.loc[df.item_prior_show_count.ge(20)].copy()
        df["size"] = df.request_show_count.clip(upper=3)
        df["traffic"] = pd.cut(df.item_prior_show_count, [19, 100, 500, 2000, np.inf])
        # Ensure high/low flags refer to the same fixed quantities on T3 and V.
        for feature, cut in [
            ("item_past_share_same_min_pair", 0.025),
            ("item_past_share_quick", 0.025),
            ("item_past_share_single", 0.8),
        ]:
            df["hi"] = df[feature].gt(cut)
            keys = ["size", "category", "hour", "traffic"]
            agg = (
                df.groupby(keys + ["hi"], observed=True)
                .clicked.agg(["size", "sum"])
                .unstack("hi")
            )
            counts = agg["size"].fillna(0)
            keep = counts.min(axis=1).ge(8)
            counts = counts.loc[keep]
            weights = counts.sum(axis=1)
            rates = agg.loc[keep, "sum"] / counts
            for high in [False, True]:
                tables.append(
                    {
                        "fold": fold,
                        "feature": feature,
                        "threshold": cut,
                        "higher": high,
                        "rows": int(counts[high].sum()),
                        "strata": len(weights),
                        "standardized_ctr": np.average(rates[high], weights=weights),
                    }
                )
    pd.DataFrame(tables).to_csv(OUT / "open_context_echo_standardized.csv", index=False)


if __name__ == "__main__":
    run()
