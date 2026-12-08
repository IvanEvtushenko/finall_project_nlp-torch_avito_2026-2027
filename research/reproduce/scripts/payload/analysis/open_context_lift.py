"""Fit a smoothed conditional click-rate correction and test it against the fixed echo CatBoost."""

import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from open_context import CACHE, DATA, OUT, PROJECTION


def build():
    fields = [
        "row_id",
        "block",
        "time_minute",
        "clicked",
        "category",
        "request_show_count",
        "item_prior_show_count",
        "user_item_minutes_since_last_show",
    ]
    frames = [
        pd.read_parquet(path, columns=fields)
        for path in [PROJECTION, DATA / "research_cache/open_projection/TEST.parquet"]
    ]
    source = pd.concat(frames, ignore_index=True)
    col = "item_past_share_quick"
    echo = pd.read_parquet(CACHE / "features.parquet", columns=["row_id", col])
    d = source.merge(echo, on="row_id", how="left", validate="1:1")
    d["shape"] = np.minimum(d.request_show_count, 3)
    d["traffic"] = np.searchsorted([0, 9, 49, 249, 999], d.item_prior_show_count)
    gap = d.user_item_minutes_since_last_show
    d["return"] = np.select([gap.between(1, 4), gap.ge(5)], [1, 2], default=0)
    d["echo_bin"] = np.searchsorted(
        [0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4], d[col].fillna(-1)
    )
    d.loc[d[col].isna(), "echo_bin"] = -1
    return d


def cell_lift(train, held, keys):
    prior = train.clicked.mean()
    table = train.groupby(keys, observed=True).clicked.agg(["sum", "count"])
    table["reference"] = (table["sum"] + 30 * prior) / (table["count"] + 30)
    fine = train.groupby([*keys, "echo_bin"], observed=True).clicked.agg(
        ["sum", "count"]
    )
    fine = fine.join(table.reference, on=keys)
    rate = (fine["sum"] + 80 * fine.reference) / (fine["count"] + 80)
    fine["correction"] = logit(rate) - logit(fine.reference)
    return (
        held.join(fine.correction, on=[*keys, "echo_bin"])
        .correction.fillna(0)
        .to_numpy()
    )


def run(include_test=True):
    d = build()
    splits = {
        "T3": ["T1", "T2"],
        "V": ["T1", "T2", "T3"],
        "TEST": ["T1", "T2", "T3", "V"],
    }
    results = []
    proposed = {"name": "context_echo_lift", "family": "context"}
    alpha = 0.0
    for fold, blocks in splits.items():
        train = d.loc[d.block.isin(blocks)]
        if fold == "TEST" and (alpha == 0 or not include_test):
            break
        scores = []
        for seed in [42, 91]:
            f = pd.read_parquet(CACHE / f"{fold}_echo_d9_t157_s{seed}.parquet")
            scores.append(f.set_index("row_id").prediction)
        base = (scores[0] + scores[1]) / 2
        held = d.loc[d.block.eq(fold)].set_index("row_id").loc[base.index]
        assert held.time_minute.min() > train.time_minute.max()
        offset = cell_lift(train, held, ["category", "shape", "traffic", "return"])
        baseline = logit(base.to_numpy())
        if fold == "T3":
            early = held.time_minute < 2640
            gains = []
            for value in [0, 0.05, 0.10, 0.20, 0.40, 0.80]:
                pred = baseline + value * offset
                entry = {"alpha": value}
                for label, ix in {
                    "all": np.ones(len(held), bool),
                    "early": early,
                    "late": ~early,
                }.items():
                    entry[label] = roc_auc_score(
                        held.clicked[ix], pred[ix]
                    ) - roc_auc_score(held.clicked[ix], baseline[ix])
                gains.append(entry)
            grid = pd.DataFrame(gains)
            grid.to_csv(OUT / "open_context_lift_grid.csv", index=False)
            safe = grid[(grid.early >= 0) & (grid.late >= 0)]
            alpha = safe.nlargest(1, "all").alpha.iloc[0]
        pred = expit(baseline + alpha * offset)
        if alpha:
            dest = CACHE / f"{fold}_echo_lift.parquet"
            pd.DataFrame({"row_id": held.index, "prediction": pred}).to_parquet(
                dest, index=False
            )
            proposed[fold] = str(dest.relative_to(DATA.parent))
        if fold != "TEST":
            auc = roc_auc_score(held.clicked, pred)
            results.append(
                {
                    "fold": fold,
                    "alpha": alpha,
                    "auc": auc,
                    "gain": auc - roc_auc_score(held.clicked, baseline),
                }
            )
            pd.DataFrame(results).to_csv(OUT / "open_context_lift_auc.csv", index=False)
        print(fold, alpha, results[-1], flush=True)
    if "TEST" in proposed:
        catalog = CACHE / "nominees.json"
        entries = json.loads(catalog.read_text())
        entries = [e for e in entries if e["name"] != proposed["name"]]
        catalog.write_text(json.dumps([*entries, proposed], indent=2))


if __name__ == "__main__":
    run()
