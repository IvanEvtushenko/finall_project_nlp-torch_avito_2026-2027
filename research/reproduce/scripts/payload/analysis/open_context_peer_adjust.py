"""Small T3-only search for request-level score adjustment using *other* current candidates.

With a single observed candidate the score stays unchanged. Require two positive half-fold
diagnostics and retain the maximizing coefficient only among those that pass on both halves.
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from open_context import CACHE, DATA, OUT, SPLITS


def metadata():
    ids = pd.concat(
        [
            pd.read_parquet(DATA / f"{split}.parquet", columns=["row_id"])
            for split in SPLITS
        ],
        ignore_index=True,
    )
    observed = pd.read_parquet(
        DATA / "derived_events.parquet", columns=["request_id", "t", "clicked", "block"]
    )
    return pd.concat([ids, observed], axis=1).set_index("row_id")


def components(scores, raw):
    d = raw.reindex(scores.index)
    assert d.request_id.notna().all()
    base = logit(np.clip(scores, 1e-8, 1 - 1e-8))
    by = base.groupby(d.request_id, sort=False)
    n = by.transform("size") - 1
    # Remove the current item; the fixed 10% anchor is close to the global training CTR.
    peer = ((by.transform("sum") - base) / n.replace(0, np.nan) - logit(0.10)).fillna(0)
    return d, base, peer


def older(fold):
    ids = pd.read_parquet(
        DATA / "research_cache" / f"held_{fold}.parquet", columns=["row_id"]
    ).row_id
    probabilities = []
    for seed in [42, 91]:
        with np.load(
            DATA / "research_cache" / f"pred_{fold}_{seed}_full67.npz"
        ) as data:
            probabilities.append(data["prediction"])
    return pd.Series(np.mean(probabilities, axis=0), index=ids)


def run(legacy):
    raw = metadata()
    catalog = CACHE / "nominees.json"
    if legacy:
        fetch = older
        label = "legacy"
    else:
        entries = json.loads(catalog.read_text())
        model = entries[0]

        def fetch(fold):
            return (
                pd.read_parquet(DATA.parent / model[fold])
                .set_index("row_id")
                .prediction
            )

        label = "selected"
    meta, base, peer = components(fetch("T3"), raw)
    halves = {
        "T3": np.ones(len(meta), dtype=bool),
        "T3_first_half": meta.t.lt(2640),
        "T3_second_half": meta.t.ge(2640),
    }
    grid = []
    for alpha in [-0.5, -0.25, -0.10, 0, 0.10, 0.25, 0.5]:
        pred = base + alpha * peer
        for period, index in halves.items():
            value = roc_auc_score(meta.clicked[index], pred[index])
            grid.append(
                {"recipe": label, "alpha": alpha, "period": period, "auc": value}
            )
    tab = pd.DataFrame(grid)
    pivot = tab.pivot(index="alpha", columns="period", values="auc")
    gain = pivot - pivot.loc[0]
    eligible = (gain.T3_first_half.gt(0) & gain.T3_second_half.gt(0)) | (
        gain.index == 0
    )
    alpha = gain.loc[eligible, "T3"].idxmax()
    summary = []
    for fold in ["T3", "V"] if legacy else ["T3", "V", "TEST"]:
        meta, base, peer = components(fetch(fold), raw)
        adjusted = expit(base + alpha * peer).rename("prediction")
        if fold != "TEST":
            baseline = roc_auc_score(meta.clicked, base)
            auc = roc_auc_score(meta.clicked, adjusted)
            summary.append(
                {
                    "recipe": label,
                    "fold": fold,
                    "alpha": alpha,
                    "auc": auc,
                    "ref_auc": baseline,
                    "delta": auc - baseline,
                }
            )
        if not legacy and alpha:
            dest = CACHE / f"{fold}_context_peers_adjusted.parquet"
            adjusted.reset_index().to_parquet(dest, index=False)
            if fold == "T3":
                proposed = {"name": "context_peer_adjustment", "family": "context"}
            proposed[fold] = str(dest.relative_to(DATA.parent))
    tab.to_csv(OUT / f"open_context_peer_grid_{label}.csv", index=False)
    pd.DataFrame(summary).to_csv(
        OUT / f"open_context_peer_adjustment_{label}.csv", index=False
    )
    if not legacy and alpha:
        catalog.write_text(json.dumps([model, proposed], indent=2))
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", action="store_true")
    run(parser.parse_args().legacy)
