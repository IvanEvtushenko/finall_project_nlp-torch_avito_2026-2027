"""Pairwise logistic AUC surrogate on discrete CTA fields and GBDT leaf paths.

The sampled unit is a clicked display and a non-clicked display. Some runs replace
one in four global pairs with comparisons from the same category and hour.
"""

import gc
import json
import numpy as np
import pandas as pd
from numba import njit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
from threadpoolctl import threadpool_limits

from open_sparse import OUT, ROOT, CACHE, SEED, pack, logits
from open_sparse_leaves import TREE_COUNT, all_shows, leaf_cache, sparse_stable


@njit(cache=True)
def pair_epoch(x, pos, neg, offset, w, z, h, alpha, l2):
    for k in range(len(pos)):
        pi, ni = pos[k], neg[k]
        ip = x[pi]
        ix = x[ni]
        diff = offset[pi] - offset[ni]
        for j in range(len(ip)):
            if ip[j] != ix[j]:
                diff += w[ip[j]] - w[ix[j]]
        g = -1.0 / (1.0 + np.exp(max(-28.0, min(28.0, diff))))
        for j in range(len(ip)):
            u, v = ip[j], ix[j]
            if u == v:
                continue
            u0, v0 = h[u], h[v]
            h[u] += g * g
            h[v] += g * g
            z[u] += g - (np.sqrt(h[u]) - np.sqrt(u0)) * w[u] / alpha
            z[v] -= g + (np.sqrt(h[v]) - np.sqrt(v0)) * w[v] / alpha
            w[u] = -z[u] / ((1.0 + np.sqrt(h[u])) / alpha + l2)
            w[v] = -z[v] / ((1.0 + np.sqrt(h[v])) / alpha + l2)


def sample_pairs(y, groups, within_frac, epoch):
    rng = np.random.default_rng(SEED + epoch)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    count = len(y)
    p = rng.choice(pos, size=count)
    q = rng.choice(neg, size=count)
    hard = rng.uniform(size=count) < within_frac
    for g in np.unique(groups):
        mask = hard & (groups[p] == g)
        if mask.any():
            candidates = neg[groups[neg] == g]
            if len(candidates):
                q[mask] = rng.choice(candidates, mask.sum())
    return p, q


def run():
    frame = all_shows()
    leaves, raw = leaf_cache(frame)
    selected = {}
    results = []
    for fold in ["T3", "V", "TEST"]:
        for name in ["pair_sparse", "pair_leaf"]:
            leaf = name == "pair_leaf"
            blocks = ["T2"] if leaf else ["T1", "T2"]
            blocks = blocks + {"T3": [], "V": ["T3"], "TEST": ["T3", "V"]}[fold]
            train = np.flatnonzero(frame.block.isin(blocks))
            hold = np.flatnonzero(frame.block.eq(fold))
            if fold != "TEST":
                official = pd.read_parquet(
                    CACHE / f"held_{fold}.parquet", columns=["row_id"]
                ).row_id
                match = pd.Index(frame.row_id.iloc[hold]).get_indexer(official)
                assert np.all(match >= 0)
                hold = hold[match]
            indices = np.r_[train, hold]
            n = len(train)
            rows = frame.iloc[indices]
            y = rows.clicked.to_numpy(np.float32)
            fields = sparse_stable(rows, n)
            if leaf:
                fields.update(
                    {f"leaf_{j}": leaves[indices, j] for j in range(TREE_COUNT)}
                )
            x, dim = pack([fields])
            del fields
            groups, _ = pd.factorize(
                pd.MultiIndex.from_frame(rows.iloc[:n][["category", "hour"]])
            )
            if fold == "T3":
                recipes = [
                    (a, b, f, e)
                    for a, b in [(0.008, 150.0), (0.035, 30.0)]
                    for f in [0.0, 0.25]
                    for e in [1, 3]
                ]
            else:
                r = selected[name]
                recipes = [(r["alpha"], r["l2"], r["hard_frac"], r["epoch"])]
            trials = {}
            for a, penalty, hard, e in recipes:
                trials.setdefault((a, penalty, hard), []).append(e)
            for (a, penalty, hard), epochs in trials.items():
                w = np.zeros(dim, np.float32)
                z = np.zeros_like(w)
                h = np.zeros_like(w)
                offsets = raw[indices].copy() if leaf else np.zeros(len(x), np.float32)
                for epoch in range(1, max(epochs) + 1):
                    pos, neg = sample_pairs(y[:n], groups, hard, epoch)
                    pair_epoch(x, pos, neg, offsets, w, z, h, a, penalty)
                    if epoch not in epochs:
                        continue
                    logit = logits(x, w, np.zeros((dim, 0), np.float32)) + offsets
                    calibration = LogisticRegression(C=100, solver="lbfgs").fit(
                        logit[:n, None], y[:n]
                    )
                    assert calibration.coef_[0, 0] > 0
                    pred = calibration.predict_proba(logit[n:, None])[:, 1]
                    auc = None if fold == "TEST" else roc_auc_score(y[n:], pred)
                    ll = None if fold == "TEST" else log_loss(y[n:], pred)
                    rec = dict(
                        fold=fold,
                        family=name,
                        alpha=a,
                        l2=penalty,
                        hard_frac=hard,
                        epoch=epoch,
                        auc=auc,
                        logloss=ll,
                    )
                    results.append(rec)
                    if (
                        fold != "T3"
                        or name not in selected
                        or auc > selected[name]["auc"]
                    ):
                        if fold == "T3":
                            selected[name] = rec
                        pd.DataFrame(
                            {
                                "row_id": rows.row_id.iloc[n:].to_numpy(),
                                "probability": pred.astype(np.float32),
                            }
                        ).to_parquet(OUT / f"{name}_{fold}.parquet", index=False)
                    print(rec, flush=True)
            del x, rows
            gc.collect()
        pd.DataFrame(results).to_csv(
            ROOT / "results/open_sparse_pairwise.csv", index=False
        )
        if fold == "T3":
            (OUT / "pair_selection.json").write_text(json.dumps(selected, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
