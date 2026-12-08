"""Field-aware factorization of user, item, content, time and behavior.

Five groups share their own latent projection into each other group. The raw
device ID is encoded categorically when seen on at least four training shows.
The test toggles warm-up T0 rows and regularization, selected on T3 alone.
"""

import gc
import json
from time import perf_counter

from numba import njit
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score, log_loss
from threadpoolctl import threadpool_limits

from open_sparse import OUT, ROOT, CACHE, pack, vocab
from open_sparse_leaves import all_shows, sparse_stable


def groups_for(names):
    content = {
        "subcategory",
        "brand",
        "category",
        "color",
        "size",
        "product_kind",
        "condition",
        "product_type",
        "delivery_available",
        "seller_is_pro",
        "has_image",
        "price",
        "seller_rating",
        "seller_reviews",
        "image_count",
        "hist_price_log_ratio",
        "text_view_mean",
        "image_view_mean",
    }
    return np.array(
        [4]
        + [
            0
            if k == "device_id"
            else 1
            if k == "item_id"
            else 2
            if k in content
            else 3
            if k.startswith(("prev_", "pair_", "session_", "request_", "peer_"))
            or "minutes" in k
            else 4
            for k in names
        ],
        dtype="int8",
    )


@njit(cache=True)
def score_fields(ids, gids, w, embed, sums):
    sums[:, :, :] = 0.0
    prob = 0.0
    for i, token in enumerate(ids):
        gi = gids[i]
        prob += w[token]
        for gj in range(sums.shape[1]):
            if gi == gj:
                continue
            for k in range(sums.shape[2]):
                sums[gi, gj, k] += embed[token, gj, k]
    for gi in range(sums.shape[0]):
        for gj in range(gi):
            for k in range(sums.shape[2]):
                prob += sums[gi, gj, k] * sums[gj, gi, k]
    return prob


@njit(cache=True)
def step(x, y, order, gids, w, embed, acc, embacc, alpha, l2):
    sums = np.zeros((5, 5, embed.shape[-1]), np.float32)
    for i in order:
        ids = x[i]
        logit = score_fields(ids, gids, w, embed, sums)
        err = 1 / (1 + np.exp(-max(-28.0, min(28.0, logit)))) - y[i]
        for j, tok in enumerate(ids):
            gi = gids[j]
            g = err + l2 * w[tok]
            acc[tok] += g * g
            w[tok] -= alpha * g / np.sqrt(acc[tok])
            for gj in range(5):
                if gi == gj:
                    continue
                for k in range(embed.shape[-1]):
                    g = err * sums[gj, gi, k] + l2 * embed[tok, gj, k]
                    embacc[tok, gj, k] += g * g
                    embed[tok, gj, k] -= alpha * g / np.sqrt(embacc[tok, gj, k])


@njit(cache=True)
def ffm_logits(x, gids, w, embed):
    out = np.empty(len(x), dtype=np.float64)
    sums = np.zeros((5, 5, embed.shape[-1]), np.float32)
    for i in range(len(x)):
        out[i] = score_fields(x[i], gids, w, embed, sums)
    return out


def run():
    frame = all_shows()
    raw = pd.concat(
        [
            pd.read_parquet(
                ROOT / f"data/{split}.parquet", columns=["row_id", "user_id"]
            )
            for split in ["train", "val", "test"]
        ],
        ignore_index=True,
    ).set_index("row_id")
    frame["raw_device"] = raw.loc[frame.row_id].user_id.to_numpy()
    del raw
    chosen = None
    results = []
    for fold in ["T3", "V", "TEST"]:
        setup = [
            (warm, a, l2, [1, 3])
            for warm in [False, True]
            for a, l2 in [(0.012, 0.008), (0.025, 0.025)]
        ]
        if fold != "T3":
            setup = [(chosen["warm"], chosen["alpha"], chosen["l2"], [chosen["epoch"]])]
        for warm in sorted(set(t[0] for t in setup)):
            train_blocks = (
                (["T0"] if warm else [])
                + ["T1", "T2"]
                + {"T3": [], "V": ["T3"], "TEST": ["T3", "V"]}[fold]
            )
            train = np.flatnonzero(frame.block.isin(train_blocks))
            hold = np.flatnonzero(frame.block.eq(fold))
            if fold != "TEST":
                official = pd.read_parquet(
                    CACHE / f"held_{fold}.parquet", columns=["row_id"]
                ).row_id
                idx = pd.Index(frame.row_id.iloc[hold]).get_indexer(official)
                assert np.all(idx >= 0)
                hold = hold[idx]
            order = np.r_[train, hold]
            part = frame.iloc[order]
            n = len(train)
            fields = sparse_stable(part, n)
            fields["device_id"] = vocab(part.raw_device, n, 4)
            names = list(fields)
            gids = groups_for(names)
            x, dim = pack([fields])
            del fields
            y = part.clicked.to_numpy(np.float32)
            for _, a, l2, epochs in [t for t in setup if t[0] == warm]:
                w = np.zeros(dim, np.float32)
                acc = np.ones(dim, np.float32)
                emb = (
                    np.random.default_rng(42)
                    .normal(0, 0.01, (dim, 5, 3))
                    .astype(np.float32)
                )
                embacc = np.ones_like(emb)
                start = perf_counter()
                for epoch in range(1, max(epochs) + 1):
                    perm = np.random.default_rng(32 + epoch).permutation(n)
                    step(x, y, perm, gids, w, emb, acc, embacc, a, l2)
                    if epoch not in epochs:
                        continue
                    q = expit(ffm_logits(x[n:], gids, w, emb))
                    rec = dict(
                        fold=fold,
                        family="ffm",
                        warm=warm,
                        alpha=a,
                        l2=l2,
                        epoch=epoch,
                        auc=None if fold == "TEST" else roc_auc_score(y[n:], q),
                        logloss=None if fold == "TEST" else log_loss(y[n:], q),
                        columns=len(names),
                        vocab=dim,
                        seconds=perf_counter() - start,
                    )
                    results.append(rec)
                    if fold != "T3" or chosen is None or rec["auc"] > chosen["auc"]:
                        if fold == "T3":
                            chosen = rec
                        pred = pd.DataFrame(
                            {
                                "row_id": part.row_id.iloc[n:].to_numpy(),
                                "probability": q.astype(np.float32),
                            }
                        )
                        pred.to_parquet(OUT / f"ffm_{fold}.parquet", index=False)
                    print(rec, flush=True)
            del x, part
            gc.collect()
        pd.DataFrame(results).to_csv(ROOT / "results/open_sparse_ffm.csv", index=False)
        if fold == "T3":
            (OUT / "ffm_selection.json").write_text(json.dumps(chosen, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
