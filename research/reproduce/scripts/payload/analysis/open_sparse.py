"""Sparse CTR baselines: train-only binning, regularized logistic FTRL and a factorization machine.

Run from the project root: .venv/bin/python analysis/open_sparse.py
Each candidate is tuned on T3. Only the T3 winner of each family is refitted for V.
"""

import argparse
import gc
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from numba import njit
from scipy.special import expit
from sklearn.metrics import log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/research_cache"
OUT = CACHE / "open_sparse"
SCORES = ROOT / "results/open_sparse_runs.csv"
SEED = 42
RNG_ORDER = (812, 149, 774, 811, 6, 31)
CATS = [
    "item_id",
    "subcategory",
    "brand",
    "category",
    "color",
    "size",
    "shoe_size",
    "material",
    "materials",
    "condition",
    "condition_clothing",
    "condition_furniture",
    "audience",
    "availability",
    "season",
    "product_type",
    "product_kind",
    "clothing_kind",
    "listing_kind",
    "sale_kind",
    "shoe_kind_women",
    "shoe_kind_men",
    "bag_kind",
    "lighting_kind",
]
EXTRA = {
    "context": [
        "prev_rows",
        "prev_requests",
        "prev_category_share",
        "prev_pair_seen",
        "peer_repeat_share",
        "hist_price_n",
        "hist_price_log_ratio",
    ],
    "profiles": [
        "text_view_mean",
        "image_view_mean",
        "text_unique_n",
        "image_unique_n",
    ],
    "stand": ["b_item_labels_per_hour", "b_brand_ctr"],
}
COUNT_CUTS = (0, 1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 40, 80, 160, 320, 640, 1280, 2560)
TIME_CUTS = (0, 1, 2, 3, 4, 5, 8, 12, 16, 24, 40, 60, 120, 240, 480, 720, 1440)
CTR_CUTS = (
    0.001,
    0.01,
    0.02,
    0.03,
    0.04,
    0.05,
    0.06,
    0.07,
    0.08,
    0.09,
    0.10,
    0.11,
    0.12,
    0.13,
    0.15,
    0.175,
    0.20,
    0.25,
    0.30,
    0.40,
    0.50,
    0.65,
    0.80,
    0.90,
)


def read_rows(fold):
    full = pd.read_parquet(CACHE / "full67.parquet")
    if fold == "TEST":
        hold_path = CACHE / "open_projection" / "TEST.parquet"
        if not hold_path.exists():
            raise FileNotFoundError(f"{hold_path} needed for test inference")
        final = pd.read_parquet(hold_path)
        full = pd.concat([full, final], ignore_index=True)
    train_blocks = {
        "T3": ["T1", "T2"],
        "V": ["T1", "T2", "T3"],
        "TEST": ["T1", "T2", "T3", "V"],
    }[fold]
    train = full[full.block.isin(train_blocks)]
    hold = full[full.block.eq(fold)]
    # For evaluation, use the canonical row order, including ties within minutes.
    if fold != "TEST":
        ids = pd.read_parquet(CACHE / f"held_{fold}.parquet", columns=["row_id"]).row_id
        hold = hold.set_index("row_id").loc[ids].reset_index()
    result = pd.concat([train, hold], ignore_index=True)
    assert result.row_id.is_unique
    assert train.time_minute.max() < hold.time_minute.min()
    del full, hold, train
    for table, names in EXTRA.items():
        frame = pd.read_parquet(CACHE / f"{table}.parquet", columns=["row_id", *names])
        idx = pd.Index(frame.row_id).get_indexer(result.row_id)
        assert np.all(idx >= 0)
        for col in names:
            result[col] = frame[col].to_numpy()[idx]
    return result, sum(result.block.isin(train_blocks))


def bins(values, cuts):
    x = values.to_numpy(dtype=np.float32, na_value=np.nan)
    z = np.searchsorted(np.asarray(cuts, dtype=np.float32), x, side="left") + 1
    z[~np.isfinite(x)] = 0
    return z.astype(np.int32)


def vocab(values, n, min_frequency):
    """Late or infrequent values get field-specific OOV, learned only on train."""
    train_counts = pd.Series(values[:n]).value_counts()
    known = pd.Index(train_counts.index[train_counts >= min_frequency])
    return known.get_indexer(values).astype(np.int32) + 1


def make_fields(frame, n):
    fields = {}
    for c in CATS:
        fields[c] = vocab(frame[c], n, 3 if c == "item_id" else 2)
    numbers = [
        c
        for c in frame
        if c not in CATS
        and c not in ["row_id", "clicked", "time_minute", "block", "user_code"]
    ]
    for c in numbers:
        col = frame[c]
        if c.endswith("_ctr"):
            cuts = CTR_CUTS
        elif "minutes" in c:
            cuts = TIME_CUTS
        elif c == "hour":
            cuts = range(24)
        elif c in [
            "delivery_available",
            "has_image",
            "seller_is_pro",
            "prev_pair_seen",
            "user_item_recent_repeat_same_session",
        ]:
            cuts = [0, 1]
        elif any(t in c for t in ["count", "shows", "age_minutes"]) or c in [
            "prev_rows",
            "prev_requests",
            "hist_price_n",
            "text_unique_n",
            "image_unique_n",
        ]:
            cuts = COUNT_CUTS
        elif c == "seller_reviews":
            cuts = COUNT_CUTS
        else:
            observed = col.iloc[:n].dropna().to_numpy(dtype=np.float32)
            cuts = (
                np.unique(np.quantile(observed, np.linspace(0, 1, 25)[1:-1]))
                if len(observed)
                else []
            )
        fields[c] = bins(col, cuts)
    req = "request_show_count"
    repeat = "user_item_prior_show_count"
    gap = "user_item_minutes_since_last_show"
    sr = "session_prior_request_count"
    brand = "brand_category_decay_ctr"
    group_keys = [
        ("item_id", req),
        ("item_id", "hour"),
        ("item_id", repeat),
        ("subcategory", req),
        ("category", req),
        ("brand", req),
        ("category", "hour"),
        ("subcategory", "hour"),
        ("hour", req),
        ("subcategory", "price"),
        ("subcategory", "delivery_available"),
        ("brand", "price"),
        ("category", "history_count"),
        ("subcategory", repeat),
        ("item_prior_ctr", req),
        ("item_prior_ctr", "item_prior_show_count"),
        ("user_prior_ctr", "user_prior_show_count"),
        (brand, "subcategory"),
        (req, sr),
        (req, repeat),
        (req, gap),
        (sr, gap),
        (repeat, gap),
        ("user_prior_show_count", sr),
        ("prev_requests", req),
        ("prev_pair_seen", gap),
        ("prev_pair_seen", req),
        ("peer_repeat_share", req),
        ("history_same_item_count", gap),
        ("user_item_prior_ctr", repeat),
        ("text_view_mean", "history_count"),
        ("image_view_mean", "history_count"),
        (req, repeat, "user_item_recent_repeat_same_session"),
        (req, sr, "prev_requests"),
        (req, "category", "hour"),
    ]
    cross_fields = {}
    for names in group_keys:
        code = fields[names[0]].astype(np.int64)
        for name in names[1:]:
            code = code * (1 + fields[name].max()) + fields[name]
        cross_fields["x: " + " × ".join(names)] = vocab(code, n, 6)
    return fields, cross_fields


def pack(groups):
    names = [name for block in groups for name in block]
    all_cols = [vals for block in groups for vals in block.values()]
    width = max(len(x) for x in all_cols)
    out = np.empty((width, len(names) + 1), dtype=np.int32)
    out[:, 0] = 0
    offset = 1
    for k, x in enumerate(all_cols, start=1):
        out[:, k] = offset + x.astype(np.int32, copy=False)
        offset += int(x.max()) + 1
    return out, offset


@njit(cache=True)
def ftrl_epoch(features, y, order, w, z, h, alpha, beta, l2, l1):
    for i in order:
        indices = features[i]
        pred = 0.0
        for j in indices:
            pred += w[j]
        pred = min(30.0, max(-30.0, pred))
        g = 1.0 / (1.0 + np.exp(-pred)) - y[i]
        gg = g * g
        for j in indices:
            old = h[j]
            h[j] += gg
            sigma = (np.sqrt(h[j]) - np.sqrt(old)) / alpha
            z[j] += g - sigma * w[j]
            if abs(z[j]) <= l1:
                w[j] = 0.0
            else:
                w[j] = (np.sign(z[j]) * l1 - z[j]) / (
                    (beta + np.sqrt(h[j])) / alpha + l2
                )


@njit(cache=True)
def fm_epoch(features, y, order, w, h, factors, accumulator, alpha, regularizer):
    # A true factorization machine. Sparse feature weights and low-rank cross terms
    # are regularized separately, with AdaGrad updates for active fields only.
    rank = factors.shape[1]
    sums = np.zeros(rank, np.float32)
    for i in order:
        ids = features[i]
        sums[:] = 0.0
        logit = 0.0
        squares = 0.0
        for j in ids:
            logit += w[j]
            for k in range(rank):
                v = factors[j, k]
                sums[k] += v
                squares += v * v
        for k in range(rank):
            squares -= sums[k] * sums[k]
        p = 1.0 / (1.0 + np.exp(-max(-28.0, min(28.0, logit - 0.5 * squares))))
        err = p - y[i]
        for j in ids:
            g = err + regularizer * w[j]
            h[j] += g * g
            w[j] -= alpha * g / np.sqrt(h[j])
            for k in range(rank):
                g = err * (sums[k] - factors[j, k]) + regularizer * factors[j, k]
                accumulator[j, k] += g * g
                factors[j, k] -= alpha * g / np.sqrt(accumulator[j, k])


@njit(cache=True)
def logits(features, w, factors):
    out = np.zeros(len(features), np.float64)
    rank = factors.shape[1]
    for i in range(len(features)):
        sums = np.zeros(rank, np.float64)
        pred = 0.0
        for j in features[i]:
            pred += w[j]
            for k in range(rank):
                v = factors[j, k]
                pred += sums[k] * v
                sums[k] += v
        out[i] = pred
    return out


def train(x, y, dim, n, configuration, target_epochs):
    method, style, a, l2 = configuration
    w = np.zeros(dim, np.float32)
    acc = np.zeros_like(w)
    z = np.zeros_like(w)
    rank = 4 if method == "fm" else 0
    rng = np.random.default_rng(SEED)
    factor = rng.normal(0, 0.01, (dim, rank)).astype(np.float32)
    factor_acc = np.ones_like(factor)
    if rank:
        acc[:] = 1.0
    for epoch in range(1, max(target_epochs) + 1):
        order = np.random.default_rng(RNG_ORDER[epoch - 1]).permutation(n)
        if rank:
            fm_epoch(x, y, order, w, acc, factor, factor_acc, a, l2)
        else:
            ftrl_epoch(x, y, order, w, z, acc, a, 1.0, l2, 0.0)
        if epoch in target_epochs:
            yield epoch, expit(logits(x[n:], w, factor))


def run_fold(fold, cards):
    frame, n = read_rows(fold)
    ids = frame.row_id.iloc[n:].reset_index(drop=True)
    y = frame.clicked.to_numpy(np.float32)
    fields, cross = make_fields(frame, n)
    del frame
    gc.collect()
    scores = []
    winners = {}
    for style in ["single", "cross"]:
        cs = [(config, ep) for config, ep in cards.items() if config[1] == style]
        if not cs:
            continue
        x, dim = pack([fields, cross] if style == "cross" else [fields])
        for conf, ep in cs:
            start = perf_counter()
            for epoch, p in train(x, y, dim, n, conf, ep):
                method, _, alpha, penalty = conf
                auc = None if fold == "TEST" else roc_auc_score(y[n:], p)
                ll = None if fold == "TEST" else log_loss(y[n:], p)
                name = f"{method}_{style}"
                rec = dict(
                    fold=fold,
                    family=name,
                    alpha=alpha,
                    regularization=penalty,
                    epochs=epoch,
                    dimensions=dim,
                    fields=x.shape[1] - 1,
                    ntrain=n,
                    nheld=len(p),
                    auc=auc,
                    logloss=ll,
                    seconds=perf_counter() - start,
                )
                scores.append(rec)
                if name not in winners or auc is None or auc > winners[name]["auc"]:
                    winners[name] = rec
                    pd.DataFrame(
                        {"row_id": ids, "probability": p.astype(np.float32)}
                    ).to_parquet(OUT / f"{name}_{fold}.parquet", index=False)
                print(rec, flush=True)
        del x
        gc.collect()
    return scores, winners


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if args.test_only:
        winners = json.loads((OUT / "selection.json").read_text())
        recipes = {
            (
                v["family"].split("_")[0],
                v["family"].split("_")[1],
                v["alpha"],
                v["regularization"],
            ): [v["epochs"]]
            for v in winners.values()
        }
        run_fold("TEST", recipes)
        return
    cards = {}
    for style in ["single", "cross"]:
        for alpha, l2 in [(0.05, 3.0), (0.1, 15.0), (0.12, 50.0)]:
            cards[("lr", style, alpha, l2)] = [1, 3, 5]
    cards[("fm", "single", 0.025, 0.005)] = [1, 2, 3]
    cards[("fm", "single", 0.012, 0.025)] = [1, 2, 3]
    with threadpool_limits(limits=1):
        t3, winners = run_fold("T3", cards)
        pd.DataFrame(t3).to_csv(SCORES, index=False)
        (OUT / "selection.json").write_text(json.dumps(winners, indent=2))
        recipes = {
            (
                v["family"].split("_")[0],
                v["family"].split("_")[1],
                v["alpha"],
                v["regularization"],
            ): [v["epochs"]]
            for v in winners.values()
        }
        v, _ = run_fold("V", recipes)
    pd.DataFrame([*t3, *v]).to_csv(SCORES, index=False)


if __name__ == "__main__":
    main()
