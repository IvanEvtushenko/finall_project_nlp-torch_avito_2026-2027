"""Chronological GBDT leaf encoder with sparse logistic residual calibration.

Fit the nonlinear encoder only on T0+T1. T2 fits the second stage; T3 selects a
recipe. Refit stage two on T2+T3 for V and on T2+T3+V for TEST, keeping trees frozen.
A direct FTRL with the same engineered fields also uses T1 in second-stage training.
"""

import gc
import json

import lightgbm as lgb
from numba import njit
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score, log_loss
from threadpoolctl import threadpool_limits

from open_sparse import CACHE, OUT, ROOT, CATS, EXTRA, SEED, bins, vocab, pack, logits

TREE_COUNT = 100
LEAF_PENALTIES = [(0.007, 150.0), (0.025, 50.0), (0.045, 10.0)]


def add_by_id(frame, path, columns):
    source = pd.read_parquet(path, columns=["row_id", *columns]).set_index("row_id")
    match = source.index.get_indexer(frame.row_id)
    if np.any(match < 0):
        raise ValueError(f"Missing shows in {path}")
    for col in columns:
        frame[col] = source[col].to_numpy(dtype=np.float32)[match]


def all_shows():
    caches = [
        CACHE / "open_projection/T0.parquet",
        CACHE / "full67.parquet",
        CACHE / "open_projection/TEST.parquet",
    ]
    base = pd.concat([pd.read_parquet(p) for p in caches], ignore_index=True)
    assert base.row_id.is_unique
    for table, names in EXTRA.items():
        add_by_id(base, CACHE / f"{table}.parquet", names)
    grp = json.loads((CACHE / "open_context/groups.json").read_text())
    add_by_id(
        base, CACHE / "open_context/features.parquet", grp["transition"] + grp["echo"]
    )
    # Shrinkage windows carry different priors. Derive label-support and relative
    # strength exclusively from statistics already visible at the block boundary.
    prior = pd.read_csv(ROOT / "results/label_coverage.csv").query("label_available")
    center = (
        base.block.astype("object")
        .map(prior.set_index("target_block").ctr)
        .to_numpy(np.float32)
    )
    for k, alpha in [("item", 20), ("user", 5), ("user_item", 2), ("user_category", 5)]:
        ctr = base[k + "_prior_ctr"].to_numpy()
        count = base[k + "_prior_click_count"].to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            total = (count + alpha * center) / ctr - alpha
            residual = np.log((ctr + 1e-5) / (1 - ctr + 1e-5)) - np.log(
                (center + 1e-5) / (1 - center + 1e-5)
            )
        base["known_" + k] = np.rint(total).clip(0, 100000).astype(np.float32)
        base["delta_" + k] = np.where(np.abs(residual) < 1e-5, 0, residual).astype(
            np.float32
        )
    return base


def tree_features(frame, n):
    excluded = {*CATS, "clicked", "block", "time_minute", "user_code", "row_id"}
    names = [c for c in frame if c not in excluded]
    tree = frame[names].astype("float32")
    cat_columns = []
    for c in [
        "category",
        "subcategory",
        "brand",
        "color",
        "size",
        "condition",
        "product_kind",
        "clothing_kind",
    ]:
        tree[c] = vocab(frame[c], n, 3).astype(np.float32)
        cat_columns.append(c)
    return tree, cat_columns


def leaf_cache(frame):
    n = int(frame.block.isin(["T0", "T1"]).sum())
    assert frame.block.iloc[:n].isin(["T0", "T1"]).all()
    tree, cat = tree_features(frame, n)
    model = lgb.LGBMClassifier(
        n_estimators=TREE_COUNT,
        learning_rate=0.07,
        num_leaves=17,
        min_child_samples=550,
        reg_lambda=15,
        subsample=1,
        colsample_bytree=0.85,
        max_bin=128,
        n_jobs=2,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
        random_state=SEED,
    )
    model.fit(
        tree.iloc[:n], frame.clicked.iloc[:n].astype(int), categorical_feature=cat
    )
    leaves = np.zeros((len(tree), TREE_COUNT), dtype=np.int16)
    raw = np.zeros(len(tree), dtype=np.float32)
    for i in range(0, len(tree), 100000):
        batch = tree.iloc[i : i + 100000]
        sl = slice(i, i + len(batch))
        leaves[sl] = model.booster_.predict(batch, pred_leaf=True, num_threads=2)
        raw[sl] = model.booster_.predict(batch, raw_score=True, num_threads=2)
    return leaves, raw


def sparse_stable(frame, n):
    cats = [
        "item_id",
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
    ]
    fields = {k: vocab(frame[k], n, 3) for k in cats}
    counts = [
        "request_show_count",
        "user_item_prior_show_count",
        "session_prior_request_count",
        "history_count",
        "history_same_item_count",
        "history_same_category_count",
        "history_same_brand_category_count",
        "user_item_prior_click_count",
        "user_item_prior_no_click_count",
        "known_item",
        "known_user",
        "known_user_item",
        "known_user_category",
        "prev_requests",
        "prev_rows",
        "pair_last_min_rows",
        "session_last_min_rows",
        "pair_last_min_smallest",
    ]
    rates = [
        "delta_item",
        "delta_user",
        "delta_user_item",
        "delta_user_category",
        "item_decay_ctr",
        "brand_category_decay_ctr",
        "prev_category_share",
        "peer_repeat_share",
        "hist_price_log_ratio",
        "text_view_mean",
        "image_view_mean",
        "pair_earlier_min_twice_share",
        "pair_earlier_min_small_share",
        "session_earlier_min_twice_share",
        "item_past_share_quick",
        "item_past_share_same_min_pair",
        "device_past_share_quick",
        "device_past_share_same_min_pair",
        "device_past_share_single",
        "user_category_past_share_quick",
        "user_category_past_share_same_min_pair",
        "price",
        "seller_rating",
        "seller_reviews",
        "image_count",
        "als_plain_updated_items_updated_users_snapshot",
    ]
    for k in counts:
        fields[k] = bins(
            frame[k], (0, 1, 2, 3, 4, 6, 9, 15, 30, 60, 120, 240, 480, 1000, 3000)
        )
    for k in [
        "user_item_minutes_since_last_show",
        "user_minutes_since_last_show",
        "session_age_minutes",
        "user_category_minutes_since_last_interaction",
    ]:
        fields[k] = bins(
            frame[k], (0, 1, 2, 3, 4, 5, 8, 15, 30, 60, 120, 240, 480, 960, 1440)
        )
    for k in rates:
        if k.startswith("delta_"):
            cuts = [
                -2,
                -1.2,
                -0.8,
                -0.4,
                -0.2,
                -0.08,
                -0.02,
                -0.001,
                0,
                0.001,
                0.02,
                0.08,
                0.2,
                0.4,
                0.8,
                1.2,
                2,
            ]
        else:
            values = frame[k].iloc[:n].dropna().to_numpy(np.float32)
            cuts = (
                np.unique(np.quantile(values, np.linspace(0, 1, 17)[1:-1]))
                if len(values)
                else []
            )
        fields[k] = bins(frame[k], cuts)
    for k in ["prev_pair_seen", "user_item_recent_repeat_same_session"]:
        fields[k] = bins(frame[k], (0, 1))
    return fields


@njit(cache=True)
def epoch_offset(x, y, order, offset, w, z, h, alpha, l2):
    for i in order:
        indices = x[i]
        pred = offset[i]
        for j in indices:
            pred += w[j]
        grad = 1.0 / (1.0 + np.exp(-max(-28.0, min(28.0, pred)))) - y[i]
        for j in indices:
            old = h[j]
            h[j] += grad * grad
            z[j] += grad - (np.sqrt(h[j]) - np.sqrt(old)) * w[j] / alpha
            w[j] = -z[j] / ((1.0 + np.sqrt(h[j])) / alpha + l2)


def fit_score(x, y, n, base, configs):
    dim = int(x.max()) + 1
    for alpha, l2 in configs:
        count = configs[alpha, l2]
        w = np.zeros(dim, np.float32)
        z = np.zeros_like(w)
        h = np.zeros_like(w)
        for epoch in range(1, max(count) + 1):
            order = np.random.default_rng(42 + epoch).permutation(n)
            epoch_offset(x, y, order, base, w, z, h, alpha, l2)
            if epoch in count:
                yield (
                    alpha,
                    l2,
                    epoch,
                    expit(logits(x[n:], w, np.zeros((dim, 0), np.float32)) + base[n:]),
                )


def run():
    frame = all_shows()
    leaves, raw = leaf_cache(frame)
    data = []
    selected = {}
    families = ["stable", "leaf_only", "leaf_offset", "stable_leaf_offset"]
    for fold in ["T3", "V", "TEST"]:
        for family in families:
            origin = ("T1", "T2") if family == "stable" else ("T2",)
            train_blocks = (
                list(origin) + ({"T3": [], "V": ["T3"], "TEST": ["T3", "V"]}[fold])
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
            assert (
                part.time_minute.iloc[: len(train)].max()
                < part.time_minute.iloc[len(train) :].min()
            )
            field_groups = []
            if "stable" in family:
                field_groups.append(sparse_stable(part, len(train)))
            if "leaf" in family:
                field_groups.append(
                    {f"leaf_{j}": leaves[order, j] for j in range(TREE_COUNT)}
                )
            x, dim = pack(field_groups)
            del field_groups
            y = part.clicked.to_numpy(np.float32)
            base = (
                raw[order].copy()
                if "offset" in family
                else np.zeros(len(x), np.float32)
            )
            if fold == "T3":
                recipes = {k: [1, 3] for k in LEAF_PENALTIES}
            else:
                win = selected[family]
                recipes = {(win["alpha"], win["regularization"]): [win["epochs"]]}
            for a, penalty, e, p in fit_score(x, y, len(train), base, recipes):
                auc = None if fold == "TEST" else roc_auc_score(y[len(train) :], p)
                ll = None if fold == "TEST" else log_loss(y[len(train) :], p)
                rec = dict(
                    fold=fold,
                    family=family,
                    alpha=a,
                    regularization=penalty,
                    epochs=e,
                    auc=auc,
                    logloss=ll,
                    train_rows=len(train),
                    val_rows=len(hold),
                    fields=x.shape[1] - 1,
                )
                data.append(rec)
                if (
                    fold != "T3"
                    or family not in selected
                    or auc > selected[family]["auc"]
                ):
                    if fold == "T3":
                        selected[family] = rec
                    pd.DataFrame(
                        {
                            "row_id": part.row_id.iloc[len(train) :].to_numpy(),
                            "probability": np.asarray(p, np.float32),
                        }
                    ).to_parquet(OUT / f"{family}_{fold}.parquet", index=False)
                print(rec, flush=True)
            del x, part
            gc.collect()
        pd.DataFrame(data).to_csv(ROOT / "results/open_sparse_leaves.csv", index=False)
        if fold == "T3":
            (OUT / "leaf_selection.json").write_text(json.dumps(selected, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
