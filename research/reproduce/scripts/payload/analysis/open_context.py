"""Past-only impression echoes, request composition and contextual empirical click rates.

Run from the project root: .venv/bin/python analysis/open_context.py
All event-history aggregates collapse equal minutes before lagging or cumulatively
summing. Only candidates in the current request may interact at scoring time.
Label aggregates obey the existing team release rule on the boundary of each block.
"""

import argparse
import gc
import json
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score, log_loss
from threadpoolctl import threadpool_limits

from catboost_research import TEAM, FOLDS, PROJECTION, boosting
from discovery import label_release
from events import DATA, OUT, SPLITS

CACHE = DATA / "research_cache" / "open_context"
FEATURES = CACHE / "features.parquet"
GROUPS = CACHE / "groups.json"
BLOCKS = {"T1": 960, "T2": 1440, "T3": 2400, "V": 2880, "TEST": 3840}


def match(d, g, keys, columns):
    attached = d[keys].merge(
        g[keys + list(columns)], on=keys, how="left", validate="m:1", sort=False
    )
    return {col: attached[col].to_numpy(dtype="float32") for col in columns}


def prior_minute(d, keys, prefix):
    """Describe earlier completed minutes of each key; same-minute requests never count."""
    keytime = [*keys, "t"]
    m = (
        d.groupby(keytime, sort=True, observed=True)
        .agg(
            rows=("item_id", "size"),
            requests=("request_id", "nunique"),
            smallest=("req_n", "min"),
            largest=("req_n", "max"),
        )
        .reset_index()
    )
    by = m.groupby(keys, observed=True, sort=False)
    previous = by[["rows", "requests", "smallest", "largest", "t"]].shift()
    names = []
    for col in ["rows", "requests", "smallest", "largest"]:
        name = f"{prefix}_last_min_{col}"
        m[name] = previous[col]
        names.append(name)
    m["gap"] = m.t - previous.t
    m["twice"] = m.requests.gt(1).astype("int32")
    m["small"] = m.smallest.eq(1).astype("int32")
    m["quick_return"] = m.gap.between(1, 4).astype("int32")
    for col in ["twice", "small", "quick_return"]:
        name = f"{prefix}_earlier_min_{col}_share"
        n = by.cumcount()
        m[name] = (by[col].cumsum() - m[col]) / n.clip(lower=1)
        m.loc[n.eq(0), name] = np.nan
        names.append(name)
    name = f"{prefix}_gap_before_last_min"
    m[name] = by.gap.shift()
    names.append(name)
    return match(d, m, keytime, names)


def strict_rates(d, keys, prefix):
    """Compute proxies using only previous minutes of the entity, with no labels."""
    keytime = [*keys, "t"]
    columns = ["quick", "same_min_pair", "single", "ever_repeat"]
    m = d.groupby(keytime, sort=True, observed=True)[columns].agg("sum").reset_index()
    counts = d.groupby(keytime, sort=True, observed=True).size()
    m["n"] = counts.to_numpy()
    by = m.groupby(keys, sort=False, observed=True)
    total = by.n.cumsum() - m.n
    names = []
    for col in columns:
        n = by[col].cumsum() - m[col]
        name = f"{prefix}_past_share_{col}"
        m[name] = n / total.clip(lower=1)
        m.loc[total.eq(0), name] = np.nan
        names.append(name)
    return match(d, m, keytime, names)


def evidence_rates(d):
    """Hierarchical rates from known, released outcomes on preceding blocks only."""
    release = label_release(d)
    d["shape"] = d.req_n.clip(upper=4).astype("int8")
    d["pair_state"] = np.select(
        [d.pair_past.eq(0), d.short_repeat, d.pair_gap.le(60)], [0, 1, 2], default=3
    ).astype("int8")
    d["price_bin"] = np.floor(np.log2(d.price.clip(lower=1))).astype("int16")
    definitions = {
        "place": (["shape", "pair_state", "category"], 120),
        "item_shape": (["item_id", "shape"], 24),
        "item_state": (["item_id", "pair_state"], 28),
        "user_shape": (["user_id", "shape"], 16),
        "intent": (["subcategory", "price_bin", "shape", "pair_state"], 65),
        "newness": (
            ["category", "shape", "history_band", "device_band", "pair_state"],
            80,
        ),
    }
    d["history_band"] = np.minimum(np.ceil(np.log2(1 + d.history_count)), 4).astype(
        "int8"
    )
    d["device_band"] = np.minimum(np.ceil(np.log2(1 + d.user_past)), 4).astype("int8")
    vals = {}
    diagnostics = []
    for block, cut in BLOCKS.items():
        valid = d.block.eq(block)
        hist = d.loc[d.t.lt(cut) & (release < cut) & d.clicked.notna()]
        assert (hist.t < cut).all()
        prior = hist.clicked.mean()
        diagnostics.append({"block": block, "source_rows": len(hist), "ctr": prior})
        for name, (keys, alpha) in definitions.items():
            g = (
                hist.groupby(keys, observed=True, sort=False)
                .clicked.agg(["sum", "size"])
                .reset_index()
            )
            z = d.loc[valid, keys].merge(
                g, on=keys, how="left", sort=False, validate="m:1"
            )
            count = z["size"].fillna(0).to_numpy()
            rate = (z["sum"].fillna(0).to_numpy() + prior * alpha) / (count + alpha)
            for column, value in [
                (f"context_ctr_{name}", rate),
                (f"context_n_{name}", np.log1p(count)),
            ]:
                if column not in vals:
                    vals[column] = np.full(len(d), np.nan, dtype="float32")
                vals[column][valid] = value
    pd.DataFrame(diagnostics).to_csv(OUT / "open_context_release.csv", index=False)
    return vals


def assemble():
    CACHE.mkdir(parents=True, exist_ok=True)
    cols = [
        "user_id",
        "session_id",
        "request_id",
        "item_id",
        "t",
        "split",
        "block",
        "clicked",
        "category",
        "subcategory",
        "price",
        "req_n",
        "pair_gap",
        "short_repeat",
        "user_past",
        "pair_past",
        "session_gap",
        "history_count",
        "image_count",
        "delivery_available",
        "seller_is_pro",
    ]
    d = pd.read_parquet(DATA / "derived_events.parquet", columns=cols)
    ids = pd.concat(
        [
            pd.read_parquet(
                DATA / f"{s}.parquet",
                columns=["row_id", "clicked"] if s != "test" else ["row_id"],
            )
            for s in SPLITS
        ],
        ignore_index=True,
    )
    assert np.array_equal(d.clicked.to_numpy(), ids.clicked.to_numpy(), equal_nan=True)
    assert ids.row_id.is_unique and d.index.equals(ids.index)
    f = pd.DataFrame({"row_id": ids.row_id})
    del ids
    d["quick"] = d.short_repeat.astype("int8")
    pair_min_size = d.groupby(
        ["user_id", "item_id", "t"], sort=False
    ).item_id.transform("size")
    # This indicator may enter *only* strictly lagged aggregates.
    d["same_min_pair"] = pair_min_size.gt(1).astype("int8")
    d["single"] = d.req_n.eq(1).astype("int8")
    d["ever_repeat"] = d.pair_past.gt(0).astype("int8")
    del pair_min_size
    groups = {}
    values = {}
    for prefix, keys in [("pair", ["user_id", "item_id"]), ("session", ["session_id"])]:
        values.update(prior_minute(d, keys, prefix))
    values["pair_last_size_difference"] = (
        d.req_n.to_numpy() - values["pair_last_min_smallest"]
    )
    values["session_last_size_difference"] = (
        d.req_n.to_numpy() - values["session_last_min_smallest"]
    )
    groups["transition"] = list(values)
    f = pd.concat([f, pd.DataFrame(values, dtype="float32")], axis=1)
    del values
    values = {}
    for prefix, keys in [
        ("item", ["item_id"]),
        ("device", ["user_id"]),
        ("user_category", ["user_id", "category"]),
    ]:
        values.update(strict_rates(d, keys, prefix))
    groups["echo"] = list(values)
    f = pd.concat([f, pd.DataFrame(values, dtype="float32")], axis=1)
    del values
    request = d.groupby("request_id", sort=False)
    support = (d.req_n - 1).replace(0, np.nan)
    values = {}
    for field in [
        "quick",
        "ever_repeat",
        "delivery_available",
        "seller_is_pro",
        "image_count",
    ]:
        values[f"peer_average_{field}"] = (
            request[field].transform("sum") - d[field].astype("float32")
        ) / support
    values["peer_other_subcats"] = request.subcategory.transform("nunique") - 1
    values["same_subcat_peer_fraction"] = (
        d.groupby(
            ["request_id", "subcategory"], sort=False, observed=True
        ).item_id.transform("size")
        - 1
    ) / support
    values["request_single_share_contrast"] = (
        d.assign(item_past=f["item_past_share_single"])
        .groupby("request_id", sort=False)
        .item_past.transform("mean")
        - f["item_past_share_single"]
    )
    groups["request"] = list(values)
    f = pd.concat([f, pd.DataFrame(values, dtype="float32")], axis=1)
    del values
    values = evidence_rates(d)
    groups["rates"] = list(values)
    f = pd.concat([f, pd.DataFrame(values, dtype="float32")], axis=1)
    del values
    del d
    assert np.isinf(f.iloc[:, 1:].to_numpy()).sum() == 0
    f.to_parquet(FEATURES, index=False)
    GROUPS.write_text(json.dumps(groups, indent=2))
    print("Feature cache", f.shape, flush=True)


def fit(fold, opts):
    from catboost import CatBoostClassifier

    settings = boosting.load_config(TEAM / "config/boosting.yaml")
    if fold == "TEST":
        tr_blocks, train_n, nval = ["T1", "T2", "T3", "V"], 1029667, 200000
        tr = pq.read_table(PROJECTION, filters=[("block", "in", tr_blocks)]).to_pandas()
        test = pd.read_parquet(DATA / "research_cache/open_projection/TEST.parquet")
        projection = pd.concat([tr, test], ignore_index=True)
        del tr, test
    else:
        tr_blocks, train_n, nval = FOLDS[fold]
        projection = pq.read_table(
            PROJECTION, filters=[("block", "in", [*tr_blocks, fold])]
        ).to_pandas()
    projection = projection.sort_values("time_minute", kind="stable", ignore_index=True)
    groups = json.loads(GROUPS.read_text())
    source_groups = [(FEATURES, groups.copy())]
    extra_group_file = CACHE / "extra_groups.json"
    if extra_group_file.exists():
        ext_groups = json.loads(extra_group_file.read_text())
        groups.update(ext_groups)
        source_groups.append((CACHE / "extra.parquet", ext_groups))
    wanted = {g for spec in opts for g in spec.split(":")[0].split("+")}
    for path, group_columns in source_groups:
        needed = [c for g in group_columns if g in wanted for c in group_columns[g]]
        if not needed:
            continue
        feats = pd.read_parquet(path, columns=["row_id", *needed]).set_index("row_id")
        assert feats.index.is_unique and projection.row_id.isin(feats.index).all()
        aligned = feats.reindex(projection.row_id)
        aligned.index = projection.index
        projection = pd.concat([projection, aligned], axis=1)
        del feats, aligned
    y = projection.clicked.to_numpy()
    ix = np.flatnonzero(projection.block.isin(tr_blocks))
    val = np.flatnonzero(projection.block.eq(fold))
    assert len(ix) == train_n and len(val) == nval
    assert np.array_equal(ix, np.arange(train_n)) and np.array_equal(
        val, np.arange(train_n, train_n + nval)
    )
    ids = projection.row_id.iloc[val].reset_index(drop=True)
    output = []
    resultfile = OUT / "open_context_metrics.csv"
    if resultfile.exists():
        output = pd.read_csv(resultfile).to_dict("records")
    for spec in opts:
        kind, depth, trees, seed = spec.split(":")
        depth, trees, seed = map(int, (depth, trees, seed))
        task = f"{kind}_d{depth}_t{trees}_s{seed}"
        dest = CACHE / f"{fold}_{task}.parquet"
        if dest.exists() and any(
            x["fold"] == fold and x["case"] == task for x in output
        ):
            continue
        add = kind.split("+") if kind != "base" else []
        cols = settings["scalar_features"] + [col for g in add for col in groups[g]]
        _, all_categorical = boosting.scalar_columns(PROJECTION)
        cats = [col for col in cols if col in [*all_categorical, "item_id"]]
        for col in ["delivery_available", "seller_is_pro"]:
            projection[col] = projection[col].astype("float32")
        for col in cats:
            if not isinstance(projection[col].dtype, pd.CategoricalDtype):
                projection[col] = projection[col].astype("category")
        if depth == 9:
            params = settings["model"].copy()
        else:
            params = dict(
                settings["model"],
                learning_rate=0.075,
                l2_leaf_reg=12,
                random_strength=2,
            )
        params.update(
            depth=depth,
            iterations=trees,
            thread_count=2,
            random_seed=seed,
            allow_writing_files=False,
            verbose=False,
        )
        model = CatBoostClassifier(**params)
        start = perf_counter()
        train = boosting.make_pool(projection.iloc[:train_n], cols, cats, 2)
        check = boosting.make_pool(
            projection.iloc[train_n:], cols, cats, 2, with_target=False
        )
        model.fit(train)
        prob = model.predict_proba(check, thread_count=2)[:, 1]
        pd.DataFrame({"row_id": ids, "prediction": prob}).to_parquet(dest, index=False)
        rec = {
            "fold": fold,
            "case": task,
            "seed": seed,
            "depth": depth,
            "trees": trees,
            "n": len(val),
            "auc": roc_auc_score(y[val], prob) if fold != "TEST" else np.nan,
            "logloss": log_loss(y[val], prob) if fold != "TEST" else np.nan,
            "columns": len(cols),
            "seconds": round(perf_counter() - start, 1),
        }
        output = [x for x in output if (x["fold"], x["case"]) != (fold, task)]
        output.append(rec)
        pd.DataFrame(output).sort_values(["fold", "case"]).to_csv(
            resultfile, index=False
        )
        print(rec, flush=True)
        del train, check, model
        gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", action="store_true")
    parser.add_argument("--fold", choices=[*FOLDS, "TEST"])
    parser.add_argument("--cases", nargs="+", default=[])
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.features:
            assemble()
        if args.fold:
            fit(args.fold, args.cases)


if __name__ == "__main__":
    main()
