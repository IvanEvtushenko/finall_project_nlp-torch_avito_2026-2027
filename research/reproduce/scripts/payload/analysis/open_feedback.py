"""Past return signals, warm-up training and privileged-label distillation for click prediction."""

import argparse
import gc
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score, log_loss

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/research_cache"
OUT = CACHE / "open_feedback"
OUT.mkdir(exist_ok=True)
BLOCKS = ["T0", "T1", "T2", "T3", "V", "TEST"]
CUTS = [0, 960, 1440, 2400, 2880, 3840, 4320]
DUR = 4321


def codes(frame, key):
    if isinstance(key, str):
        return pd.factorize(frame[key])[0].astype("int32")
    return (
        frame.groupby(key, sort=False, observed=True, dropna=False)
        .ngroup()
        .to_numpy("int32")
    )


def raw():
    cols = [
        "row_id",
        "user_id",
        "session_id",
        "item_id",
        "request_id",
        "category",
        "subcategory",
        "day_index",
        "hour",
        "minute",
    ]
    ls = [
        pd.read_parquet(ROOT / "data" / (f + ".parquet"), columns=cols)
        for f in ["train", "val", "test"]
    ]
    df = pd.concat(ls, ignore_index=True)
    for k in [
        "user_id",
        "session_id",
        "item_id",
        "request_id",
        "category",
        "subcategory",
    ]:
        df[k] = codes(df, k)
    df["t"] = (
        df.day_index.astype("int32") * 1440 + df.hour.astype("int32") * 60 + df.minute
    ).astype("int32")
    return df.drop(columns=["day_index", "hour", "minute"])


def return_events(df):
    """Describe retrospective outcomes of an exposure using events at t ... t+4 only."""
    group = ["session_id", "item_id"]
    size = df.groupby("request_id", sort=False).t.transform("size")
    z = df[group + ["t"]].assign(size=size)
    same = z.groupby(group + ["t"], sort=False)
    n = same.t.transform("size").to_numpy()
    minimum = same["size"].transform("min")
    is_small = z["size"].eq(minimum)
    tied = is_small.groupby([z[c] for c in group + ["t"]], sort=False).transform("sum")
    minute = z[group + ["t"]].drop_duplicates().sort_values(group + ["t"])
    gap = minute.groupby(group, sort=False).t.shift(-1) - minute.t
    minute["next4"] = gap.between(1, 4)
    following = z.merge(
        minute, on=group + ["t"], how="left", sort=False, validate="m:1"
    ).next4.to_numpy()
    proxy = np.where(n > 1, is_small.to_numpy() / tied.to_numpy(), following).astype(
        "float32"
    )
    return proxy, following.astype("int8"), (n > 1).astype("int8")


def past_sums(k, times, values, names, horizons):
    """Look up cumulative statistics for fully matured exposures, independently of tie order."""
    key = k.astype("int64") * DUR + times
    order = np.argsort(key, kind="stable")
    sk = key[order]
    start = np.searchsorted(sk, k.astype("int64") * DUR)
    end = np.searchsorted(sk, k.astype("int64") * DUR + np.maximum(0, times - 4))
    out = {}
    for h in horizons:
        lo = (
            start
            if h == 0
            else np.searchsorted(
                sk, k.astype("int64") * DUR + np.maximum(0, times - 4 - h)
            )
        )
        n = end - lo
        out[f"log_n_{h}"] = np.log1p(n).astype("float32")
        for a, name in zip(values, names):
            acc = np.empty(len(a) + 1)
            acc[0] = 0
            np.cumsum(a[order], dtype="float64", out=acc[1:])
            prior_mass = 6 if h else 12
            out[f"{name}_{h}"] = ((acc[end] - acc[lo]) / (n + prior_mass)).astype(
                "float32"
            )
    return out


def features(df):
    t = df.t.to_numpy("int32")
    proxy, following, sim = return_events(df)
    size = df.groupby("request_id", sort=False).t.transform("size")
    df = df.assign(slate=np.minimum(size, 3))
    ret = {}
    for name, key, horizons in [
        ("item", "item_id", [0, 180]),
        ("user", "user_id", [0]),
        ("session", "session_id", [0]),
        ("usercat", ["user_id", "category"], [0]),
        ("pair", ["user_id", "item_id"], [0]),
        ("item_slate", ["item_id", "slate"], [0]),
        ("subcat_slate", ["subcategory", "slate"], [180, 720]),
    ]:
        out = past_sums(
            codes(df, key),
            t,
            [proxy, following, sim],
            ["credit", "return", "simultaneous"],
            horizons,
        )
        ret.update({f"{name}_{k}": v for k, v in out.items()})
    return pd.DataFrame(ret), proxy, following, sim


def prepare():
    df = raw()
    x, proxy, following, sim = features(df)
    # Alter the available future by truncating the whole stream; verify strict past columns.
    cut = 1450
    mask = df.t.lt(cut)
    cutoff = df.loc[mask].reset_index(drop=True)
    sub = cutoff.t.ge(cut - 12)
    repeat, *_ = features(cutoff)
    np.testing.assert_allclose(
        x.loc[mask].reset_index(drop=True).loc[sub].to_numpy(),
        repeat.loc[sub].to_numpy(),
        rtol=1e-6,
        atol=1e-6,
    )
    x.insert(0, "row_id", df.row_id)
    x.to_parquet(OUT / "features.parquet", index=False)
    # These three columns are isolated from the inference feature table.
    pd.DataFrame(
        {"row_id": df.row_id, "proxy": proxy, "following": following, "sim": sim}
    ).to_parquet(OUT / "teacher_only.parquet", index=False)


def get_table():
    parts = [
        pd.read_parquet(CACHE / "open_projection/T0.parquet"),
        pd.read_parquet(CACHE / "full67.parquet"),
        pd.read_parquet(CACHE / "open_projection/TEST.parquet"),
    ]
    all_rows = pd.concat(parts, ignore_index=True).set_index("row_id")
    del parts
    if not all_rows.index.is_unique:
        raise ValueError("Nonunique row IDs")
    teacher = (
        pd.read_parquet(OUT / "teacher_only.parquet")
        .set_index("row_id")
        .loc[all_rows.index]
    )
    extra = (
        pd.read_parquet(OUT / "features.parquet")
        .set_index("row_id")
        .loc[all_rows.index]
    )
    context = (
        pd.read_parquet(
            CACHE / "context.parquet",
            columns=[
                "row_id",
                "prev_rows",
                "prev_requests",
                "prev_category_share",
                "prev_pair_seen",
            ],
        )
        .set_index("row_id")
        .loc[all_rows.index]
    )
    y = all_rows.pop("clicked").to_numpy()
    minute = all_rows.pop("time_minute").to_numpy()
    users = all_rows.pop("user_code").to_numpy()
    block = all_rows.pop("block").astype(str).to_numpy()
    # Sparse categories such as item_id are represented by their historical measurements.
    all_rows.pop("item_id")
    cats = all_rows.select_dtypes(exclude=[np.number, "bool"]).columns.tolist()
    cat_fields = {c: all_rows[c].astype(str) for c in cats}
    all_rows = all_rows.drop(columns=cats)
    fields = list(all_rows.columns) + cats + list(context) + list(extra)
    X = np.ascontiguousarray(
        pd.concat(
            [
                all_rows,
                pd.DataFrame(
                    {c: np.zeros(len(y), dtype="float32") for c in cats},
                    index=all_rows.index,
                ),
                context,
                extra,
            ],
            axis=1,
        ).to_numpy("float32")
    )
    return X, fields, cat_fields, all_rows.index, block, minute, y, users, teacher


def soft_labels(y, teacher, req, minutes, users, boundary):
    """Out-of-user-fold teacher on training rows. No unobserved follow-up near cutoff."""
    buckets = np.select(
        [teacher[:, 0] > 0.75, teacher[:, 0] > 0, teacher[:, 2] > 0],
        [1, 2, 3],
        default=0,
    )
    strata = buckets * 4 + np.minimum(req.astype("int32"), 3)
    # Never use the first five minutes of holdout to complete a training target.
    eligible = minutes < boundary - 4
    soft = y.copy().astype("float64")
    for f in range(5):
        val = (users % 5 == f) & eligible
        train = (users % 5 != f) & eligible
        n = np.bincount(strata[train], minlength=16)
        m = np.bincount(strata[train], weights=y[train], minlength=16)
        soft[val] = ((m + 10 * y[train].mean()) / (n + 10))[strata[val]]
    return soft


# Shortlisted strategies are selected by two non-overlapping historical scoring windows.
CASES = {
    "old_rows": (False, False, 0, False),
    "warmup": (True, False, 0, False),
    "matured": (True, True, 0, False),
    "soft20": (True, True, 0.2, False),
    "soft45": (True, True, 0.45, False),
    "same_hours": (True, True, 0.2, True),
}
TREE_GRID = (100, 220, 400)


def train_case(t, fold, case, trees, final=False):
    X, fields, categoricals, row_ids, block, minute, y, users, teacher = t
    warm, proxy, alpha, reweight = CASES[case]
    i = BLOCKS.index(fold)
    train = np.flatnonzero(np.isin(block, BLOCKS[(0 if warm else 1) : i]))
    held = np.flatnonzero(block == fold)
    cols = (
        [
            j
            for j, c in enumerate(fields)
            if proxy or c not in pq.read_schema(OUT / "features.parquet").names
        ]
        if not proxy
        else list(range(len(fields)))
    )
    raw_train = X[np.ix_(train, cols)]
    raw_held = X[np.ix_(held, cols)]
    used_names = [fields[j] for j in cols]
    cat_indexes = []
    for c, series in categoricals.items():
        ind = used_names.index(c)
        levels = pd.Index(series.iloc[train].unique())
        raw_train[:, ind] = levels.get_indexer(series.iloc[train])
        raw_held[:, ind] = levels.get_indexer(series.iloc[held])
        cat_indexes.append(ind)
    goal = y[train]
    if alpha:
        soft = soft_labels(
            goal,
            teacher.iloc[train].to_numpy(),
            raw_train[:, used_names.index("request_show_count")],
            minute[train],
            users[train],
            CUTS[i],
        )
        goal = (1 - alpha) * goal + alpha * soft
    weight = None
    if reweight:
        target_evening = fold in ["T1", "T3", "TEST"]
        same = (minute[train] % 1440 >= 960) == target_evening
        weight = np.where(same, 1.7, 1.0).astype("float32")
    d = lgb.Dataset(
        raw_train,
        label=goal,
        weight=weight,
        categorical_feature=cat_indexes,
        free_raw_data=True,
    )
    params = dict(
        objective="cross_entropy" if alpha else "binary",
        learning_rate=0.044,
        num_leaves=28,
        min_data_in_leaf=175,
        lambda_l2=16,
        max_bin=127,
        num_threads=2,
        feature_fraction=0.84,
        verbosity=-1,
        seed=2026,
        deterministic=True,
        force_col_wise=True,
    )
    model = lgb.train(params, d, num_boost_round=max(trees))
    res = []
    for n in trees:
        pred = model.predict(raw_held, num_iteration=n, num_threads=2)
        fn = OUT / f"{case}_{fold}_{n}.parquet"
        pd.DataFrame(
            {"row_id": row_ids[held], "prediction": pred.astype("float32")}
        ).to_parquet(fn, index=False)
        if not final:
            res.append(
                dict(
                    case=case,
                    fold=fold,
                    trees=n,
                    auc=roc_auc_score(y[held], pred),
                    logloss=log_loss(y[held], pred),
                    rows=len(held),
                    train_rows=len(train),
                )
            )
    return res


def run():
    data = get_table()
    results = []
    for fold in ["T2", "T3"]:
        for name in CASES:
            res = train_case(data, fold, name, TREE_GRID)
            results.extend(res)
            pd.DataFrame(results).to_csv(
                ROOT / "results/open_feedback_search.csv", index=False
            )
            print(
                fold, name, [(r["trees"], round(r["auc"], 6)) for r in res], flush=True
            )
            gc.collect()
    screen = pd.DataFrame(results)
    a = screen.pivot(index=["case", "trees"], columns="fold", values="auc")
    # Both the morning and the evening matter; subtract fold baseline to show effect.
    delta = a - a.loc[("old_rows", 220)]
    rank = (0.4 * delta.T2 + 0.6 * delta.T3).sort_values(ascending=False)
    selected = [(k, int(v)) for k, v in rank.index][:1]
    (OUT / "selection.json").write_text(json.dumps(selected))
    for k, n in selected:
        results += train_case(data, "V", k, [n])
        train_case(data, "TEST", k, [n], True)
    pd.DataFrame(results).to_csv(ROOT / "results/open_feedback_search.csv", index=False)
    print("final:", selected, results[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    if args.rebuild or not (OUT / "teacher_only.parquet").exists():
        prepare()
    run()
