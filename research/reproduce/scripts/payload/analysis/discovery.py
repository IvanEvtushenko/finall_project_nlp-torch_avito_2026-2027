"""Paired temporal ablations of two feature families, with uncertainty clustered by user."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss
from catboost import CatBoostClassifier
from events import DATA, save, summary

CONTEXT = ["prev_requests", "prev_rows", "prev_category_share", "prev_pair_seen"]
PEERS = ["peer_repeat_share", "peer_fast_repeat_share"]
BASE = [
    "price",
    "hour",
    "image_count",
    "seller_rating",
    "seller_reviews",
    "seller_is_pro",
    "delivery_available",
    "history_count",
    "category",
    "subcategory",
    "brand",
    "item_id",
    "req_n",
    "req_past",
    "session_age",
    "short_repeat",
    "pair_past",
    "pair_gap",
    "user_past",
    "user_gap",
    "session_past",
    "session_gap",
    "item_past",
    "item_gap",
    "ucat_past",
    "ucat_gap",
]
KEYS = {
    "u": ["user_id"],
    "i": ["item_id"],
    "p": ["user_id", "item_id"],
    "uc": ["user_id", "category"],
    "bc": ["brand", "category"],
}


def label_release(d):
    sessions = d.groupby(["user_id", "session_id"]).t.agg(["min", "max"]).reset_index()
    sessions = sessions.sort_values(["user_id", "min", "max"], kind="stable")
    sessions["next_session"] = sessions.groupby("user_id")["min"].shift(-1)
    official = np.select([d.split.eq("train"), d.split.eq("val")], [2879, 3839], default=4320)
    if sessions.next_session.lt(sessions["max"]).any():
        return official
    next_session = d.session_id.map(sessions.set_index("session_id").next_session).fillna(4320)
    return np.minimum(official, next_session.to_numpy())


def build_context(d):
    """Observed neighbors and the most recent strictly earlier minute of the session."""
    d = d.copy()
    # Map the entire previous distinct minute of this session onto a new request.
    s = (
        d.groupby(["session_id", "t"], sort=True)
        .agg(prev_rows=("t", "size"), prev_requests=("request_id", "nunique"))
        .reset_index()
    )
    s["prev_t"] = s.groupby("session_id").t.shift()
    lag = s[["session_id", "t", "prev_t"]].merge(
        s[["session_id", "t", "prev_rows", "prev_requests"]].rename(columns={"t": "prev_t"}),
        on=["session_id", "prev_t"],
        how="left",
        validate="m:1",
    )
    out = d[["session_id", "t", "category"]].merge(
        lag, on=["session_id", "t"], how="left", validate="m:1"
    )
    cats = (
        d.groupby(["session_id", "t", "category"], observed=True)
        .size()
        .rename("count")
        .reset_index()
        .rename(columns={"t": "prev_t"})
    )
    out = out.merge(cats, on=["session_id", "prev_t", "category"], how="left", validate="m:1")
    d["prev_rows"] = out.prev_rows
    d["prev_requests"] = out.prev_requests
    d["prev_category_share"] = out["count"].fillna(0) / out.prev_rows
    d["prev_pair_seen"] = (
        (d.within_gap.eq(d.session_gap)).astype(float).where(d.session_gap.notna())
    )
    # Other rows in the observed current request, excluding the current row.
    for flag, name in [
        (d.pair_past.gt(0), "peer_repeat_share"),
        (d.short_repeat, "peer_fast_repeat_share"),
    ]:
        d[name] = (flag.groupby(d.request_id).transform("sum") - flag.astype(int)) / (
            d.req_n - 1
        ).replace(0, np.nan)
    return d


def build_features(d):
    d = build_context(d)
    release = label_release(d)
    cutoffs = {"T0": 0, "T1": 960, "T2": 1440, "T3": 2400, "V": 2880, "TEST": 3840}
    for block, cut in cutoffs.items():
        target = d.block.eq(block)
        hist = d[(release < cut) & d.clicked.notna() & (d.t < cut)]
        for label, keys in KEYS.items():
            ctr, ncol = label + "_ctr", label + "_label_n"
            if hist.empty:
                d.loc[target, ctr] = np.nan
                d.loc[target, ncol] = 0
                continue
            g = hist.groupby(keys, observed=True).clicked.agg(["sum", "count"]).reset_index()
            vals = d.loc[target, keys].merge(g, on=keys, how="left", validate="m:1")
            counts = vals["count"].fillna(0)
            d.loc[target, ctr] = (
                (vals["sum"].fillna(0) + 20 * hist.clicked.mean()) / (counts + 20)
            ).to_numpy()
            d.loc[target, ncol] = counts.to_numpy()
    return d


def placement(y, p):
    """First-order influence of each observation on pooled ROC-AUC, per row."""
    pos = y == 1
    neg = ~pos
    a = np.sort(p[pos])
    b = np.sort(p[neg])

    def midpoint(sorted_values, values):
        return (
            np.searchsorted(sorted_values, values, "left")
            + np.searchsorted(sorted_values, values, "right")
        ) / 2

    auc = roc_auc_score(y, p)
    influence = np.empty(len(y))
    influence[pos] = (midpoint(b, p[pos]) / len(b) - auc) / len(a)
    influence[neg] = (1 - midpoint(a, p[neg]) / len(a) - auc) / len(b)
    return influence


def compare(y, base, p, users):
    delta = roc_auc_score(y, p) - roc_auc_score(y, base)
    v = placement(y, p) - placement(y, base)
    clusters = pd.Series(v).groupby(users).sum().to_numpy()
    se = clusters.std(ddof=1) * np.sqrt(len(clusters))
    return delta, delta - 1.96 * se, delta + 1.96 * se


def run_models(d):
    controls = BASE + [k + s for k in KEYS for s in ("_ctr", "_label_n")]
    X = d[controls + CONTEXT + PEERS].copy()
    # CatBoost receives only past training rows in chronological order.
    cat = ["category", "subcategory", "brand", "item_id"]
    for c in cat:
        X[c] = X[c].astype("string").fillna("__missing__").astype(str)
    rows = []
    slices = []
    within = []
    for fold, train_blocks in [("T3", ["T1", "T2"]), ("V", ["T1", "T2", "T3"])]:
        train = d[d.block.isin(train_blocks)].sort_values("t", kind="stable").index
        test = d.index[d.block.eq(fold)]
        y = d.loc[test, "clicked"].to_numpy().astype(int)
        users = d.loc[test, "user_id"].to_numpy()
        for seed in [42, 91]:
            for name, extra in [
                ("base", []),
                ("context", CONTEXT),
                ("peers", PEERS),
                ("both", CONTEXT + PEERS),
            ]:
                cols = controls + extra
                model = CatBoostClassifier(
                    iterations=140,
                    depth=7,
                    learning_rate=0.08,
                    l2_leaf_reg=12,
                    has_time=True,
                    one_hot_max_size=2,
                    counter_calc_method="SkipTest",
                    max_ctr_complexity=1,
                    allow_writing_files=False,
                    verbose=False,
                    thread_count=4,
                    random_seed=seed,
                )
                model.fit(X.loc[train, cols], d.loc[train, "clicked"], cat_features=cat)
                p = model.predict_proba(X.loc[test, cols])[:, 1]
                if name == "base":
                    base = p
                delta, lo, hi = compare(y, base, p, users)
                rows.append(
                    [
                        fold,
                        seed,
                        name,
                        len(y),
                        len(train),
                        roc_auc_score(y, p),
                        delta,
                        lo,
                        hi,
                        log_loss(y, p),
                    ]
                )
                print(fold, seed, name, round(rows[-1][5], 6), flush=True)
                if seed == 42:
                    for part, mask in {
                        "single": d.loc[test, "req_n"].eq(1),
                        "multi": d.loc[test, "req_n"].gt(1),
                        "new_user": d.loc[test, "new_user"],
                        "prior_session_minute": d.loc[test, "session_gap"].notna(),
                    }.items():
                        ym = y[mask]
                        a = roc_auc_score(ym, p[mask])
                        b = roc_auc_score(ym, base[mask])
                        slices.append([fold, name, part, int(mask.sum()), a, a - b])
                    pairwise = pd.DataFrame(
                        {"request": d.loc[test, "request_id"].to_numpy(), "y": y, "p": p}
                    )
                    rank = pairwise.groupby("request").p.rank(method="average")
                    pairwise["rank_pos"] = rank * y
                    groups = pairwise.groupby("request").agg(
                        n=("y", "size"), n1=("y", "sum"), rank_pos=("rank_pos", "sum")
                    )
                    pairs = groups.n1 * (groups.n - groups.n1)
                    u = groups.rank_pos - groups.n1 * (groups.n1 + 1) / 2
                    within.append(
                        [fold, name, (pairs > 0).sum(), pairs.sum(), u.sum() / pairs.sum()]
                    )
    save(
        "within_request_auc",
        pd.DataFrame(within, columns=["fold", "model", "mixed_requests", "pairs", "within_auc"]),
    )
    save(
        "ablation",
        pd.DataFrame(
            rows,
            columns=[
                "fold",
                "seed",
                "model",
                "eval_rows",
                "train_rows",
                "auc",
                "delta",
                "ci_low",
                "ci_high",
                "logloss",
            ],
        ),
    )
    save(
        "ablation_slices",
        pd.DataFrame(slices, columns=["fold", "model", "segment", "rows", "auc", "delta"]),
    )


def discovery_tables(d):
    m = d[d.block.isin(["T3", "V"])].copy()
    m["own_repeat"] = m.pair_past.gt(0)
    m["prior_minute"] = np.select(
        [m.prev_requests.isna(), m.prev_requests.eq(1)], ["none", "one"], default="multiple"
    )
    m["peer_repeat"] = np.select(
        [m.req_n.eq(1), m.peer_repeat_share.gt(0)], ["single", "seen_peer"], default="all_peers_new"
    )
    save("peer_context", summary(m, ["block", "req_size", "own_repeat", "peer_repeat"]))
    save("prior_context", summary(m, ["block", "req_size", "own_repeat", "prior_minute"]))
    # Same composition within each fold: exposed and unexposed must coexist in a cell.
    q = m[m.req_n.gt(1)].copy()
    q["seen_peer"] = q.peer_repeat_share.gt(0)
    keys = ["category", "hour", "req_size", "own_repeat"]
    rows = []
    for block, part in q.groupby("block"):
        counts = (
            part.groupby(keys + ["seen_peer"], observed=True)
            .clicked.agg(["size", "mean"])
            .unstack("seen_peer")
        )
        valid = counts["size"].min(axis=1, skipna=False).ge(10)
        keep = counts.loc[valid]
        w = keep["size"].sum(axis=1)
        w = w / w.sum()
        for flag in [False, True]:
            rows.append(
                [
                    block,
                    flag,
                    int(keep["size"][flag].sum()),
                    int(keep["size"].sum().sum()),
                    len(part),
                    len(keep),
                    (keep["mean"][flag] * w).sum(),
                ]
            )
    save(
        "peer_standardized",
        pd.DataFrame(
            rows,
            columns=["block", "seen_peer", "rows", "in_common", "eligible", "strata", "std_ctr"],
        ),
    )


if __name__ == "__main__":
    d = build_features(pd.read_parquet(DATA / "derived_events.parquet"))
    discovery_tables(d)
    run_models(d)
