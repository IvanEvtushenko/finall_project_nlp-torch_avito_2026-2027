"""Chronological CatBoost search. Select hyperparameters, columns and tree count using T3 only."""

import argparse
import gc
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/research_cache"
OUT = CACHE / "open_cat"
SCORES = ROOT / "results/open_cat_scores.csv"
SEEDS = (42, 91)
TRAIN = {"T3": ["T1", "T2"], "V": ["T1", "T2", "T3"], "TEST": ["T1", "T2", "T3", "V"]}
META = ["row_id", "block", "time_minute", "clicked", "user_code"]
CORE = [
    "request_show_count",
    "user_item_recent_repeat_same_session",
    "user_item_prior_show_count",
    "user_item_minutes_since_last_show",
    "user_prior_show_count",
    "user_minutes_since_last_show",
    "session_prior_show_count",
    "session_minutes_since_last_show",
    "session_prior_request_count",
    "session_age_minutes",
    "user_category_prior_show_count",
    "user_category_minutes_since_last_show",
    "item_minutes_since_last_show",
    "item_prior_show_count",
    "item_decay_ctr",
    "brand_category_decay_ctr",
    "item_prior_ctr",
    "user_prior_ctr",
    "user_item_prior_ctr",
    "user_category_prior_ctr",
    "user_item_minutes_since_last_no_click",
    "user_item_minutes_since_last_click",
    "price",
    "delivery_available",
    "image_count",
    "seller_rating",
    "seller_reviews",
    "history_count",
    "history_same_category_count",
    "history_same_item_count",
    "category",
    "subcategory",
    "brand",
    "condition",
    "condition_clothing",
    "size",
]
EXTRA = {
    "context": [
        "prev_rows",
        "prev_requests",
        "prev_pair_seen",
        "prev_category_share",
        "peer_repeat_share",
        "peer_fast_repeat_share",
        "hist_price_log_ratio",
        "hist_price_n",
        "subcat_ctr",
        "subcat_price_ctr",
        "subcat_delivery_ctr",
        "peer_price_log_ratio",
    ],
    "profiles": [
        "text_view_mean",
        "image_view_mean",
        "text_unique_n",
        "image_unique_n",
        "text_profile_age_hours",
        "image_profile_age_hours",
    ],
    "stand": [
        "b_item_labels_per_hour",
        "b_user_labels_per_hour",
        "b_pair_labels_per_hour",
        "b_ucat_labels_per_hour",
        "b_brand_ctr",
        "item_subcat_recent_share",
        "item_subcat_pop_lift",
    ],
}
GLOB = [
    "hl_user",
    "hl_sess",
    "cat_affinity",
    "item_intensity",
    "user_intensity",
    "last_same_share",
    "previous_rows_per_request",
    "ctr_backoff",
    "known_no_click_share",
]
# name: columns, category encoding, depth, learning rate, L2, random split strength
TRIALS = {
    "compact_low": ("compact", "frequency", 5, 0.12, 35.0, 1.0),
    "compact_deep": ("compact", "frequency", 8, 0.075, 24.0, 1.0),
    "hybrid": ("hybrid", "native", 7, 0.07, 22.0, 0.5),
    "wide_freq": ("wide", "frequency", 7, 0.095, 15.0, 2.0),
    "stable": ("stable", "frequency", 7, 0.085, 25.0, 2.0),
    "wide_reg": ("wide", "frequency", 9, 0.06, 65.0, 5.0),
    "wide_native": ("wide", "native", 7, 0.09, 35.0, 2.5),
    "stable_reg": ("stable", "frequency", 6, 0.15, 75.0, 5.0),
    "hybrid_reg": ("hybrid", "native", 8, 0.06, 55.0, 4.0),
    "compact_1hot": ("compact", "native", 6, 0.12, 20.0, 1.5),
}
TRIALS.update(
    {
        "hierarchy": ("hierarchy", "native", 7, 0.07, 22.0, 0.5),
        "hier_slow": ("hierarchy", "native", 8, 0.055, 50.0, 3.0),
        "hier_shuffle": ("hierarchy", "shuffled", 7, 0.085, 35.0, 1.0),
        "compact_ctr": ("compact", "item", 7, 0.085, 35.0, 1.0),
        "hybrid_shuffle": ("hybrid", "shuffled", 8, 0.06, 45.0, 2.0),
        "labels_free": ("labels_free", "native", 7, 0.09, 35.0, 2.5),
        "wide_clock": ("wide", "native", 7, 0.09, 35.0, 2.5),
        "wide_clock_soft": ("wide", "native", 7, 0.09, 35.0, 2.5),
    }
)
HIER = [
    stem + "_" + suffix
    for stem in ["item", "user", "pair", "ucat"]
    for suffix in ["n", "rate4", "rate50", "residual"]
]
TREE_GRID = [90, 150, 230, 330, 470]
FULL_GRID = [90, 150, 230, 330, 470, 650]
RESULT_COLS = [
    "phase",
    "fold",
    "candidate",
    "seed",
    "trees",
    "auc",
    "features",
    "train_rows",
    "rows",
    "seconds",
    "depth",
    "learning_rate",
    "l2",
    "random_strength",
    "encoding",
    "group",
]


def load_data(with_test=False):
    raw = pq.read_table(CACHE / "full67.parquet")
    if with_test:
        import pyarrow as pa

        raw = pa.concat_tables(
            [
                raw,
                pq.read_table(CACHE / "open_projection/TEST.parquet").cast(raw.schema),
            ]
        )
    categories = [
        n
        for n in raw.column_names
        if str(raw.schema.field(n).type) in ["string", "large_string"] and n not in META
    ]
    # Compact dictionary arrays here keep the full table below the size of all object strings.
    data = raw.to_pandas(categories=categories)
    del raw
    data = data.sort_values("time_minute", kind="stable").reset_index(drop=True)
    names = [c for c in data if c not in META]
    ids = pd.Index(data.row_id)
    if not ids.is_unique:
        raise ValueError("Repeated row_id in feature bank")
    for source, cols in EXTRA.items():
        tab = pq.read_table(
            CACHE / (source + ".parquet"), columns=["row_id", *cols]
        ).to_pandas()
        src = pd.Index(tab.row_id)
        loc = src.get_indexer(ids)
        if not src.is_unique or (loc < 0).any():
            raise ValueError("Invalid feature alignment")
        for c in cols:
            data[c] = tab[c].to_numpy(dtype="float32")[loc]
        del tab, src, loc
    for new, num, den in [
        ("hl_user", "user_item_prior_show_count", "user_prior_show_count"),
        ("hl_sess", "session_prior_show_count", "session_prior_request_count"),
        ("cat_affinity", "user_category_prior_show_count", "user_prior_show_count"),
        (
            "last_same_share",
            "user_item_minutes_since_last_show",
            "session_minutes_since_last_show",
        ),
        ("previous_rows_per_request", "prev_rows", "prev_requests"),
        (
            "known_no_click_share",
            "user_item_prior_no_click_count",
            "user_item_prior_show_count",
        ),
    ]:
        data[new] = (
            data[num].astype("float32") / (1.0 + data[den].astype("float32"))
        ).astype("float32")
    for entity in ["item", "user"]:
        # Normalise cumulative exposure for time elapsed since the beginning of train.
        data[entity + "_intensity"] = (
            60
            * data[entity + "_prior_show_count"].astype("float32")
            / (data.time_minute + 1)
        ).astype("float32")
    data["ctr_backoff"] = (data.item_decay_ctr - data.item_prior_ctr).astype("float32")
    # Rebuild counts only from label outcomes already released at the block boundary.
    cuts = data.block.map(
        {"T1": 960, "T2": 1440, "T3": 2400, "V": 2880, "TEST": 3840}
    ).astype("float32")
    global_priors = (
        pd.read_csv(ROOT / "results/research_stand_labels.csv")
        .groupby("block")
        .available_global_ctr.first()
    )
    global_rate = data.block.map(global_priors).astype("float32")
    for stem, column in [
        ("item", "item"),
        ("user", "user"),
        ("pair", "user_item"),
        ("ucat", "user_category"),
    ]:
        n = (
            (data["b_" + stem + "_labels_per_hour"] * cuts / 60)
            .round()
            .astype("float32")
        )
        positives = data[column + "_prior_click_count"].astype("float32")
        if (positives > n).any():
            raise ValueError(f"{stem} counts do not match label-release contract")
        if stem == "item":
            prior = data.brand_category_decay_ctr.fillna(data.subcat_ctr).fillna(
                global_rate
            )
        elif stem == "user":
            prior = global_rate
        elif stem == "pair":
            prior = (data.item_rate50 + data.user_rate50) / 2
        else:
            prior = (data.user_rate50 + data.subcat_ctr.fillna(global_rate)) / 2
        data[stem + "_n"] = n
        for alpha in (4, 50):
            data[f"{stem}_rate{alpha}"] = (positives + alpha * prior) / (n + alpha)
        data[stem + "_residual"] = data[stem + "_rate4"] - prior
    for fold in ("T3", "V"):
        meta = pd.read_parquet(
            CACHE / f"held_{fold}.parquet", columns=["row_id", "clicked"]
        )
        held = data.loc[data.block.eq(fold)]
        if not np.array_equal(held.row_id, meta.row_id) or not np.array_equal(
            held.clicked, meta.clicked
        ):
            raise ValueError(f"{fold} reference order mismatch")
    return data, names, categories


def features(group, offered):
    extra = [c for cols in EXTRA.values() for c in cols] + GLOB
    if group == "labels_free":
        # All observation-side history remains; remove explicit label aggregates and ALS.
        bad = ("_click", "_interaction", "ctr", "b_", "als_")
        return [c for c in offered + extra if not any(token in c for token in bad)]
    if group == "compact":
        return CORE + [
            c
            for c in extra
            if c
            in (
                "prev_rows",
                "prev_requests",
                "prev_pair_seen",
                "prev_category_share",
                "text_view_mean",
                "image_view_mean",
                "cat_affinity",
                "hl_sess",
                "item_intensity",
                "user_intensity",
                "subcat_ctr",
            )
        ]
    if group == "hierarchy":
        return CORE + ["item_id"] + extra + HIER
    if group == "hybrid":
        return CORE + ["item_id"] + extra
    if group == "stable":
        excluded = [
            "hour",
            "user_prior_click_count",
            "user_item_prior_click_count",
            "item_prior_click_count",
            "user_category_prior_click_count",
            "user_item_prior_no_click_count",
            "user_item_shows_since_last_known_click",
            "item_id",
        ]
        # Remove level-sensitive counts from the label release boundary.
        return [
            c for c in offered + extra if c not in excluded and not c.startswith("b_")
        ]
    return offered + extra


def matrices(data, cats, idx, held, cols, encoding, clock_weight, mapping_path=None):
    train = data.loc[idx, cols].copy()
    check = data.loc[held, cols].copy()
    catnames = []
    category_maps = []
    for c in cols:
        if c in cats:
            # Fitted only on training rows. Give all unseen categories code 0.
            vc = train[c].value_counts(sort=True).loc[lambda v: v > 0]
            levels = pd.Index(vc.index.astype(object))
            if mapping_path is not None:
                category_maps.append(
                    pd.DataFrame(
                        {
                            "feature": c,
                            "value": levels,
                            "code": np.arange(1, len(levels) + 1, dtype="int32"),
                        }
                    )
                )
            a = levels.get_indexer(train[c].astype(object)) + 1
            b = levels.get_indexer(check[c].astype(object)) + 1
            if encoding == "frequency":
                # Numerical frequency rank (high-cardinality native ID has a separate arm).
                train[c] = a.astype("float32")
                check[c] = b.astype("float32")
            else:
                train[c] = a
                check[c] = b
                catnames.append(c)
        else:
            train[c] = train[c].astype("float32")
            check[c] = check[c].astype("float32")
    weight = None
    if clock_weight > 1:
        evening = bool(data.loc[held[0], "hour"] >= 16)
        if (data.loc[held, "hour"].ge(16) != evening).any():
            raise ValueError("Held window spans both day parts")
        weight = np.where(data.loc[idx, "hour"].ge(16) == evening, clock_weight, 1.0)
        weight /= weight.mean()
    train_pool = Pool(
        train,
        data.loc[idx, "clicked"],
        weight=weight,
        cat_features=catnames,
        thread_count=2,
    )
    check_pool = Pool(check, cat_features=catnames, thread_count=2)
    if category_maps:
        pd.concat(category_maps, ignore_index=True).to_parquet(
            mapping_path, index=False
        )
    return train_pool, check_pool


def fit(data, offered, cats, name, fold, phase, seed, tree_grid):
    group, enc, depth, eta, l2, rand = TRIALS[name]
    mask = data.block.isin(TRAIN[fold]).to_numpy()
    idx = np.flatnonzero(mask)
    held = np.flatnonzero(data.block.eq(fold))
    if phase == "screen":
        rng = np.random.default_rng(20261207)
        idx = np.sort(rng.choice(idx, size=min(190000, len(idx)), replace=False))
    if data.time_minute.iloc[idx].max() >= data.time_minute.iloc[held].min():
        raise ValueError("Temporal overlap")
    cols = features(group, offered)
    if enc == "item" and "item_id" not in cols:
        cols = cols + ["item_id"]
    if phase == "base67_control":
        cols = list(offered)
    if phase == "without_new_ratios":
        cols = [c for c in cols if c not in GLOB]
    before = perf_counter()
    clock_weight = {"wide_clock": 4.0, "wide_clock_soft": 1.8}.get(name, 1.0)
    mapping = (
        OUT / f"{name}_category_mapping.parquet" if phase == "submission" else None
    )
    train_pool, check_pool = matrices(
        data, cats, idx, held, cols, enc, clock_weight, mapping
    )
    model = CatBoostClassifier(
        iterations=max(tree_grid),
        depth=depth,
        learning_rate=eta,
        l2_leaf_reg=l2,
        random_strength=rand,
        loss_function="Logloss",
        random_seed=seed,
        thread_count=2,
        has_time=(enc != "shuffled"),
        one_hot_max_size=2 if enc in ["shuffled", "item"] else 32,
        max_ctr_complexity=1,
        counter_calc_method="SkipTest",
        border_count=64,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(train_pool)
    if phase == "submission":
        model.save_model(OUT / f"model_{name}_{seed}.cbm")
    records = []
    scores = {}
    for trees in tree_grid:
        prediction = model.predict_proba(check_pool, ntree_end=trees, thread_count=2)[
            :, 1
        ]
        scores[trees] = (
            roc_auc_score(data.clicked.iloc[held], prediction)
            if fold != "TEST"
            else float("nan")
        )
        records.append(
            [
                phase,
                fold,
                name,
                seed,
                trees,
                scores[trees],
                len(cols),
                len(idx),
                len(held),
                perf_counter() - before,
                depth,
                eta,
                l2,
                rand,
                enc,
                group,
            ]
        )
        if phase in ["final", "refit", "submission"]:
            # Row-level parquet manifest shared with other branches; retained predictions follow this order.
            np.save(
                OUT / f"{fold}_{name}_{seed}_{trees}.npy", prediction.astype("float32")
            )
    print(
        phase,
        fold,
        name,
        seed,
        sorted(scores.items()),
        "seconds",
        round(perf_counter() - before, 1),
        flush=True,
    )
    pd.DataFrame(records, columns=RESULT_COLS).to_csv(
        SCORES, mode="a", header=not SCORES.exists(), index=False
    )
    gc.collect()


def best(search, phase):
    frame = search[search.phase.eq(phase) & search.fold.eq("T3")]
    return (
        frame.groupby("candidate", group_keys=False)
        .apply(lambda g: g.loc[g.auc.idxmax()], include_groups=False)
        .sort_values("auc", ascending=False)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", nargs="*", default=list(TRIALS))
    parser.add_argument("--finalists", type=int, default=4)
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Refit both T3-selected models for TEST (uses no test labels).",
    )
    parser.add_argument("--screen-only", action="store_true")
    parser.add_argument(
        "--controls",
        action="store_true",
        help="Remove all extras or only new ratios from the T3 winner.",
    )
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    data, offered, cats = load_data(with_test=args.submit)

    def known():
        if SCORES.is_file():
            return pd.read_csv(SCORES)
        return pd.DataFrame(columns=RESULT_COLS)

    def done(phase, fold, name, seed):
        f = known()
        return (
            (f.phase == phase)
            & (f.fold == fold)
            & (f.candidate == name)
            & (f.seed == seed)
        ).any()

    if args.controls:
        selected = pd.read_csv(OUT / "selection_T3.csv", index_col="candidate")
        name = selected.index[0]
        trees = int(selected.iloc[0].trees)
        for fold in ["T3", "V"]:
            for phase in ["base67_control", "without_new_ratios"]:
                if not done(phase, fold, name, 42):
                    fit(data, offered, cats, name, fold, phase, 42, [trees])
        return
    if args.submit:
        selected = pd.read_csv(OUT / "selection_T3.csv", index_col="candidate")
        if "TEST" not in data.block.unique():
            raise ValueError("Missing TEST projection")
        test_rows = data.loc[data.block.eq("TEST"), ["row_id"]]
        if len(test_rows) != 200000 or not test_rows.row_id.is_unique:
            raise ValueError("Invalid TEST rows")
        test_rows.to_parquet(OUT / "held_TEST.parquet", index=False)
        for name, row in selected.iterrows():
            for seed in SEEDS:
                if not done("submission", "TEST", name, seed):
                    fit(
                        data,
                        offered,
                        cats,
                        name,
                        "TEST",
                        "submission",
                        seed,
                        [int(row.trees)],
                    )
        return
    for name in args.trials:
        if not done("screen", "T3", name, 42):
            fit(data, offered, cats, name, "T3", "screen", 42, TREE_GRID)
    if args.screen_only:
        return
    ranked = best(known(), "screen")
    for name in ranked.head(args.finalists).index:
        if not done("refit", "T3", name, 42):
            fit(data, offered, cats, name, "T3", "refit", 42, FULL_GRID)
    ranked = best(known(), "refit")
    selected = ranked.head(2)
    selected.to_csv(OUT / "selection_T3.csv")
    for name, r in selected.iterrows():
        tree = int(r.trees)
        for fold, seed in [("V", 42), ("T3", 91), ("V", 91)]:
            if not done("final", fold, name, seed):
                fit(data, offered, cats, name, fold, "final", seed, [tree])
    print("Selected", list(selected.index), flush=True)


if __name__ == "__main__":
    main()
