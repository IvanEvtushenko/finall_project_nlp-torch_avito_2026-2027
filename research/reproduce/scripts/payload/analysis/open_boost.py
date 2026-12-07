"""Chronological boosting comparison: LightGBM, XGBoost and sklearn histogram trees.

Screen feature sets, model capacity and tree count using T3 only. For each engine,
score the two highest T3 settings with different recipes on V, without reselecting
iterations there. Probabilities include row_id in the canonical validation order.
"""

import argparse
import gc
import json
import os
from pathlib import Path
from time import perf_counter

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, log_loss
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/research_cache"
OUT = CACHE / "open_boost"
RESULTS = ROOT / "results"
TEAM = ROOT / "sources/github/modeling"
BLOCKS = {"T1": 960, "T2": 1440, "T3": 2400, "V": 2880, "TEST": 3840}
ALGORITHM_SEED = 42
CHECKPOINTS = [40, 80, 140, 220, 320]
BASE = yaml.safe_load((TEAM / "config/boosting.yaml").read_text())["scalar_features"]
ROW_NUM = BASE[:9]
ATTRIBUTES = BASE[9:32]
TIMELINES = [
    s for s in BASE if s.endswith(("_prior_show_count", "_minutes_since_last_show"))
]
PRIOR = [
    f"{k}_prior_{suffix}"
    for k in ("item", "user", "user_item", "user_category")
    for suffix in ("ctr", "click_count")
]
LABEL_RATES = [
    f"b_{key}_labels_per_hour" for key in ("item", "user", "pair", "ucat", "brand")
]
B60 = [
    *ROW_NUM,
    *ATTRIBUTES,
    *TIMELINES,
    "request_show_count",
    "session_prior_request_count",
    "minutes_from_block_start",
    *PRIOR,
    *LABEL_RATES,
    "b_brand_ctr",
    "b_brand_click_count",
]
LOCAL = {
    "context": [
        "prev_rows",
        "prev_requests",
        "prev_category_share",
        "prev_pair_seen",
        "hist_price_n",
        "hist_price_log_ratio",
        "peer_price_n",
        "peer_price_log_ratio",
        "subcat_ctr",
        "subcat_price_ctr",
        "subcat_delivery_ctr",
        "peer_repeat_share",
        "peer_fast_repeat_share",
    ],
    "profiles": [
        "text_view_mean",
        "image_view_mean",
        "text_unique_max",
        "image_unique_max",
        "text_unique_n",
        "image_unique_n",
    ],
    "stand": [
        *LABEL_RATES,
        "b_brand_ctr",
        "item_subcat_recent_share",
        "item_subcat_pop_lift",
    ],
}
RATIOS = {
    "category_share_user": ("user_category_prior_show_count", "user_prior_show_count"),
    "pair_share_user": ("user_item_prior_show_count", "user_prior_show_count"),
    "session_request_density": ("session_prior_request_count", "session_age_minutes"),
    "category_share_history": ("history_same_category_count", "history_count"),
    "item_share_history": ("history_same_item_count", "history_count"),
    "brand_share_history": ("history_same_brand_category_count", "history_count"),
}
LEAN = [s for s in BASE if s not in {*ATTRIBUTES, "item_id"}] + [
    "category",
    "subcategory",
    "brand",
    "item_id",
    "prev_requests",
    "prev_rows",
    "prev_pair_seen",
    "text_view_mean",
    "image_view_mean",
    "hist_price_log_ratio",
    *RATIOS,
]
JOINT = list(
    dict.fromkeys(
        [*BASE, *B60, *(s for names in LOCAL.values() for s in names), *RATIOS]
    )
)
SETS = {"B60": B60, "base": BASE, "lean": LEAN, "joint": JOINT}
# Matched-hour weighting is specified before scoring V and uses no held labels.
# Short/long/exact are tree-capacity choices, not feature-selection thresholds.
ARMS = {
    "hgb_B60": ("hgb", "B60", 63, 100, False),
    "lgb_base": ("lgb", "base", 31, 160, False),
    "xgb_lean": ("xgb", "lean", 5, 28, False),
    "lgb_B60": ("lgb", "B60", 31, 160, False),
    "lgb_joint": ("lgb", "joint", 31, 160, False),
    "lgb_lean_even": ("lgb", "lean", 15, 250, True),
    "xgb_joint": ("xgb", "joint", 7, 45, False),
    "hgb_joint": ("hgb", "joint", 23, 140, False),
    "lgb_joint_big": ("lgb", "joint", 63, 180, False),
    "xgb_B60": ("xgb", "B60", 4, 35, False),
    "lgb_joint_even": ("lgb", "joint", 23, 200, True),
}
FIRST_SCREEN = tuple(ARMS)

# This follow-up search was specified after reading T3 and before comparing its V
# results. All features have a point-in-time definition in the referenced scripts.
EXTRA = {
    "open_context/features.parquet": [
        "pair_last_min_rows",
        "pair_last_min_requests",
        "pair_last_min_smallest",
        "session_last_min_requests",
        "session_last_min_smallest",
        "session_last_min_largest",
        "session_last_size_difference",
        "item_past_share_quick",
        "item_past_share_same_min_pair",
        "item_past_share_single",
        "item_past_share_ever_repeat",
        "device_past_share_quick",
        "device_past_share_same_min_pair",
        "device_past_share_single",
        "device_past_share_ever_repeat",
        "user_category_past_share_quick",
        "user_category_past_share_same_min_pair",
        "user_category_past_share_single",
        "user_category_past_share_ever_repeat",
        "context_ctr_place",
        "context_ctr_item_shape",
        "context_ctr_item_state",
        "context_ctr_intent",
        "context_ctr_newness",
        "request_single_share_contrast",
    ],
    "open_context/extra.parquet": [
        "profile_subcategory_prior_share",
        "profile_brand_prior_share",
        "profile_price_tier_prior_share",
        "peer_item_prior_ctr_gap",
        "peer_item_prior_show_count_gap",
    ],
    "open_history/features.parquet": [
        "hc_unique",
        "hc_days",
        "hc_last5",
        "hs_last5",
        "hi_best_rank",
        "graph_pop_vs_recent",
        "graph_item_users",
        "graph_cos_max",
        "graph_co_sum",
        "hs_share",
        "hb_share",
        "h_active_days",
    ],
    "open_history/graph_propagation.parquet": [
        "nbr_blend_item_ctr",
        "nbr_ctr",
        "hist_pop_per_exposure",
        "hist_vs_subcat_share",
    ],
    "open_feedback/features.parquet": [
        "item_credit_0",
        "item_return_0",
        "item_simultaneous_0",
        "item_credit_180",
        "item_return_180",
        "user_credit_0",
        "user_return_0",
        "session_credit_0",
        "session_simultaneous_0",
        "usercat_credit_0",
        "pair_credit_0",
        "item_slate_return_0",
        "subcat_slate_credit_180",
        "subcat_slate_simultaneous_720",
    ],
}
EXTRA_NAMES = [c for part in EXTRA.values() for c in part]
SETS["expanded"] = JOINT + EXTRA_NAMES
SETS["lean_expanded"] = LEAN + EXTRA_NAMES
SETS["context_graph"] = JOINT + [
    c for fn, part in EXTRA.items() if "feedback" not in fn for c in part
]
ARMS.update(
    {
        "xgb_expanded5": ("xgb", "expanded", 5, 28, False),
        "xgb_expanded7": ("xgb", "expanded", 7, 45, False),
        "xgb_graph_context": ("xgb", "context_graph", 6, 32, False),
        "xgb_rank_global": ("xgb_rank", "expanded", 5, 28, False),
        "xgb_rank_lean": ("xgb_rank", "lean_expanded", 7, 40, False),
        "lgb_expanded": ("lgb", "expanded", 31, 160, False),
        "lgb_expanded_shallow": ("lgb", "lean_expanded", 15, 250, False),
        "hgb_expanded": ("hgb", "lean_expanded", 31, 150, False),
    }
)
SECOND_SCREEN = tuple(ARMS)

# This final capacity/frequency-vs-native-category comparison was specified
# from the first expanded T3 screen. Its V predictions never steer the search.
SETS["expanded_no_clock"] = [
    c
    for c in SETS["expanded"]
    if c not in {"hour", "minutes_from_block_start", *LABEL_RATES}
]
EXTRA_ARMS = {
    "xgb_native6": ("xgb", "expanded", 6, 32, False),
    "xgb_native8": ("xgb", "expanded", 8, 48, False),
    "xgb_noclock": ("xgb", "expanded_no_clock", 7, 45, False),
    "xgb_reg_deep": ("xgb", "expanded", 9, 110, False),
}
LAST_NEIGHBORS = {
    "xgb_reg7_smooth": ("xgb", "expanded", 7, 45, False),
    "xgb_reg10": ("xgb", "expanded", 10, 90, False),
    "xgb_reg12_smooth": ("xgb", "expanded", 12, 150, False),
}
EXTRA_ARMS.update(LAST_NEIGHBORS)
ARMS.update(EXTRA_ARMS)


def prepare_extra(test=False):
    dest = OUT / "test_inputs" if test else OUT
    if (dest / "extra.json").exists():
        assert json.loads((dest / "extra.json").read_text()) == EXTRA_NAMES
        return
    proj = CACHE / "open_projection/TEST.parquet" if test else CACHE / "full67.parquet"
    meta = pq.read_table(proj, columns=["row_id", "time_minute"])
    order = np.argsort(meta["time_minute"].to_numpy(), kind="stable")
    ids = meta["row_id"].take(order)
    mat = np.lib.format.open_memmap(
        dest / "extra.npy",
        mode="w+",
        dtype="float32",
        shape=(len(ids), len(EXTRA_NAMES)),
        fortran_order=True,
    )
    for filename, names in EXTRA.items():
        tab = pq.read_table(CACHE / filename, columns=["row_id", *names])
        idx = pc.index_in(ids, value_set=tab["row_id"])
        assert idx.null_count == 0
        for c in names:
            mat[:, EXTRA_NAMES.index(c)] = pc.take(tab[c], idx).to_numpy()
        del tab
    mat.flush()
    (dest / "extra.json").write_text(json.dumps(EXTRA_NAMES))


def get_matrix(dest, cols, a, b):
    # Copy once into the final row-major representation, keeping disk-backed
    # source matrices and avoiding simultaneous full-sized numpy temporaries.
    base = np.load(dest / "matrix.npy", mmap_mode="r")
    addon = None
    if any(c in EXTRA_NAMES for c in cols):
        prepare_extra(dest.name == "test_inputs")
        addon = np.load(dest / "extra.npy", mmap_mode="r")
    mat = np.empty((b - a, len(cols)), dtype=np.float32)
    for ix, c in enumerate(cols):
        mat[:, ix] = (
            addon[a:b, EXTRA_NAMES.index(c)]
            if c in EXTRA_NAMES
            else base[a:b, JOINT.index(c)]
        )
    return mat


def save_frame(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial" + path.suffix)
    if path.suffix == ".csv":
        frame.to_csv(tmp, index=False)
    else:
        frame.to_parquet(tmp, index=False)
    tmp.replace(path)


def prepare(test=False):
    dest = OUT / "test_inputs" if test else OUT
    dest.mkdir(exist_ok=True)
    projection = (
        CACHE / "open_projection/TEST.parquet" if test else CACHE / "full67.parquet"
    )
    meta = pq.read_table(
        projection, columns=["row_id", "block", "time_minute", "clicked"]
    )
    order = np.argsort(meta["time_minute"].to_numpy(), kind="stable")
    meta = meta.take(order).combine_chunks()
    target = meta["row_id"]
    positions = {}
    for filename, names in LOCAL.items():
        key = pq.read_table(CACHE / (filename + ".parquet"), columns=["row_id"])[
            "row_id"
        ]
        ix = pc.index_in(target, value_set=key).combine_chunks()
        if ix.null_count:
            raise ValueError(f"{filename} lacks impression identifiers")
        positions[filename] = ix
    times = meta["time_minute"].to_numpy()
    boundaries = np.array(list(BLOCKS.values()))
    bi = np.searchsorted(boundaries, times, side="right") - 1
    assert (bi >= 0).all()
    if test:
        assert (bi == list(BLOCKS).index("TEST")).all() and len(meta) == 200000
        save_frame(pd.DataFrame({"row_id": target.to_numpy()}), dest / "rows.parquet")
    else:
        assert (times < BLOCKS["TEST"]).all()
    for block in [] if test else ["T3", "V"]:
        check = pq.read_table(
            CACHE / f"held_{block}.parquet", columns=["row_id", "clicked"]
        )
        i = list(BLOCKS).index(block)
        a = meta.filter(bi == i)
        assert a["row_id"].equals(check["row_id"])
        assert np.array_equal(a["clicked"].to_numpy(), check["clicked"].to_numpy())
    rows = len(meta)
    matrix = np.lib.format.open_memmap(
        dest / "matrix.npy",
        mode="w+",
        dtype="float32",
        shape=(rows, len(JOINT)),
        fortran_order=True,
    )
    cat_cols = set(ATTRIBUTES) | {"item_id"}
    # Ranks are fit exclusively on warm-up T0. Unknown categories remain missing.
    warm = pq.read_table(
        ROOT / "data/train.parquet",
        columns=sorted(cat_cols),
        filters=[("day_index", "==", 0), ("hour", "<", 16)],
    )
    idx = {c: i for i, c in enumerate(JOINT)}
    for c in BASE:
        col = pq.read_table(projection, columns=[c])[c]
        if c in cat_cols:
            counts = warm[c].value_counts().to_pandas()
            counts = pd.DataFrame(counts.tolist()).dropna(subset=["values"])
            counts = counts.sort_values(["counts", "values"], ascending=[False, True])
            col = pc.index_in(
                col, value_set=pa.array(counts["values"], type=pa.string())
            )
            col = pc.cast(col, pa.float32())
        matrix[:, idx[c]] = col.to_numpy()[order]
    del warm
    for filename, names in LOCAL.items():
        part = pq.read_table(CACHE / (filename + ".parquet"), columns=names)
        for c in names:
            matrix[:, idx[c]] = pc.take(part[c], positions[filename]).to_numpy()
        del part
    matrix[:, idx["minutes_from_block_start"]] = times - boundaries[bi]
    # Invert the strict stand's published smoothed brand proportion to reconstruct
    # the integer number of released clicks. This uses exactly its past-only prior.
    priors = (
        pd.read_csv(RESULTS / "label_coverage.csv")
        .query("label_available")
        .set_index("target_block")
        .ctr
    )
    sizes = np.rint(
        matrix[:, idx["b_brand_labels_per_hour"]].astype("float64")
        * boundaries[bi]
        / 60
    )
    rates = matrix[:, idx["b_brand_ctr"]].astype("float64")
    past_clicks = rates * (50 + sizes) - 50 * priors.loc[list(BLOCKS)].to_numpy()[bi]
    assert np.nanmax(np.abs(past_clicks - np.rint(past_clicks))) < 0.1
    matrix[:, idx["b_brand_click_count"]] = np.rint(past_clicks)
    for c, (num, den) in RATIOS.items():
        numerator = matrix[:, idx[num]]
        denominator = matrix[:, idx[den]]
        matrix[:, idx[c]] = numerator / (1.0 + denominator)
    matrix.flush()
    np.save(dest / "block.npy", bi.astype("int8"))
    if not test:
        np.save(dest / "labels.npy", meta["clicked"].to_numpy().astype("int8"))
    (dest / "matrix.json").write_text(json.dumps(JOINT))
    print("prepared", matrix.shape, flush=True)


def fit(arm, fold, limits, seed=ALGORITHM_SEED, prediction_name=None):
    engine, group, depth, min_leaf, reweight = ARMS[arm]
    prediction_name = prediction_name or arm
    cols = SETS[group]
    names = json.loads((OUT / "matrix.json").read_text())
    block = np.load(OUT / "block.npy")
    labels = np.load(OUT / "labels.npy")
    b = list(BLOCKS).index(fold)
    assert np.all(np.diff(block) >= 0)
    start, stop = np.searchsorted(block, [b, b + 1])
    assert names == JOINT
    x = get_matrix(OUT, cols, 0, start)
    if fold == "TEST":
        test = np.load(OUT / "test_inputs/matrix.npy", mmap_mode="r")
        xval = get_matrix(OUT / "test_inputs", cols, 0, len(test))
        ref = pd.read_parquet(OUT / "test_inputs/rows.parquet", columns=["row_id"])
    else:
        xval = get_matrix(OUT, cols, start, stop)
        ref = pd.read_parquet(CACHE / f"held_{fold}.parquet", columns=["row_id"])
    y = labels[:start]
    same_shift = block[:start] % 2 == b % 2
    weights = None
    if reweight:
        weights = np.where(same_shift, 1.8, 0.65)
        weights /= weights.mean()
    ntrees = max(limits)
    t0 = perf_counter()
    if engine == "lgb":
        import lightgbm as lgb

        params = dict(
            objective="binary",
            metric="auc",
            num_leaves=depth,
            min_data_in_leaf=min_leaf,
            learning_rate=0.055,
            lambda_l2=4,
            max_bin=127,
            feature_fraction=0.9,
            verbosity=-1,
            seed=seed,
            num_threads=2,
            force_col_wise=True,
        )
        cats = [i for i, c in enumerate(cols) if c in ATTRIBUTES]
        ds = lgb.Dataset(
            x,
            y,
            weight=weights,
            categorical_feature=cats,
            params={"max_bin": 127},
            free_raw_data=True,
        )
        model = lgb.train(params, ds, num_boost_round=ntrees)
        yield_scores = (
            (n, model.predict(xval, num_iteration=n, num_threads=2)) for n in limits
        )
    elif engine in ("xgb", "xgb_rank"):
        import xgboost as xgb

        rank = engine == "xgb_rank"
        options = {}
        if arm.startswith("xgb_native"):
            options["feature_types"] = ["c" if c in ATTRIBUTES else "q" for c in cols]
        if rank:
            # Comparing only items in the same actual request would discard most
            # mixed-label pairs. Random groups approximate globally sampled pairs.
            perm = np.random.default_rng(seed).permutation(len(y))
            x, y = x[perm], y[perm]
            options["qid"] = np.arange(len(y), dtype=np.int32) // 128
        train = xgb.QuantileDMatrix(
            x, y, weight=weights, max_bin=127, nthread=2, **options
        )
        val = xgb.QuantileDMatrix(
            xval,
            ref=train,
            max_bin=127,
            nthread=2,
            feature_types=options.get("feature_types"),
        )
        params = dict(
            objective="rank:pairwise" if rank else "binary:logistic",
            tree_method="hist",
            max_bin=127,
            max_depth=depth,
            min_child_weight=min_leaf,
            eta=0.075,
            subsample=0.85,
            colsample_bytree=0.88,
            reg_lambda=6,
            nthread=2,
            seed=seed,
        )
        if arm.startswith("xgb_reg"):
            params.update(
                eta=0.055, reg_lambda=35, reg_alpha=0.6, colsample_bytree=0.72
            )
        if arm in ("xgb_reg7_smooth", "xgb_reg12_smooth"):
            params.update(
                eta=0.045, reg_lambda=80, reg_alpha=1.5, colsample_bytree=0.60
            )
        if arm == "xgb_reg10":
            params.update(eta=0.05, reg_lambda=45, colsample_bytree=0.64)
        if rank:
            params.update(
                lambdarank_pair_method="mean", lambdarank_num_pair_per_sample=4
            )
        model = xgb.train(params, train, num_boost_round=ntrees)

        def xgb_predictions():
            if rank:
                sample = np.random.default_rng(770).choice(
                    len(y), size=45000, replace=False
                )
                calibration = xgb.QuantileDMatrix(
                    x[sample], ref=train, max_bin=127, nthread=2
                )
            for n in limits:
                q = model.predict(val, iteration_range=(0, n))
                if rank:
                    z = model.predict(calibration, iteration_range=(0, n))
                    clf = LogisticRegression(C=1000).fit(z.reshape(-1, 1), y[sample])
                    q = clf.predict_proba(q.reshape(-1, 1))[:, 1]
                yield n, q

        yield_scores = xgb_predictions()
    else:
        # Match stand's splitting geometry. Externally select the number of trees
        # on T3 rather than its random internal validation_fraction.
        model = HistGradientBoostingClassifier(
            learning_rate=0.055,
            max_leaf_nodes=depth,
            min_samples_leaf=min_leaf,
            l2_regularization=1.0,
            early_stopping=False,
            max_bins=127,
            max_iter=ntrees,
            random_state=seed,
        )
        model.fit(x, y, sample_weight=weights)
        yield_scores = (
            (n, p[:, 1])
            for n, p in enumerate(model.staged_predict_proba(xval), 1)
            if n in limits
        )
    scores = []
    best = None
    for trees, pred in yield_scores:
        pred = np.asarray(pred, dtype="float64")
        assert pred.shape == (len(ref),) and np.isfinite(pred).all()
        if fold == "TEST":
            assert len(limits) == 1
            ref["probability"] = pred
            save_frame(ref, OUT / f"{prediction_name}_{fold}.parquet")
            print(
                f"{prediction_name} TEST, {trees} trees, {perf_counter() - t0:.1f}s",
                flush=True,
            )
            return []
        auc = roc_auc_score(labels[start:stop], pred)
        scores.append(
            dict(
                arm=arm,
                engine=engine,
                feature_set=group,
                n_features=len(cols),
                fold=fold,
                trees=trees,
                auc=auc,
                logloss=log_loss(labels[start:stop], pred),
                train_rows=start,
                held_rows=len(ref),
                seed=seed,
                shift_weights=reweight,
                fit_and_evaluation_seconds=perf_counter() - t0,
            )
        )
        if best is None or auc > best[0]:
            best = (auc, trees, pred.copy())
    assert len(scores) == len(limits)
    if fold == "V":
        assert len(limits) == 1
    ref["probability"] = best[2]
    save_frame(ref, OUT / f"{prediction_name}_{fold}.parquet")
    print(
        f"{prediction_name} {fold} best {best[0]:.7f} {best[1]} trees, {perf_counter() - t0:.1f}s",
        flush=True,
    )
    return scores


def evaluate_ablation():
    """Fixed-budget paired refits removing one externally authored family at a time."""
    import itertools
    from discovery import compare

    out = RESULTS / "open_boost_ablation.csv"
    records = pd.read_csv(out).to_dict("records") if out.exists() else []
    ref = pd.read_csv(RESULTS / "open_boost_runs.csv")
    families = {
        "context": ["open_context/features.parquet", "open_context/extra.parquet"],
        "history_graph": [
            "open_history/features.parquet",
            "open_history/graph_propagation.parquet",
        ],
        "feedback": ["open_feedback/features.parquet"],
        "all_new": list(EXTRA),
    }
    for family, fold in itertools.product(families, ["T3", "V"]):
        arm = "xgb_reg_without_" + family
        if any(r["arm"] == arm and r["fold"] == fold for r in records):
            continue
        removed = {c for path in families[family] for c in EXTRA[path]}
        SETS[arm] = [c for c in SETS["expanded"] if c not in removed]
        ARMS[arm] = ("xgb", arm, 9, 110, False)
        with threadpool_limits(limits=2):
            (new,) = fit(arm, fold, [220])
        original = ref[
            (ref.arm == "xgb_reg_deep") & (ref.fold == fold) & (ref.trees == 220)
        ]
        assert len(original) == 1
        new.update(
            reference="xgb_reg_deep",
            removed_group=family,
            removed_columns=len(removed),
            delta_vs_full=new["auc"] - original.auc.item(),
        )
        records.append(new)
        save_frame(pd.DataFrame(records), out)
        gc.collect()
    for r in records:
        fold = r["fold"]
        rows = pd.read_parquet(CACHE / f"held_{fold}.parquet")
        base = pd.read_parquet(OUT / f"xgb_reg_deep_{fold}.parquet")
        reduced = pd.read_parquet(OUT / f"{r['arm']}_{fold}.parquet")
        assert base.row_id.equals(rows.row_id) and reduced.row_id.equals(rows.row_id)
        delta, low, high = compare(
            rows.clicked.to_numpy(),
            base.probability.to_numpy(),
            reduced.probability.to_numpy(),
            rows.user_code.to_numpy(),
        )
        assert abs(delta - r["delta_vs_full"]) < 1e-10
        r.update(ci_low=low, ci_high=high)
    save_frame(pd.DataFrame(records), out)


def seed_average(selected):
    """Mean of the T3-selected pointwise XGBoost fitted with seeds 42 and 91."""
    from discovery import compare

    top = selected.query("engine == 'xgb'").sort_values("auc", ascending=False).iloc[0]
    arm, trees = top.arm, int(top.trees)
    record = dict(name=arm + "_seedmean", family="xgb")
    checks = []
    for fold in ("T3", "V", "TEST"):
        alt = f"{arm}_seed91"
        altpath = OUT / f"{alt}_{fold}.parquet"
        if not altpath.exists():
            with threadpool_limits(limits=2):
                fit(arm, fold, [trees], seed=91, prediction_name=alt)
        first = pd.read_parquet(OUT / f"{arm}_{fold}.parquet")
        second = pd.read_parquet(altpath)
        assert first.row_id.equals(second.row_id)
        averaged = first.assign(
            probability=(first.probability + second.probability) / 2
        )
        artifact = OUT / f"{record['name']}_{fold}.parquet"
        save_frame(averaged, artifact)
        record[fold] = str(artifact.relative_to(ROOT))
        if fold != "TEST":
            rows = pd.read_parquet(CACHE / f"held_{fold}.parquet")
            assert rows.row_id.equals(averaged.row_id)
            delta, lower, upper = compare(
                rows.clicked.to_numpy(),
                first.probability.to_numpy(),
                averaged.probability.to_numpy(),
                rows.user_code.to_numpy(),
            )
            checks.append(
                dict(
                    arm=arm,
                    fold=fold,
                    trees=trees,
                    auc_seed42=roc_auc_score(rows.clicked, first.probability),
                    auc_seed91=roc_auc_score(rows.clicked, second.probability),
                    auc_mean=roc_auc_score(rows.clicked, averaged.probability),
                    delta_vs_42=delta,
                    ci_low=lower,
                    ci_high=upper,
                )
            )
            save_frame(pd.DataFrame(checks), RESULTS / "open_boost_seedmean.csv")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=["all", "prepare", "search", "capacity", "validate", "test", "ablate"],
        default="all",
    )
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.phase == "prepare" or not (OUT / "matrix.json").exists():
        prepare()
    if args.phase == "prepare":
        return
    if args.phase == "ablate":
        evaluate_ablation()
        return
    path = RESULTS / "open_boost_runs.csv"
    records = pd.read_csv(path).to_dict("records") if path.exists() else []
    capacity_file = RESULTS / "open_boost_capacity.csv"
    if args.phase == "capacity":
        capacity = (
            pd.read_csv(capacity_file).to_dict("records")
            if capacity_file.exists()
            else []
        )
        for arm in EXTRA_ARMS:
            if (OUT / f"{arm}_T3.parquet").exists() and any(
                r["arm"] == arm for r in capacity
            ):
                continue
            with threadpool_limits(limits=2):
                capacity += fit(
                    arm,
                    "T3",
                    [80, 140, 220, 320, 480] if arm in LAST_NEIGHBORS else CHECKPOINTS,
                )
            save_frame(pd.DataFrame(capacity), capacity_file)
        return
    if capacity_file.exists():
        records = (
            pd.concat([pd.DataFrame(records), pd.read_csv(capacity_file)])
            .drop_duplicates(["arm", "fold", "trees"])
            .to_dict("records")
        )
        save_frame(pd.DataFrame(records), path)
    if args.phase in ("all", "search"):
        for arm in ARMS:
            if (OUT / f"{arm}_T3.parquet").exists() and any(
                r["arm"] == arm and r["fold"] == "T3" for r in records
            ):
                continue
            with threadpool_limits(limits=2):
                new = fit(
                    arm,
                    "T3",
                    [80, 140, 220, 320, 480] if arm in LAST_NEIGHBORS else CHECKPOINTS,
                )
            records += new
            save_frame(pd.DataFrame(records), path)
            gc.collect()

    if args.phase in ("all", "validate"):
        search = pd.DataFrame(records).query("fold == 'T3'")
        assert set(search.arm) == set(ARMS)
        best = search.sort_values(
            ["auc", "trees"], ascending=[False, True]
        ).drop_duplicates("arm")
        selected = best.groupby("engine", sort=False).head(2)
        # Preserve the first-stage HGB and the first regularized XGB reference.
        selected = pd.concat(
            [selected, best.loc[best.arm.isin(["hgb_joint", "xgb_reg_deep"])]]
        ).drop_duplicates("arm")
        save_frame(selected, RESULTS / "open_boost_selection.csv")
        # Older screens are retained so the original transfer checks can also be
        # reproduced in a clean run. Final nominees use the complete T3 screen.
        screens = [
            best.loc[best.arm.isin(arms)].groupby("engine", sort=False).head(2)
            for arms in (FIRST_SCREEN, SECOND_SCREEN)
        ]
        for r in pd.concat([selected, *screens]).drop_duplicates("arm").itertuples():
            if (OUT / f"{r.arm}_V.parquet").exists() and any(
                x["arm"] == r.arm and x["fold"] == "V" for x in records
            ):
                continue
            with threadpool_limits(limits=2):
                new = fit(r.arm, "V", [int(r.trees)])
            records += new
            save_frame(pd.DataFrame(records), path)
            gc.collect()

    if args.phase in ("all", "test"):
        if not (OUT / "test_inputs/matrix.json").exists():
            prepare(test=True)
        selected = pd.read_csv(RESULTS / "open_boost_selection.csv")
        for r in selected.itertuples():
            if not (OUT / f"{r.arm}_TEST.parquet").exists():
                with threadpool_limits(limits=2):
                    fit(r.arm, "TEST", [int(r.trees)])
            gc.collect()
        nominees = [seed_average(selected)]
        for r in selected.itertuples():
            record = dict(
                name=r.arm, family="xgb" if r.engine == "xgb_rank" else r.engine
            )
            for block in ("T3", "V", "TEST"):
                artifact = OUT / f"{r.arm}_{block}.parquet"
                assert artifact.exists()
                record[block] = str(artifact.relative_to(ROOT))
            nominees.append(record)
        manifest = OUT / "nominees.json"
        pending = OUT / "nominees.partial.json"
        pending.write_text(json.dumps(nominees, indent=2))
        pending.replace(manifest)
        audit_nominees(nominees)
        if args.phase == "all":
            evaluate_ablation()


def audit_nominees(nominees):
    """Compare finalists to the original six-model blend on exactly the same rows."""
    from discovery import compare

    audits = []
    for block in ("T3", "V"):
        rows = pd.read_parquet(CACHE / f"held_{block}.parquet")
        base = np.mean(
            [
                np.load(CACHE / f"pred_{block}_{seed}_{group}.npz")["prediction"]
                for group in ("full67", "mean_views", "prev")
                for seed in (42, 91)
            ],
            axis=0,
        )
        for model in nominees:
            forecast = pd.read_parquet(ROOT / model[block])
            assert forecast.row_id.equals(rows.row_id)
            delta, lower, upper = compare(
                rows.clicked.to_numpy(),
                base,
                forecast.probability.to_numpy(),
                rows.user_code.to_numpy(),
            )
            audits.append(
                dict(
                    arm=model["name"],
                    fold=block,
                    baseline="old_six",
                    auc=roc_auc_score(rows.clicked, forecast.probability),
                    reference_auc=roc_auc_score(rows.clicked, base),
                    delta=delta,
                    ci_low=lower,
                    ci_high=upper,
                )
            )
    sample = pd.read_csv(ROOT / "data/sample_submission.csv", usecols=["row_id"])
    for model in nominees:
        prediction = pd.read_parquet(ROOT / model["TEST"])
        assert prediction.row_id.is_unique and len(prediction) == len(sample)
        assert pd.Index(prediction.row_id).get_indexer(sample.row_id).min() >= 0
        assert (
            np.isfinite(prediction.probability).all()
            and prediction.probability.between(0, 1).all()
        )
    save_frame(pd.DataFrame(audits), RESULTS / "open_boost_final.csv")


if __name__ == "__main__":
    main()
