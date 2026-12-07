"""Fit the row-only and strictly historical feature sets of the stand using the same CatBoost."""

import gc
import json
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from catboost_research import (
    CACHE,
    FOLDS,
    PROJECTION,
    RESULTS,
    TEAM,
    boosting,
    projection,
    row_digest,
    save_csv,
)
from discovery import compare, label_release
from research_stand import CUTS, RATE_FEATURES, read_impressions


# Vanya's nine scalar inputs and 23 categorical fields, with the team's native CatBoost encoding.
ROW_NUMERIC = [
    "price",
    "image_count",
    "delivery_available",
    "seller_rating",
    "seller_reviews",
    "seller_is_pro",
    "has_image",
    "history_count",
    "hour",
]
TIMELINES = [
    f"{key}_{part}"
    for key in ["user", "user_item", "session", "user_category", "item"]
    for part in ["prior_show_count", "minutes_since_last_show"]
]
LABELLED = [
    f"{key}_{part}"
    for key in ["item", "user", "user_item", "user_category"]
    for part in ["prior_click_count", "prior_ctr"]
]
BRIDGE = CACHE / "stand_bridge"


def brand_clicks():
    rows = read_impressions()
    release = label_release(rows)
    out = pd.Series(np.nan, index=rows.index, dtype="float32")
    for block, cutoff in CUTS.items():
        if block not in ["T1", "T2", "T3", "V"]:
            continue
        history = rows.loc[
            rows.t.lt(cutoff) & (release < cutoff) & rows.clicked.notna()
        ]
        by_brand = history.groupby("brand", observed=True).clicked.sum()
        target = rows.loc[rows.block.eq(block), "brand"]
        # For a known brand without any available labels, zero clicks have been observed.
        measured = (
            target.map(by_brand).astype("float32").fillna(0).where(target.notna())
        )
        out.loc[target.index] = measured
    return pd.Series(out.to_numpy(), index=rows.row_id, name="b_brand_click_count")


def add_stand_inputs(rows, extra):
    matches = extra.index.get_indexer(rows.row_id)
    if (matches < 0).any():
        raise ValueError("Stand bridge is missing source row IDs")
    for col in extra:
        rows[col] = extra[col].to_numpy(dtype="float32")[matches]
    minutes = rows.time_minute.to_numpy()
    cutoffs = np.array(list(CUTS.values()))
    starts = cutoffs[np.searchsorted(cutoffs, minutes, side="right") - 1]
    rows["minutes_from_block_start"] = (minutes - starts).astype("float32")


def run():
    projection()
    if not (CACHE / "stand.parquet").exists():
        from research_stand import run as build_stand

        build_stand()
    config = boosting.load_config(TEAM / "config/boosting.yaml")
    params = dict(config["model"], thread_count=2)
    extra = pd.read_parquet(
        CACHE / "stand.parquet", columns=["row_id", *RATE_FEATURES]
    ).set_index("row_id")
    extra = extra.join(brand_clicks(), validate="1:1")
    assert extra.index.is_unique
    BRIDGE.mkdir(parents=True, exist_ok=True)
    records = []
    for fold, (blocks, ntrain, nheld) in FOLDS.items():
        train, _, cats = boosting.configured_rows(PROJECTION, blocks, config)
        held, _, _ = boosting.configured_rows(PROJECTION, [fold], config)
        assert len(train) == ntrain and len(held) == nheld and held.row_id.is_unique
        assert train.time_minute.max() < held.time_minute.min()
        id_hash = row_digest(held.row_id)
        shared = CACHE / f"held_{fold}.parquet"
        if shared.exists():
            meta = pd.read_parquet(shared)
            assert id_hash == row_digest(meta.row_id) and np.array_equal(
                held.clicked, meta.clicked
            )
            users = meta.user_code.to_numpy()
        else:
            ids = pd.read_parquet(
                PROJECTION,
                columns=["row_id", "user_code"],
                filters=[("block", "==", fold)],
            )
            users = ids.set_index("row_id").loc[held.row_id, "user_code"].to_numpy()
        y = held.clicked.to_numpy(dtype=np.int8)
        row_features = ROW_NUMERIC + [
            c for c in config["scalar_features"] if c in cats and c != "item_id"
        ]
        history = TIMELINES + [
            "request_show_count",
            "session_prior_request_count",
            "minutes_from_block_start",
        ]
        history += LABELLED + RATE_FEATURES + ["b_brand_click_count"]
        assert (
            len(row_features) == 32
            and len(history) == 28
            and len(set(row_features + history)) == 60
        )
        add_stand_inputs(train, extra)
        add_stand_inputs(held, extra)
        report = {"row_id": held.row_id, "clicked": y, "user_code": users}
        refs = {}
        for case, cols in [("A", row_features), ("B", row_features + history)]:
            pool = boosting.make_pool(train, cols, cats, 2)
            evaluation = boosting.make_pool(held, cols, cats, 2, with_target=False)
            for seed in [42, 91]:
                path = BRIDGE / f"{fold}_{seed}_{case}.npz"
                signature = json.dumps(
                    [
                        cols,
                        params,
                        config["iterations"],
                        seed,
                        id_hash,
                        PROJECTION.stat().st_mtime_ns,
                        (CACHE / "stand.parquet").stat().st_mtime_ns,
                    ]
                )
                pred = None
                if path.exists():
                    with np.load(path) as saved:
                        if saved["signature"].item() == signature:
                            pred = saved["prediction"]
                            seconds = float(saved["seconds"])
                if pred is None:
                    start = perf_counter()
                    model = boosting.fit_fixed(
                        pool, dict(params, random_seed=seed), config["iterations"]
                    )
                    pred = model.predict_proba(evaluation, thread_count=2)[:, 1]
                    seconds = perf_counter() - start
                    assert model.tree_count_ == 157 and np.isfinite(pred).all()
                    del model
                    with path.with_suffix(".partial").open("wb") as stream:
                        np.savez(
                            stream,
                            prediction=pred,
                            seconds=seconds,
                            signature=signature,
                        )
                    path.with_suffix(".partial").replace(path)
                report[f"{case}_{seed}"] = pred
                if case == "A":
                    refs[seed] = pred
                delta, lo, hi = compare(y, refs[seed], pred, users)
                records.append(
                    dict(
                        fold=fold,
                        seed=seed,
                        model=case,
                        features=len(cols),
                        trees=157,
                        train_rows=ntrain,
                        eval_rows=nheld,
                        auc=roc_auc_score(y, pred),
                        delta_vs_A=delta,
                        ci_low=lo,
                        ci_high=hi,
                        logloss=log_loss(y, pred),
                        seconds=seconds,
                    )
                )
                save_csv(pd.DataFrame(records), RESULTS / "catboost_stand_bridge.csv")
                print(
                    f"{fold} {case} {seed}: {records[-1]['auc']:.7f}; delta {delta:+.7f}",
                    flush=True,
                )
            del pool, evaluation
        path = BRIDGE / f"held_{fold}.parquet"
        pd.DataFrame(report).to_parquet(
            path.with_suffix(".partial.parquet"), index=False
        )
        path.with_suffix(".partial.parquet").replace(path)
        del train, held
        gc.collect()


def fixed_blends():
    """Equal weights for the full model and B; compare on exactly the same ordered impressions."""
    records = []
    for fold in FOLDS:
        required = [
            CACHE / f"held_{fold}.parquet",
            *(CACHE / f"pred_{fold}_{seed}_full67.npz" for seed in (42, 91)),
        ]
        if not all(path.exists() for path in required):
            print(
                f"{fold}: full-model predictions unavailable, skipping blend.",
                flush=True,
            )
            continue
        held = pd.read_parquet(BRIDGE / f"held_{fold}.parquet")
        digest = row_digest(held.row_id)
        shared = pd.read_parquet(CACHE / f"held_{fold}.parquet")
        if digest != row_digest(shared.row_id) or not np.array_equal(
            held.clicked, shared.clicked
        ):
            raise ValueError(f"{fold}: shared validation data differ from stand bridge")
        full_preds = {}
        bridge_preds = {}
        for seed in [42, 91]:
            with np.load(CACHE / f"pred_{fold}_{seed}_full67.npz") as bundle:
                if digest not in json.loads(bundle["signature"].item()):
                    raise ValueError(
                        f"{fold}: full-model prediction signature does not match held data"
                    )
                full_preds[str(seed)] = bundle["prediction"]
            bridge_preds[str(seed)] = held[f"B_{seed}"].to_numpy()
        for predictions in [full_preds, bridge_preds]:
            predictions["mean_42_91"] = (predictions["42"] + predictions["91"]) / 2
        for seeds, full in full_preds.items():
            b = bridge_preds[seeds]
            blend = (full + b) / 2
            for name, pred in [("stand_B", b), ("half_full_half_B", blend)]:
                delta, lo, hi = compare(
                    held.clicked.to_numpy(), full, pred, held.user_code.to_numpy()
                )
                records.append(
                    dict(
                        fold=fold,
                        seeds=seeds,
                        model=name,
                        rows=len(held),
                        auc=roc_auc_score(held.clicked, pred),
                        full_auc=roc_auc_score(held.clicked, full),
                        delta_vs_full=delta,
                        ci_low=lo,
                        ci_high=hi,
                        logloss=log_loss(held.clicked, pred),
                    )
                )
    if records:
        save_csv(pd.DataFrame(records), RESULTS / "catboost_stand_bridge_blend.csv")


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        run()
        fixed_blends()
