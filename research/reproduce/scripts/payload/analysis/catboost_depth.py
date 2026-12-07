"""Change only tree depth on the full CatBoost table. Choose the tree count on T3."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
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
from discovery import compare

CHECKPOINTS = (157, 300, 450)
SEEDS = (42, 91)
THREADS = 2


def baseline_prediction(config, seed, row_hash, fold, train_pool, holdout_pool):
    path = CACHE / f"pred_{fold}_{seed}_full67.npz"
    if path.exists():
        with np.load(path) as archive:
            signature = json.loads(archive["signature"].item())
            expected = [
                config["scalar_features"],
                config["model"],
                config["iterations"],
                seed,
                row_hash,
                PROJECTION.stat().st_mtime_ns,
            ]
            if signature == expected:
                return archive["prediction"]
    params = dict(config["model"], random_seed=seed, thread_count=THREADS)
    model = boosting.fit_fixed(train_pool, params, config["iterations"])
    return model.predict_proba(holdout_pool, thread_count=THREADS)[:, 1]


def fit_fold(fold, config, directory):
    blocks, train_count, holdout_count = FOLDS[fold]
    train_rows, columns, categories = boosting.configured_rows(
        PROJECTION, blocks, config
    )
    holdout_rows, _, _ = boosting.configured_rows(PROJECTION, [fold], config)
    assert (
        len(columns) == 67
        and len(train_rows) == train_count
        and len(holdout_rows) == holdout_count
    )
    assert train_rows.time_minute.max() < holdout_rows.time_minute.min()
    assert holdout_rows.row_id.is_unique and train_rows.row_id.is_unique
    user_map = pd.read_parquet(
        PROJECTION, columns=["row_id", "user_code"], filters=[("block", "==", fold)]
    ).set_index("row_id")
    users = user_map.loc[holdout_rows.row_id, "user_code"].to_numpy()
    y = holdout_rows.clicked.to_numpy(dtype=np.int8)
    row_hash = row_digest(holdout_rows.row_id)
    manifest = CACHE / f"held_{fold}.parquet"
    if manifest.exists():
        assert (
            row_digest(pd.read_parquet(manifest, columns=["row_id"]).row_id) == row_hash
        )
    val_pool = boosting.make_pool(
        holdout_rows, columns, categories, THREADS, with_target=False
    )
    train_pool = boosting.make_pool(train_rows, columns, categories, THREADS)
    del train_rows, holdout_rows
    records = []
    for seed in SEEDS:
        baseline = baseline_prediction(
            config, seed, row_hash, fold, train_pool, val_pool
        )
        assert np.isfinite(baseline).all() and len(baseline) == len(y)
        np.save(directory / f"base_{seed}.npy", baseline)
        base_auc = roc_auc_score(y, baseline)
        common = dict(
            fold=fold,
            seed=seed,
            train_rows=train_count,
            eval_rows=holdout_count,
            features=len(columns),
            baseline_auc=base_auc,
            row_digest=row_hash,
        )
        records.append(
            dict(
                **common,
                model="base_depth9",
                trees=config["iterations"],
                auc=base_auc,
                delta=0.0,
                ci_low=0.0,
                ci_high=0.0,
            )
        )
        params = dict(config["model"], depth=6, thread_count=THREADS, random_seed=seed)
        model = boosting.fit_fixed(train_pool, params, max(CHECKPOINTS))
        assert model.tree_count_ == max(CHECKPOINTS)
        for trees in CHECKPOINTS:
            p = model.predict_proba(val_pool, ntree_end=trees, thread_count=THREADS)[
                :, 1
            ]
            assert len(p) == len(y) and np.isfinite(p).all()
            np.save(directory / f"depth6_{seed}_{trees}.npy", p)
            delta, lower, upper = compare(y, baseline, p, users)
            records.append(
                dict(
                    **common,
                    model="depth6",
                    trees=trees,
                    auc=roc_auc_score(y, p),
                    delta=delta,
                    ci_low=lower,
                    ci_high=upper,
                )
            )
        print(
            f"{fold} depth 6 seed {seed}: "
            + ", ".join(
                f"{r['trees']} trees -> {r['auc']:.8f}"
                for r in records
                if r["seed"] == seed and r["model"] == "depth6"
            ),
            flush=True,
        )
    return pd.DataFrame(records), y, users


def record_selected(fold, directory, frame, selected, target, users):
    frame["selected_depth6"] = frame.model.eq("depth6") & frame.trees.eq(selected)
    frame["selected_trees_on_t3"] = selected
    blends = []
    for seed in SEEDS:
        p = np.load(directory / f"depth6_{seed}_{selected}.npy")
        path = CACHE / f"depth_{fold}_{seed}.npy"
        with path.with_suffix(".partial").open("wb") as stream:
            np.save(stream, p)
        path.with_suffix(".partial").replace(path)
        base = np.load(directory / f"base_{seed}.npy")
        mixture = (base + p) / 2
        delta, lo, hi = compare(target, base, mixture, users)
        row = frame.loc[frame.seed.eq(seed) & frame.selected_depth6].iloc[0].to_dict()
        row.update(
            model="blend_base_depth6_50_50",
            auc=roc_auc_score(target, mixture),
            delta=delta,
            ci_low=lo,
            ci_high=hi,
            selected_depth6=False,
        )
        blends.append(row)
    return pd.concat([frame, pd.DataFrame(blends)], ignore_index=True)


def run():
    config = boosting.load_config(TEAM / "config/boosting.yaml")
    assert config["model"]["depth"] == 9 and config["iterations"] == 157
    projection()
    parts = []
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for fold in ("T3", "V"):
            frame, target, users = fit_fold(fold, config, directory)
            if fold == "T3":
                scores = frame.loc[frame.model.eq("depth6")].groupby("trees").auc.mean()
                selected = int(scores.idxmax())
                print(
                    f"Frozen before V: depth 6, {selected} trees by mean T3 ROC-AUC",
                    flush=True,
                )
            parts.append(
                record_selected(fold, directory, frame, selected, target, users)
            )
    save_csv(pd.concat(parts, ignore_index=True), RESULTS / "catboost_depth.csv")


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        run()
