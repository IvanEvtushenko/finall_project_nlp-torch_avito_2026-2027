"""Six equal-weight base seeds versus six equal-weight predictions using three feature sets."""

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from catboost_research import (
    CACHE,
    FOLDS,
    GROUPS,
    PROJECTION,
    RESULTS,
    TEAM,
    atomic_file,
    boosting,
    prediction_signature,
    projection,
    row_digest,
    save_csv,
)
from research_blends import score

ORIGINAL_SEEDS = (42, 91)
EXTRA_SEEDS = (11, 17, 29, 71)
MIXED_CASES = ("full67", "mean_views", "prev")
TREES = 157
THREADS = 4


def control_file(fold, seed):
    return CACHE / f"seed_control_{fold}_{seed}.npz"


def fit(fold, config):
    blocks, train_count, holdout_count = FOLDS[fold]
    train_rows, columns, categories = boosting.configured_rows(
        PROJECTION, blocks, config
    )
    held, _, _ = boosting.configured_rows(PROJECTION, [fold], config)
    assert (
        len(columns) == 67
        and len(train_rows) == train_count
        and len(held) == holdout_count
    )
    assert held.row_id.is_unique and train_rows.row_id.is_unique
    assert train_rows.time_minute.max() < held.time_minute.min()
    digest = row_digest(held.row_id)
    meta = pd.read_parquet(
        CACHE / f"held_{fold}.parquet", columns=["row_id", "clicked"]
    )
    assert digest == row_digest(meta.row_id)
    np.testing.assert_array_equal(meta.clicked, held.clicked)
    train_pool = boosting.make_pool(train_rows, columns, categories, THREADS)
    held_pool = boosting.make_pool(
        held, columns, categories, THREADS, with_target=False
    )
    del train_rows, held
    params = dict(config["model"], thread_count=THREADS)
    for seed in EXTRA_SEEDS:
        path = control_file(fold, seed)
        signature = prediction_signature(columns, params, TREES, seed, digest)
        if path.exists():
            with np.load(path) as old:
                if old["signature"].item() == signature:
                    continue
        start = perf_counter()
        model = boosting.fit_fixed(train_pool, dict(params, random_seed=seed), TREES)
        assert model.tree_count_ == TREES
        pred = model.predict_proba(held_pool, thread_count=THREADS)[:, 1]
        assert len(pred) == holdout_count and np.all((0 < pred) & (pred < 1))
        with atomic_file(path) as dest:
            np.savez(
                dest,
                prediction=pred,
                signature=signature,
                seconds=perf_counter() - start,
            )
        print(
            f"{fold} full67 seed={seed}, AUC {roc_auc_score(meta.clicked, pred):.8f}",
            flush=True,
        )


def read_predictions(fold, seed, case, config, digest):
    if seed in EXTRA_SEEDS:
        assert case == "full67"
        path = control_file(fold, seed)
        params = dict(config["model"], thread_count=THREADS)
    else:
        path = CACHE / f"pred_{fold}_{seed}_{case}.npz"
        params = config["model"]
    cols = list(config["scalar_features"]) + GROUPS[case]
    expected = prediction_signature(cols, params, TREES, seed, digest)
    with np.load(path) as saved:
        if saved["signature"].item() != expected:
            raise ValueError(
                f"{path}: feature table, model or evaluation row order changed"
            )
        return saved["prediction"]


def evaluate(config):
    records = []
    for fold, (_, train_count, holdout_count) in FOLDS.items():
        meta = pd.read_parquet(CACHE / f"held_{fold}.parquet")
        assert len(meta) == holdout_count and meta.row_id.is_unique
        digest = row_digest(meta.row_id)
        y, users = meta.clicked.to_numpy(), meta.user_code.to_numpy()
        predictions = {}
        for case in MIXED_CASES:
            seeds = ORIGINAL_SEEDS + EXTRA_SEEDS if case == "full67" else ORIGINAL_SEEDS
            for seed in seeds:
                predictions[case, seed] = read_predictions(
                    fold, seed, case, config, digest
                )
        base_two = np.mean(
            [predictions["full67", seed] for seed in ORIGINAL_SEEDS], axis=0
        )
        base_six = np.mean(
            [predictions["full67", seed] for seed in ORIGINAL_SEEDS + EXTRA_SEEDS],
            axis=0,
        )
        mixed = np.mean(
            [
                predictions[case, seed]
                for case in MIXED_CASES
                for seed in ORIGINAL_SEEDS
            ],
            axis=0,
        )
        tests = [
            (
                f"full67_seed_{s}",
                predictions["full67", s],
                1,
                "full67_two_seeds",
                base_two,
                2,
            )
            for s in ORIGINAL_SEEDS + EXTRA_SEEDS
        ]
        tests.extend(
            [
                ("full67_six_seeds", base_six, 6, "full67_two_seeds", base_two, 2),
                ("mixed_six", mixed, 6, "full67_two_seeds", base_two, 2),
                ("mixed_six", mixed, 6, "full67_six_seeds", base_six, 6),
            ]
        )
        for name, pred, count, ref_name, reference, ref_count in tests:
            records.append(
                score(
                    y,
                    users,
                    pred,
                    reference,
                    fold=fold,
                    model=name,
                    reference=ref_name,
                    train_rows=train_count,
                    n_models=count,
                    n_reference_models=ref_count,
                    trees_per_model=TREES,
                    reference_logloss=log_loss(y, reference),
                )
            )
    save_csv(pd.DataFrame(records), RESULTS / "catboost_seed_control.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fit-fold", choices=list(FOLDS), help="Fit one window, defer joint evaluation"
    )
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        config = boosting.load_config(TEAM / "config/boosting.yaml")
        assert config["model"]["depth"] == 9 and config["iterations"] == TREES
        if not args.evaluate_only:
            projection()
            for fold in [args.fit_fold] if args.fit_fold else FOLDS:
                fit(fold, config)
        if not args.fit_fold:
            evaluate(config)
