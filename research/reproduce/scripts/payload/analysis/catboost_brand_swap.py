"""Replace only the 6-hour brand-by-category CTR with its unweighted analogue."""

import gc
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from catboost_als_comparison import ROOT, TEAM, boosting, data, features
from catboost_research import (
    CACHE,
    FOLDS,
    PROJECTION,
    atomic_file,
    prediction_signature,
    row_digest,
    save_csv,
)
from discovery import compare

SLOT = "brand_category_decay_ctr"
THREADS = 3
SEEDS = (42, 91)


def brand_values():
    """Both variants share the unweighted *global* prior over all released outcomes."""
    source = ROOT / "data"
    rows = data.read_rows(source)
    items = pd.Index(
        pq.read_table(source / "item_embeddings.parquet", columns=["item_id"])[
            "item_id"
        ].to_pylist()
    )
    data.add_codes(rows, items)
    labelled, _ = features.label_availability(rows)
    reference = pd.read_parquet(PROJECTION, columns=["row_id", SLOT]).set_index("row_id")[SLOT]
    assert reference.index.is_unique
    chunks = []
    for index in range(1, 5):
        cut = data.BLOCK_EDGES[index]
        group = rows.loc[rows.block_index.eq(index)]
        available = labelled.loc[labelled.available_minute.lt(cut)]
        assert available.time_minute.max() < cut
        prior = float(available.clicked.mean())
        labeled_brand = available.loc[available.brand_code.ge(0)]
        opts = (
            group,
            labeled_brand,
            ["brand_code", "category_code"],
            prior,
            features.CTR_PRIOR_WEIGHT["brand_category"],
        )
        plain = features.historical_ctr(*opts)[0]
        decay = features.historical_ctr(*opts, decay=True, cutoff=cut)[0]
        valid = group.brand_code.ge(0).to_numpy()
        original = reference.loc[group.row_id].to_numpy()
        np.testing.assert_array_equal(np.where(valid, decay, np.nan), original)
        result = pd.Series(np.where(valid, plain, np.nan), index=group.row_id)
        assert np.array_equal(result.isna().to_numpy(), np.isnan(original))
        chunks.append(result)
    computed = pd.concat(chunks)
    assert computed.index.is_unique and len(computed) == len(reference)
    return computed


def run():
    config = boosting.load_config(TEAM / "config/boosting.yaml")
    assert config["iterations"] == 157 and features.CTR_PRIOR_WEIGHT["brand_category"] == 50
    plain = brand_values()
    rows = []
    for fold, (blocks, ntrain, nheld) in FOLDS.items():
        train, columns, cats = boosting.configured_rows(PROJECTION, blocks, config)
        held, held_columns, _ = boosting.configured_rows(PROJECTION, [fold], config)
        assert len(columns) == 67 and columns == held_columns and SLOT in columns
        assert (len(train), len(held)) == (ntrain, nheld)
        manifest = pd.read_parquet(CACHE / f"held_{fold}.parquet")
        assert np.array_equal(held.row_id, manifest.row_id) and np.array_equal(
            held.clicked, manifest.clicked
        )
        row_hash = row_digest(held.row_id)
        for frame in [train, held]:
            replacement = plain.loc[frame.row_id].to_numpy()
            assert np.array_equal(frame[SLOT].isna().to_numpy(), np.isnan(replacement))
            frame[SLOT] = replacement
        train_pool = boosting.make_pool(train, columns, cats, THREADS)
        eval_pool = boosting.make_pool(held, columns, cats, THREADS, with_target=False)
        y, users = manifest.clicked.to_numpy(), manifest.user_code.to_numpy()
        brand_present = held[SLOT].notna().to_numpy()
        params = dict(config["model"], thread_count=THREADS)
        for seed in SEEDS:
            start = perf_counter()
            model = boosting.fit_fixed(
                train_pool, dict(params, random_seed=seed), config["iterations"]
            )
            assert model.tree_count_ == 157
            pred = model.predict_proba(eval_pool, thread_count=THREADS)[:, 1]
            seconds = perf_counter() - start
            with atomic_file(CACHE / f"brand_swap_{fold}_{seed}.npy") as pending:
                np.save(pending, pred)
            own_auc = roc_auc_score(y, pred)
            for reference in ["full67", "without_brand_decay"]:
                ref_cols = columns if reference == "full67" else [c for c in columns if c != SLOT]
                with np.load(CACHE / f"pred_{fold}_{seed}_{reference}.npz") as saved:
                    expected = prediction_signature(ref_cols, config["model"], 157, seed, row_hash)
                    assert saved["signature"].item() == expected
                    ref = saved["prediction"]
                delta, lo, hi = compare(y, ref, pred, users)
                own_brand = roc_auc_score(y[brand_present], pred[brand_present])
                ref_brand = roc_auc_score(y[brand_present], ref[brand_present])
                rows.append(
                    dict(
                        fold=fold,
                        seed=seed,
                        model="brand_plain_swap",
                        reference=reference,
                        train_rows=ntrain,
                        eval_rows=nheld,
                        trees=157,
                        features=67,
                        auc=own_auc,
                        ref_auc=roc_auc_score(y, ref),
                        delta=delta,
                        ci_low=lo,
                        ci_high=hi,
                        brand_present_rows=int(brand_present.sum()),
                        auc_brand_present=own_brand,
                        delta_brand_present=own_brand - ref_brand,
                        seconds=seconds,
                    )
                )
            print(f"{fold} seed={seed}: brand plain {own_auc:.8f} in {seconds:.1f}s", flush=True)
            del model
        del train_pool, eval_pool, train, held
        gc.collect()
    save_csv(pd.DataFrame(rows), ROOT / "results/catboost_brand_swap.csv")


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        run()
