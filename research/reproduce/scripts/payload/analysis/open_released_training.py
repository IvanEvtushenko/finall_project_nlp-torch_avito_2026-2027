"""Replay T3 retraining with only labels released at 16:00; compare to equal hourly volumes."""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from discovery import compare
from open_extra import CACHE, FOLDS, MODES, OUT, ROOT, read_inputs


def matrix_at(base, semantic, indices):
    x = np.empty(
        (len(indices), base.shape[1] + semantic.shape[1]), dtype="float32", order="F"
    )
    for j in range(base.shape[1]):
        x[:, j] = base[indices, j]
    x[:, base.shape[1] :] = semantic[indices]
    return x


def run():
    raw, fields, matrix, extra, ends, sessions = read_inputs()
    cutoff = FOLDS["T3"]
    t = raw.time_minute.to_numpy()
    released = pd.read_parquet(
        CACHE / "open_release/observations.parquet",
        columns=["row_id", "strict_available"],
    ).set_index("row_id")
    release = released.loc[raw.row_id].strict_available
    available = release.lt(cutoff).to_numpy()
    purged = (t < cutoff) & (ends < cutoff)
    held = np.flatnonzero(raw.block == "T3")
    strict = np.flatnonzero(purged & available)
    assert strict.size == 231764 and purged.sum() == 800347 and len(held) == 269481
    assert not np.isin(np.unique(sessions[strict]), np.unique(sessions[held])).any()
    hours = t // 60
    rng = np.random.default_rng(411)
    matched = np.sort(
        np.concatenate(
            [
                rng.choice(
                    np.flatnonzero(purged & (hours == hour)), size=count, replace=False
                )
                for hour, count in zip(*np.unique(hours[strict], return_counts=True))
            ]
        )
    )
    np.testing.assert_array_equal(
        np.bincount(hours[strict]), np.bincount(hours[matched])
    )
    x_test = matrix_at(matrix, extra, held)
    assert x_test.shape[1] == 222
    y = raw.clicked.iloc[held].to_numpy(dtype="int8")
    users = raw.user_code.iloc[held].to_numpy()
    table = pd.DataFrame({"row_id": raw.row_id.iloc[held].to_numpy()})
    reference = pd.read_parquet(OUT / "standard_T3_1701_300.parquet").set_index(
        "row_id"
    )
    table["full_purged"] = reference.loc[table.row_id].prediction.to_numpy()
    cats = [fields["columns"].index(c) for c in fields["cats"]]
    samples = {
        "full_purged": np.flatnonzero(purged),
        "strict_released": strict,
        "hour_matched": matched,
    }
    for name in ["strict_released", "hour_matched"]:
        ix = samples[name]
        x = matrix_at(matrix, extra, ix)
        data = lgb.Dataset(
            x, label=raw.clicked.iloc[ix].to_numpy(), categorical_feature=cats
        )
        model = lgb.train(
            dict(
                objective="binary",
                extra_trees=True,
                max_bin=127,
                deterministic=True,
                force_col_wise=True,
                num_threads=2,
                verbosity=-1,
                seed=1701,
                **MODES["standard"],
            ),
            data,
            num_boost_round=300,
        )
        table[name] = model.predict(x_test, num_iteration=300, num_threads=2)
        print(name, len(ix), roc_auc_score(y, table[name]), flush=True)
    records = []
    for name, ix in samples.items():
        pred = table[name].to_numpy()
        delta, low, high = compare(y, table.full_purged.to_numpy(), pred, users)
        contrast, lo2, hi2 = compare(y, table.hour_matched.to_numpy(), pred, users)
        records.append(
            dict(
                window="T3",
                arm=name,
                seed=1701,
                trees=300,
                columns=222,
                train_rows=len(ix),
                train_devices=raw.user_code.iloc[ix].nunique(),
                train_clicks=int(raw.clicked.iloc[ix].sum()),
                train_ctr=raw.clicked.iloc[ix].mean(),
                share_released=available[ix].mean(),
                held_rows=len(y),
                auc=roc_auc_score(y, pred),
                delta_vs_full=delta,
                ci95_lo_vs_full=low,
                ci95_hi_vs_full=high,
                delta_vs_hour_matched=contrast,
                ci95_lo_vs_hour_matched=lo2,
                ci95_hi_vs_hour_matched=hi2,
            )
        )
    pd.DataFrame(records).to_csv(
        ROOT / "results/open_released_training.csv", index=False
    )
    table.to_parquet(CACHE / "open_history/released_training_T3.parquet", index=False)


if __name__ == "__main__":
    with threadpool_limits(2):
        run()
