"""Chronological, session-purged LightGBM with random split thresholds over joint inputs."""

import gc
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from discovery import compare
from open_semantic import CACHE, FOLDS, ROOT, SEMANTIC

OUT = CACHE / "open_extra"
JOINT = CACHE / "open_joint"
SUMMARY = ROOT / "results/open_extra.csv"
SEEDS = [1701, 2029]
GRID = [160, 225, 300, 410]
MODES = {
    # The first two arms isolate the six semantic fields at identical settings.
    "control": dict(
        num_leaves=31,
        max_depth=-1,
        min_data_in_leaf=130,
        learning_rate=0.055,
        lambda_l2=12,
        feature_fraction=0.78,
        bagging_fraction=1.0,
        bagging_freq=0,
    ),
    "standard": dict(
        num_leaves=31,
        max_depth=-1,
        min_data_in_leaf=130,
        learning_rate=0.055,
        lambda_l2=12,
        feature_fraction=0.78,
        bagging_fraction=1.0,
        bagging_freq=0,
    ),
    "shallow": dict(
        num_leaves=22,
        max_depth=7,
        min_data_in_leaf=200,
        learning_rate=0.065,
        lambda_l2=20,
        feature_fraction=0.85,
        bagging_fraction=0.90,
        bagging_freq=2,
    ),
    "wide": dict(
        num_leaves=48,
        max_depth=10,
        min_data_in_leaf=115,
        learning_rate=0.048,
        lambda_l2=16,
        feature_fraction=0.69,
        bagging_fraction=0.80,
        bagging_freq=1,
    ),
}


def read_inputs():
    raw = pd.read_parquet(JOINT / "rows.parquet")
    assert raw.row_id.is_unique and raw.time_minute.is_monotonic_increasing
    names = json.loads((JOINT / "fields.json").read_text())
    matrix = np.load(JOINT / "x.npy", mmap_mode="r")
    assert matrix.shape == (len(raw), len(names["columns"]))
    ids = pd.Index(raw.row_id)
    sem = pd.read_parquet(
        CACHE / "open_semantic/features.parquet",
        columns=["row_id", *SEMANTIC, "past_content_labels"],
    ).set_index("row_id")
    obs = pd.read_parquet(
        CACHE / "open_release/observations.parquet",
        columns=["row_id", "session", "session_end", "time"],
    ).set_index("row_id")
    assert (
        obs.index.is_unique
        and sem.index.is_unique
        and ids.isin(obs.index).all()
        and ids.isin(sem.index).all()
    )
    aligned = obs.loc[ids]
    np.testing.assert_array_equal(aligned.time, raw.time_minute)
    assert (aligned.session_end >= aligned.time).all()
    extra = sem.loc[ids].to_numpy(dtype="float32")
    assert np.isfinite(extra[:, -1]).all() and not np.isinf(extra).any()
    assert not set(names["columns"]) & set(sem.columns)
    return (
        raw,
        names,
        matrix,
        extra,
        aligned.session_end.to_numpy(),
        aligned.session.to_numpy(),
    )


def fold_data(inputs, fold):
    raw, names, matrix, extra, session_end, session = inputs
    before = raw.time_minute.to_numpy() < FOLDS[fold]
    crossing = before & (session_end >= FOLDS[fold])
    fit = np.flatnonzero(before & ~crossing)
    target = np.flatnonzero(raw.block == fold)
    if np.isin(np.unique(session[fit]), np.unique(session[target])).any():
        raise ValueError(f"{fold} fit sessions overlap target")
    assert set(raw.block.iloc[fit].unique()) == set(
        list(FOLDS)[: list(FOLDS).index(fold)]
    )
    assert raw.time_minute.iloc[fit].max() < raw.time_minute.iloc[target].min()
    assert raw.clicked.iloc[fit].notna().all()
    materialized = []
    for ix in [fit, target]:
        x = np.empty(
            (len(ix), matrix.shape[1] + extra.shape[1]), dtype="float32", order="F"
        )
        for j in range(matrix.shape[1]):
            x[:, j] = matrix[ix, j]
        x[:, matrix.shape[1] :] = extra[ix]
        materialized.append(x)
    audit = dict(
        train_before=int(before.sum()),
        fit_rows=len(fit),
        purged_rows=int(crossing.sum()),
        purged_sessions=int(np.unique(session[crossing]).size),
        held_rows=len(target),
        last_fit=int(raw.time_minute.iloc[fit].max()),
        first_held=int(raw.time_minute.iloc[target].min()),
    )
    cats = [names["columns"].index(c) for c in names["cats"]]
    return (
        materialized[0],
        materialized[1],
        raw.clicked.iloc[fit].to_numpy(),
        raw.iloc[target],
        matrix.shape[1],
        cats,
        audit,
    )


def train(data, fold, family, seed, checkpoints):
    x, held, y, labels, base_size, cats, audit = data
    use = base_size if family == "control" else x.shape[1]
    d = lgb.Dataset(x[:, :use], label=y, categorical_feature=cats)
    params = dict(
        objective="binary",
        extra_trees=True,
        max_bin=127,
        deterministic=True,
        force_col_wise=True,
        num_threads=3,
        verbosity=-1,
        seed=seed,
        **MODES[family],
    )
    model = lgb.train(params, d, num_boost_round=max(checkpoints))
    cumulative = np.zeros(len(labels))
    previous = 0
    results = []
    for n in checkpoints:
        cumulative += model.predict(
            held[:, :use],
            start_iteration=previous,
            num_iteration=n - previous,
            raw_score=True,
            num_threads=3,
        )
        p = 1.0 / (1.0 + np.exp(-cumulative))
        previous = n
        assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
        pd.DataFrame(
            {"row_id": labels.row_id, "prediction": p.astype("float32")}
        ).to_parquet(OUT / f"{family}_{fold}_{seed}_{n}.parquet", index=False)
        if fold != "TEST":
            results.append(
                dict(
                    fold=fold,
                    family=family,
                    trees=n,
                    seed=seed,
                    columns=use,
                    auc=roc_auc_score(labels.clicked, p),
                    logloss=log_loss(labels.clicked, p),
                    **audit,
                )
            )
    single = model.predict(held[:100, :use], num_iteration=previous, num_threads=2)
    np.testing.assert_allclose(single, p[:100], rtol=1.0e-6, atol=1.0e-7)
    print(
        fold,
        family,
        seed,
        [(z["trees"], round(z["auc"], 6)) for z in results],
        audit,
        flush=True,
    )
    return results


def average(fold, family, n, data):
    held = data[3]
    pred = np.zeros(len(held), dtype="float64")
    for seed in SEEDS:
        frame = pd.read_parquet(OUT / f"{family}_{fold}_{seed}_{n}.parquet")
        assert frame.row_id.is_unique and np.array_equal(held.row_id, frame.row_id)
        pred += frame.prediction.to_numpy() / len(SEEDS)
    path = OUT / f"selected_{fold}.parquet"
    pd.DataFrame(
        {"row_id": held.row_id, "prediction": pred.astype("float32")}
    ).to_parquet(path, index=False)
    if fold == "TEST":
        ref = pd.read_csv(ROOT / "data/sample_submission.csv", usecols=["row_id"])
    else:
        ref = pq.read_table(
            CACHE / f"held_{fold}.parquet", columns=["row_id"]
        ).to_pandas()
    assert (
        ref.row_id.is_unique
        and len(held) == len(ref)
        and ref.row_id.isin(held.row_id).all()
    )
    assert np.all((pred >= 0) & (pred <= 1))
    if fold == "TEST":
        return [], None
    record = dict(
        fold=fold,
        family=family,
        trees=n,
        seed="mean2",
        columns=(data[4] if family == "control" else data[0].shape[1]),
        auc=roc_auc_score(held.clicked, pred),
        logloss=log_loss(held.clicked, pred),
        **data[6],
    )
    ref = (
        pd.read_parquet(JOINT / f"all_extra_{fold}_300.parquet")
        .set_index("row_id")
        .loc[held.row_id]
        .prediction.to_numpy()
    )
    delta, lo, hi = compare(
        held.clicked.to_numpy(), ref, pred, held.user_code.to_numpy()
    )
    return [record], dict(
        fold=fold,
        comparand="old_joint_ET_300_unpurged",
        difference=delta,
        ci95_low=lo,
        ci95_high=hi,
    )


def matched_effect():
    # V uses the same official training rows for both fits; the saved joint
    # model has the standard 216-input recipe, at seed 1701 and 300 trees.
    records = []
    counts = pd.read_parquet(
        CACHE / "open_semantic/features.parquet",
        columns=["row_id", "past_content_labels"],
    ).set_index("row_id")
    for fold in ["T3", "V"]:
        aug_path = OUT / f"standard_{fold}_1701_300.parquet"
        if not aug_path.exists():
            continue
        control = (
            OUT / "control_T3_1701_300.parquet"
            if fold == "T3"
            else JOINT / "all_extra_V_300.parquet"
        )
        held = pd.read_parquet(CACHE / f"held_{fold}.parquet").set_index("row_id")
        forecasts = [
            pd.read_parquet(p).set_index("row_id").loc[held.index].prediction.to_numpy()
            for p in (control, aug_path)
        ]
        n = counts.loc[held.index].past_content_labels.to_numpy()
        for segment, mask in {
            "all": np.ones(len(held), bool),
            "unseen": n == 0,
            "one_to_three_labels": (n >= 1) & (n <= 3),
            "four_plus_labels": n >= 4,
        }.items():
            y = held.clicked.to_numpy()[mask]
            old, new = (v[mask] for v in forecasts)
            delta, lo, hi = compare(y, old, new, held.user_code.to_numpy()[mask])
            records.append(
                dict(
                    fold=fold,
                    segment=segment,
                    rows=len(y),
                    auc_without=roc_auc_score(y, old),
                    auc_with=roc_auc_score(y, new),
                    difference=delta,
                    ci95_low=lo,
                    ci95_high=hi,
                )
            )
    pd.DataFrame(records).to_csv(
        ROOT / "results/open_extra_semantic_effect.csv", index=False
    )


def main():
    OUT.mkdir(exist_ok=True)
    inputs = read_inputs()
    records = []
    contrasts = []
    selected = None
    for fold in ["T3", "V", "TEST"]:
        data = fold_data(inputs, fold)
        if fold == "T3":
            for family in MODES:
                records.extend(train(data, fold, family, SEEDS[0], GRID))
                pd.DataFrame(records).to_csv(SUMMARY, index=False)
            winner = max(records, key=lambda z: z["auc"])
            selected = (winner["family"], winner["trees"])
            (OUT / "selection.json").write_text(
                json.dumps(
                    dict(
                        family=selected[0],
                        trees=selected[1],
                        rule="Highest T3 AUC at seed 1701, includes unaugmented control",
                        seeds=SEEDS,
                        params=MODES[selected[0]],
                    ),
                    indent=2,
                )
            )
        family, n = selected
        seeds = SEEDS[1:] if fold == "T3" else SEEDS
        for seed in seeds:
            records.extend(train(data, fold, family, seed, [n]))
            pd.DataFrame(records).to_csv(SUMMARY, index=False)
        avg, contrast = average(fold, family, n, data)
        records.extend(avg)
        if contrast:
            contrasts.append(contrast)
        pd.DataFrame(records).to_csv(SUMMARY, index=False)
        del data
        gc.collect()
    pd.DataFrame(contrasts).to_csv(
        ROOT / "results/open_extra_contrasts.csv", index=False
    )
    matched_effect()
    (OUT / "nominees.json").write_text(
        json.dumps(
            [
                {
                    "name": "purged_extra_two",
                    "family": "extra_lgb",
                    **{
                        fold: str((OUT / f"selected_{fold}.parquet").relative_to(ROOT))
                        for fold in ["T3", "V", "TEST"]
                    },
                }
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    with threadpool_limits(3):
        main()
