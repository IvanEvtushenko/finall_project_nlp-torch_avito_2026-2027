"""A/B/C label snapshots and fitted session-held-out historical dictionaries.

A: the project label-release rule (next observed session or official boundary).
B: alternate, retrospective internal releases; all labels from sessions ending at
least 60/180 minutes before each block. Official boundaries open the entire file.
C: train on B snapshots but score on A snapshots. ALS always uses its original A
snapshot. No held outcomes enter a held feature; omit training rows in sessions
extending across the evaluated boundary for every arm.
D: a separate fitted statistics model. Session-fold OOF dictionaries for the
training rows, fitted dictionaries on earlier complete sessions or the subset
with A-released labels at inference. The all-past T3 contract is diagnostic.
"""

import argparse
import gc
import json
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score, log_loss
from threadpoolctl import threadpool_limits

from catboost_als_comparison import ROOT, TEAM, boosting, data, features
from catboost_research import CACHE, PROJECTION, atomic_file
from discovery import compare


OUT = CACHE / "open_release"
RESULTS = ROOT / "results"
RELEASES = ("delay60", "delay180")
CHECKPOINTS = (95, 155, 240)
SEED = 42
STATS = [
    f"fit_{group}_{measure}"
    for group in (
        "item",
        "user",
        "pair",
        "usercat",
        "item_slate",
        "item_repeat",
        "usercat_slate",
        "subcat_slate",
    )
    for measure in ("ctr", "logn")
]


def save(frame, path):
    with atomic_file(path) as pending:
        if path.suffix == ".csv":
            frame.to_csv(pending, index=False)
        else:
            frame.to_parquet(pending, index=False, compression="zstd")


def prepare():
    OUT.mkdir(exist_ok=True)
    raw = ROOT / "data"
    rows = data.read_rows(raw)
    items = pd.Index(
        pq.read_table(raw / "item_embeddings.parquet", columns=["item_id"])[
            "item_id"
        ].to_pandas()
    )
    indexes = data.add_codes(rows, items)
    history = data.read_history(raw, indexes)
    pair_count = features.add_timeline_features(rows)
    labeled, _ = features.label_availability(rows, pair_count)
    last_view = features.history_features(rows, history)
    session_end = rows.groupby("session_code", sort=False).time_minute.transform("max")
    ends = session_end.loc[labeled.index]
    offsets = pd.DataFrame(
        {
            "row_id": rows.row_id,
            "user": rows.user_code,
            "item": rows.item_code,
            "session": rows.session_code,
            "session_end": session_end,
            "time": rows.time_minute,
            "strict_available": labeled.available_minute.reindex(rows.index)
            .fillna(4320)
            .astype("int32"),
        }
    )
    for name, keys in {
        "pair": ["user_code", "item_code"],
        "usercat": ["user_code", "category_code"],
        "item_slate": ["item_code", "slate"],
        "item_repeat": ["item_code", "repeated"],
        "usercat_slate": ["user_code", "category_code", "slate"],
        "subcat_slate": ["subcategory", "slate"],
    }.items():
        if "slate" not in rows:
            rows["slate"] = np.minimum(rows.request_show_count, 4)
            rows["repeated"] = rows.user_item_prior_show_count.gt(0)
        offsets[name] = (
            rows.groupby(keys, observed=True, sort=False, dropna=False)
            .ngroup()
            .astype("int32")
        )
    save(offsets, OUT / "observations.parquet")
    audit = []
    for mode in RELEASES:
        delay = int(mode[5:])
        frames = []
        for i, block_name in enumerate(data.BLOCK_NAMES[1:], 1):
            cutoff = data.BLOCK_EDGES[i]
            block = rows.loc[rows.block_index.eq(i)]
            use = ends.lt(cutoff - delay)
            if block_name in ("V", "TEST"):
                use = labeled.time_minute.lt(cutoff)
            past = labeled.loc[use]
            assert past.time_minute.max() < cutoff
            assert (
                not pd.Index(past.session_code.unique())
                .isin(block.session_code.unique())
                .any()
            )
            aggregates = features.block_label_features(
                block, past, cutoff, last_view[block.index]
            )
            aggregates.insert(0, "row_id", block.row_id)
            frames.append(aggregates)
            audit.append(
                {
                    "rule": mode,
                    "block": block_name,
                    "source_rows": len(past),
                    "positive_rate": past.clicked.mean(),
                    "max_source_minute": past.time_minute.max(),
                    "latest_source_session_end": ends.loc[past.index].max(),
                    "official_boundary": block_name in ("V", "TEST"),
                }
            )
        save(pd.concat(frames, ignore_index=True), OUT / f"{mode}.parquet")
        del frames
    save(pd.DataFrame(audit), RESULTS / "open_release_sources.csv")


def common():
    config = boosting.load_config(TEAM / "config" / "boosting.yaml")
    columns = config["scalar_features"]
    tags = ["row_id", "block", "clicked", "time_minute"]
    paths = [
        CACHE / "open_projection/T0.parquet",
        PROJECTION,
        CACHE / "open_projection/TEST.parquet",
    ]
    frame = pd.concat(
        [pd.read_parquet(p, columns=tags + columns) for p in paths], ignore_index=True
    )
    frame.sort_values("time_minute", kind="stable", inplace=True, ignore_index=True)
    meta = frame[tags].copy()
    observations = pd.read_parquet(OUT / "observations.parquet").set_index("row_id")
    observations = observations.loc[meta.row_id].reset_index(drop=True)
    assert np.array_equal(observations.time, meta.time_minute)
    cats = [c for c in columns if c in data.CATEGORICAL_FEATURES or c == "item_id"]
    # Numeric matrices use training-only category dictionaries fitted per fold below.
    cat_values = {c: frame[c].astype("category") for c in cats}
    X = np.empty((len(frame), len(columns)), dtype=np.float32)
    for i, c in enumerate(columns):
        X[:, i] = np.nan if c in cats else frame[c].to_numpy(dtype=np.float32)
    labels = frame.clicked.to_numpy()
    del frame
    updates = {}
    changed_denom = {}
    for mode in RELEASES:
        alt = pd.read_parquet(OUT / f"{mode}.parquet").set_index("row_id")
        cols = list(alt)
        ix = meta.index[meta.block.ne("T0")].to_numpy()
        values = alt.loc[meta.row_id.iloc[ix]].to_numpy(dtype=np.float32)
        old = X[np.ix_(ix, [columns.index(c) for c in cols])]
        for block in ("V", "TEST"):
            mask = meta.block.iloc[ix].eq(block).to_numpy()
            np.testing.assert_allclose(
                values[mask], old[mask], rtol=0, atol=0, equal_nan=True
            )
        changed_denom[mode] = {
            c: int((~np.isclose(old[:, i], values[:, i], equal_nan=True)).sum())
            for i, c in enumerate(cols)
        }
        changes = np.full((len(X), len(cols)), np.nan, dtype="float32")
        changes[ix] = values
        updates[mode] = changes
        del alt, values, old
    (OUT / "changed_columns.json").write_text(json.dumps(changed_denom, indent=2))
    return meta, observations, X, cat_values, columns, cols, updates, labels


def fitted_features(ob, y, train_idx, held_idx, fit_idx, cutoff, strict):
    """Five session-fold target encoders. All dictionary fit sources precede held."""
    groups = [
        "item",
        "user",
        "pair",
        "usercat",
        "item_slate",
        "item_repeat",
        "usercat_slate",
        "subcat_slate",
    ]
    strengths = [10.0, 7.0, 3.0, 5.0, 12.0, 16.0, 6.0, 20.0]
    # Deterministic session split. Every row of a given session is excluded together.
    session_folds = pd.util.hash_pandas_object(ob.session, index=False).to_numpy() % 5
    source_folds = session_folds[fit_idx]
    train_folds = session_folds[train_idx]
    actual_fit = (
        fit_idx[ob.strict_available.iloc[fit_idx].to_numpy() < cutoff]
        if strict
        else fit_idx
    )
    assert (ob.session_end.iloc[fit_idx].to_numpy() < cutoff).all()
    assert np.isfinite(y[fit_idx]).all()
    train = np.empty((len(train_idx), len(STATS)), dtype="float32")
    held = np.empty((len(held_idx), len(STATS)), dtype="float32")
    for j, (group, alpha) in enumerate(zip(groups, strengths)):
        codes = ob[group].to_numpy()
        n = max(codes.max() + 1, 1)
        for f in range(6):
            if f < 5:
                src = fit_idx[source_folds != f]
                dest = train_idx[train_folds == f]
                out = train
                pos = np.flatnonzero(train_folds == f)
            else:
                src = actual_fit
                dest = held_idx
                out = held
                pos = np.arange(len(held))
            ns = np.bincount(codes[src], minlength=n)[codes[dest]]
            clicks = np.bincount(codes[src], weights=y[src], minlength=n)[codes[dest]]
            prior = float(y[src].mean())
            out[pos, 2 * j] = (clicks + alpha * prior) / (ns + alpha)
            out[pos, 2 * j + 1] = np.log1p(ns)
    return train, held


def run_folds(folds, modes):
    meta, ob, X, categories, cols, label_cols, updates, y = common()
    label_pos = [cols.index(c) for c in label_cols]
    cat_idx = [cols.index(c) for c in categories]
    records = []
    # One common model/search space for all policies; freeze each arm's tree count on T3.
    params = dict(
        objective="binary",
        metric="auc",
        learning_rate=0.052,
        num_leaves=28,
        min_data_in_leaf=150,
        lambda_l2=14.0,
        max_bin=127,
        num_threads=2,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
        seed=SEED,
    )
    screen_path = RESULTS / "open_release_metrics.csv"
    prior = pd.read_csv(screen_path) if screen_path.exists() else pd.DataFrame()
    for block in folds:
        cutoff = data.BLOCK_EDGES[data.BLOCK_NAMES.index(block)]
        past = np.flatnonzero((meta.time_minute < cutoff) & (ob.session_end < cutoff))
        train = past[meta.block.iloc[past].ne("T0").to_numpy()]
        held = np.flatnonzero(meta.block.eq(block))
        assert (
            not pd.Index(ob.session.iloc[train].unique())
            .isin(ob.session.iloc[held].unique())
            .any()
        )
        assert np.isfinite(y[train]).all()
        for c, values in categories.items():
            vocabulary = pd.Index(values.iloc[train].unique())
            X[train, cols.index(c)] = vocabulary.get_indexer(values.iloc[train])
            X[held, cols.index(c)] = vocabulary.get_indexer(values.iloc[held])
        for mode in modes:
            xtr = X[train].copy()
            if mode in RELEASES:
                xtr[:, label_pos] = updates[mode][train]
            xheld = X[held].copy()
            both = [("A", xheld)]
            if mode == "C_mix60":
                # Deterministic augmentation at session level; neither label nor
                # validation rows decide which historical view a training row gets.
                folds_for_session = (
                    pd.util.hash_pandas_object(
                        ob.session.iloc[train], index=False
                    ).to_numpy()
                    % 2
                )
                masked = np.flatnonzero(folds_for_session == 0)
                xtr[np.ix_(masked, label_pos)] = updates["delay60"][train[masked]]
                both = [(mode, xheld)]
            if mode in RELEASES:
                both = [(f"C_{mode}", xheld)]
                alt = xheld.copy()
                alt[:, label_pos] = updates[mode][held]
                both.append((f"B_{mode}", alt))
            if mode == "D_strict":
                ftr, fh = fitted_features(ob, y, train, held, past, cutoff, True)
                xtr = np.concatenate([xtr, ftr], axis=1)
                both = [("D_strict", np.concatenate([xheld, fh], axis=1))]
                if block == "T3":
                    _, fh2 = fitted_features(ob, y, train, held, past, cutoff, False)
                else:
                    fh2 = fh
                both.append(("D_offline", np.concatenate([xheld, fh2], axis=1)))
            if block == "T3":
                points = {k: list(CHECKPOINTS) for k, _ in both}
            else:
                t3 = pd.concat([prior, pd.DataFrame(records)], ignore_index=True).query(
                    "block=='T3'"
                )
                points = {
                    k: [
                        int(
                            t3.loc[t3["case"].eq(k)]
                            .sort_values(["auc", "trees"], ascending=[False, True])
                            .iloc[0]
                            .trees
                        )
                    ]
                    for k, _ in both
                }
            started = perf_counter()
            ds = lgb.Dataset(
                xtr, label=y[train], categorical_feature=cat_idx, free_raw_data=True
            )
            model = lgb.train(
                params, ds, num_boost_round=max(n for ps in points.values() for n in ps)
            )
            if block == "TEST":
                model.save_model(str(OUT / f"{mode}_TEST.txt"))
            for case, matrix in both:
                for n in points[case]:
                    p = model.predict(matrix, num_iteration=n, num_threads=2)
                    save(
                        pd.DataFrame(
                            {
                                "row_id": meta.row_id.iloc[held].to_numpy(),
                                "probability": p,
                            }
                        ),
                        OUT / f"{case}_{block}_{n}.parquet",
                    )
                    if block != "TEST":
                        auc = roc_auc_score(y[held], p)
                        records.append(
                            dict(
                                case=case,
                                block=block,
                                trees=n,
                                auc=auc,
                                logloss=log_loss(y[held], p),
                                fit_rows=len(train),
                                held_rows=len(held),
                                fit_s=perf_counter() - started,
                            )
                        )
                        print(block, case, n, round(auc, 7), flush=True)
            del xtr, xheld, ds, both, model
            gc.collect()
            if records:
                merged = pd.concat(
                    [prior, pd.DataFrame(records)], ignore_index=True
                ).drop_duplicates(["block", "case", "trees"], keep="last")
                save(merged, screen_path)


def summarize():
    scores = pd.read_csv(RESULTS / "open_release_metrics.csv")
    selected = (
        scores.loc[scores.block.eq("T3")]
        .sort_values(["auc", "trees"], ascending=[False, True])
        .drop_duplicates("case")
        .set_index("case")
        .trees.astype(int)
    )
    nominees = []
    summary = []
    for block in ("T3", "V"):
        labels = pd.read_parquet(
            CACHE / f"held_{block}.parquet", columns=["row_id", "clicked", "user_code"]
        ).set_index("row_id")
        n_base = selected.loc["A"]
        base = pd.read_parquet(OUT / f"A_{block}_{n_base}.parquet").set_index("row_id")
        base = base.loc[labels.index, "probability"].to_numpy()
        for case, n in selected.items():
            path = OUT / f"{case}_{block}_{n}.parquet"
            if not path.exists():
                continue
            pred = (
                pd.read_parquet(path)
                .set_index("row_id")
                .loc[labels.index, "probability"]
                .to_numpy()
            )
            delta, lo, hi = compare(
                labels.clicked.to_numpy(), base, pred, labels.user_code.to_numpy()
            )
            contract = (
                "project"
                if case == "A" or case.startswith("C_")
                else (
                    "model_fitted_prior"
                    if case.startswith("D")
                    else "offline_closed_session"
                )
            )
            summary.append(
                dict(
                    case=case,
                    block=block,
                    trees=n,
                    contract=contract,
                    auc=roc_auc_score(labels.clicked, pred),
                    delta_vs_A=delta,
                    ci_low=lo,
                    ci_high=hi,
                )
            )
            if block == "V" and contract == "project":
                entry = {"name": "release_" + case, "family": "release"}
                for fold in ["T3", "V", "TEST"]:
                    artifact = OUT / f"{case}_{fold}_{n}.parquet"
                    if artifact.exists():
                        entry[fold] = str(artifact.relative_to(ROOT))
                if "TEST" in entry:
                    nominees.append(entry)
    summary = pd.DataFrame(summary)
    save(
        summary.loc[summary.contract.eq("project")],
        RESULTS / "open_release_shortlist.csv",
    )
    save(
        summary.loc[summary.contract.ne("project")],
        RESULTS / "open_release_diagnostics.csv",
    )
    with atomic_file(OUT / "nominees.json") as path:
        path.write_text(json.dumps(nominees, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--folds", nargs="+", default=["T3", "V", "TEST"], choices=["T3", "V", "TEST"]
    )
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["A", "delay60", "delay180", "D_strict", "C_mix60"],
        choices=["A", "delay60", "delay180", "D_strict", "C_mix60"],
    )
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        if not args.summary_only:
            if args.prepare or not (OUT / "delay180.parquet").exists():
                prepare()
            run_folds(args.folds, args.modes)
        summarize()
