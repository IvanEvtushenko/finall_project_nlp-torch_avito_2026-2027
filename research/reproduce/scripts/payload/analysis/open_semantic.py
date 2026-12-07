"""Chronological item CTR priors learned from frozen descriptions and photos."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.linalg import solve
from sklearn.metrics import log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from discovery import compare, label_release
from open_audit import read_events

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/research_cache"
OUT = CACHE / "open_semantic"
FOLDS = {"T0": 0, "T1": 960, "T2": 1440, "T3": 2400, "V": 2880, "TEST": 3840}
SEMANTIC = [
    "text_rate",
    "image_rate",
    "joint_rate",
    "joint_strong",
    "content_item_posterior",
]
GRAPH = ["nbr_ctr", "nbr_label_mass", "nbr_blend_item_ctr", "hist_pop_per_exposure"]
FEEDBACK = [
    "item_credit_0",
    "item_slate_credit_0",
    "user_credit_0",
    "session_credit_0",
    "pair_credit_0",
    "subcat_slate_credit_180",
]
FEATURE_SETS = {
    "base": [],
    "graph": GRAPH,
    "content": SEMANTIC,
    "both": GRAPH + SEMANTIC,
}
CHECKPOINTS = [120, 220, 350]


def normalized_content():
    table = pq.ParquetFile(ROOT / "data/item_embeddings.parquet")
    ids = pq.read_table(ROOT / "data/item_embeddings.parquet", columns=["item_id"])[
        "item_id"
    ].combine_chunks()
    widths = [
        table.schema_arrow.field(n).type.list_size
        for n in ("text_embedding", "image_embedding")
    ]
    x = np.empty((len(ids), sum(widths)), dtype="float32")
    pos = 0
    for batch in table.iter_batches(
        columns=["text_embedding", "image_embedding"], batch_size=4096
    ):
        offset = 0
        for col, width in zip(batch.columns, widths):
            values = col.flatten().to_numpy().astype("float32").reshape(len(col), width)
            norms = np.linalg.norm(values, axis=1, keepdims=True)
            x[pos : pos + len(batch), offset : offset + width] = values / np.maximum(
                norms, 1.0e-6
            )
            offset += width
        pos += len(batch)
    assert pos == len(ids) and np.isfinite(x).all()
    return ids, x, widths[0]


def semantic_priors(x, text_end, n, clicks):
    # These are the exact sufficient statistics for impression-weighted ridge with an intercept.
    # Aggregating by item avoids repeating the same content vector for each past impression.
    seen = np.flatnonzero(n)
    total = n.sum()
    prior = clicks.sum() / total
    mu = n.astype("float32") @ x / total
    gram = np.zeros((x.shape[1], x.shape[1]), dtype="float64")
    rhs = np.zeros(x.shape[1], dtype="float64")
    for start in range(0, len(seen), 4000):
        ix = seen[start : start + 4000]
        centered = (x[ix] - mu).astype("float32")
        w = np.sqrt(n[ix]).astype("float32")
        design = centered * w[:, None]
        gram += design.T @ design
        rhs += centered.T @ (clicks[ix] - n[ix] * prior).astype("float32")
    arrays = {}
    for name, sl, penalty in [
        ("text_rate", slice(0, text_end), 0.0002),
        ("image_rate", slice(text_end, None), 0.0002),
        ("joint_rate", slice(None), 0.0002),
        ("joint_strong", slice(None), 0.001),
    ]:
        matrix = gram[sl, sl].copy()
        matrix.flat[:: len(matrix) + 1] += total * penalty
        coef = solve(matrix, rhs[sl], assume_a="pos").astype("float32")
        score = prior + x[:, sl] @ coef - mu[sl] @ coef
        arrays[name] = np.clip(score, 0.0005, 0.99)
    arrays["content_item_posterior"] = (clicks + 20 * arrays["joint_rate"]) / (n + 20)
    return arrays


def prepare():
    ids, content, text_end = normalized_content()
    rows = read_events(encode_item=False)
    item = pc.index_in(pa.array(rows.pop("item_id")), value_set=ids)
    assert not item.null_count
    item = item.to_numpy()
    release = np.asarray(label_release(rows))
    t = rows.t.to_numpy()
    y = rows.clicked.to_numpy(dtype=float, na_value=np.nan)
    block = np.searchsorted(list(FOLDS.values()), t, side="right") - 1
    frame = pd.DataFrame({"row_id": rows.row_id})
    frame["past_content_labels"] = np.zeros(len(rows), dtype="int32")
    for name in SEMANTIC:
        frame[name] = np.full(len(rows), np.nan, dtype="float32")
    report = []
    for bi, (fold, start) in enumerate(FOLDS.items()):
        if not bi:
            continue
        usable = (t < start) & (release < start) & np.isfinite(y)
        dest = block == bi
        n = np.bincount(item[usable], minlength=len(ids))
        clicks = np.bincount(item[usable], weights=y[usable], minlength=len(ids))
        prior = clicks.sum() / n.sum()
        scores = semantic_priors(content, text_end, n, clicks)
        scores["own_ctr"] = (clicks + 20 * prior) / (n + 20)
        ix = item[dest]
        frame.loc[dest, "past_content_labels"] = n[ix].astype("int32")
        for name in SEMANTIC:
            frame.loc[dest, name] = scores[name][ix].astype("float32")
        if fold != "TEST":
            for name, score in scores.items():
                for segment, mask in {
                    "all": np.ones(len(ix), bool),
                    "unseen": n[ix] == 0,
                    "seen": n[ix] > 0,
                }.items():
                    report.append(
                        {
                            "fold": fold,
                            "metric": name,
                            "segment": segment,
                            "rows": mask.sum(),
                            "source_labels": int(n.sum()),
                            "source_items": int((n > 0).sum()),
                            "auc": roc_auc_score(y[dest][mask], score[ix][mask]),
                        }
                    )
        print(
            fold,
            int(n.sum()),
            "labels,",
            int((n[ix] == 0).sum()),
            "unseen impressions",
            flush=True,
        )
    assert frame.row_id.is_unique
    frame.to_parquet(OUT / "features.parquet", index=False)
    pd.DataFrame(report).to_csv(ROOT / "results/open_semantic_single.csv", index=False)


def get_matrix():
    parts = [
        pq.read_table(CACHE / path)
        for path in (
            "open_projection/T0.parquet",
            "full67.parquet",
            "open_projection/TEST.parquet",
        )
    ]
    names = parts[0].column_names
    rows = pa.concat_tables(
        [p.select(names) for p in parts], promote_options="permissive"
    )
    row_id = rows["row_id"].combine_chunks()
    cats = []
    fields = [
        c
        for c in names
        if c
        not in {"row_id", "block", "time_minute", "clicked", "user_code", "item_id"}
    ]
    all_names = fields + FEEDBACK + GRAPH + SEMANTIC
    x = np.zeros((len(rows), len(all_names)), dtype="float32", order="F")
    for j, field in enumerate(fields):
        col = rows[field]
        if pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
            # Codes are used as unordered categories. Rare categories are mapped to missing per fold below.
            col = col.combine_chunks().dictionary_encode().indices
            cats.append(j)
        x[:, j] = col.to_numpy()
    for path, group in [
        (CACHE / "open_feedback/features.parquet", FEEDBACK),
        (CACHE / "open_history/graph_propagation.parquet", GRAPH),
        (OUT / "features.parquet", ["past_content_labels", *SEMANTIC]),
    ]:
        part = pq.read_table(path, columns=["row_id", *group])
        positions = pc.index_in(row_id, value_set=part["row_id"])
        assert not positions.null_count
        for name in group:
            data = pc.take(part[name], positions).to_numpy()
            if name == "past_content_labels":
                support = data
            else:
                x[:, all_names.index(name)] = data
    return (
        x,
        all_names,
        cats,
        rows["block"].to_numpy(),
        rows["clicked"].to_numpy(),
        row_id.to_numpy(zero_copy_only=False),
        support,
        fields + FEEDBACK,
    )


def evaluate(dataset, fold, family, checkpoints, exclude_ids=None, run_name=None):
    x, names, cats, block, y, ids, support, basic = dataset
    cols = [names.index(c) for c in basic + FEATURE_SETS[family]]
    train = np.flatnonzero(np.isin(block, list(FOLDS)[: list(FOLDS).index(fold)]))
    if exclude_ids is not None:
        train = train[~pd.Index(ids[train]).isin(exclude_ids)]
    held = np.flatnonzero(block == fold)
    xtrain = x[np.ix_(train, cols)]
    test = x[np.ix_(held, cols)]
    for j in cats:
        learned = np.unique(xtrain[:, j][np.isfinite(xtrain[:, j])])
        test[~np.isin(test[:, j], learned), j] = np.nan
    trainset = lgb.Dataset(xtrain, label=y[train], categorical_feature=cats)
    params = dict(
        objective="binary",
        learning_rate=0.044,
        num_leaves=28,
        min_data_in_leaf=175,
        lambda_l2=16,
        max_bin=127,
        num_threads=2,
        feature_fraction=0.84,
        verbosity=-1,
        seed=2026,
        deterministic=True,
        force_col_wise=True,
    )
    model = lgb.train(params, trainset, num_boost_round=max(checkpoints))
    values = []
    for trees in checkpoints:
        pred = model.predict(test, num_iteration=trees, num_threads=2)
        assert np.isfinite(pred).all() and np.all((pred >= 0) & (pred <= 1))
        pd.DataFrame(
            {"row_id": ids[held], "prediction": pred.astype("float32")}
        ).to_parquet(OUT / f"{run_name or family}_{fold}_{trees}.parquet", index=False)
        if fold == "TEST":
            continue
        for segment, mask in {
            "all": np.ones(len(held), bool),
            "unseen": support[held] == 0,
            "seen": support[held] > 0,
        }.items():
            values.append(
                dict(
                    fold=fold,
                    family=family,
                    trees=trees,
                    segment=segment,
                    rows=mask.sum(),
                    train_rows=len(train),
                    columns=len(cols),
                    auc=roc_auc_score(y[held][mask], pred[mask]),
                    logloss=log_loss(y[held][mask], pred[mask]),
                )
            )
    print(
        fold,
        family,
        [(v["trees"], round(v["auc"], 6)) for v in values if v["segment"] == "all"],
        flush=True,
    )
    return values


def purge_check(controls=False):
    # Retrospective sensitivity analysis only: the session end uses later observations.
    # Official split boundaries already keep each session whole.
    rows = read_events()
    session_end = rows.groupby("session_id").t.transform("max")
    cutoff = FOLDS["T3"]
    crossing = rows.t.lt(cutoff) & session_end.ge(cutoff)
    removed = pd.Index(rows.loc[crossing, "row_id"])
    data = get_matrix()
    plan = json.loads((OUT / "selection.json").read_text())
    family, trees = plan["family"], plan["trees"]
    held = pd.read_parquet(CACHE / "held_T3.parquet").set_index("row_id")
    trained = pd.read_parquet(OUT / f"{family}_T3_{trees}.parquet").set_index("row_id")
    orig = trained.loc[held.index].prediction.to_numpy()
    exclusions = {"purged": removed}
    if controls:
        # Match the number of removed impressions in each hour and target class.
        # Only closed sessions can donate placebo exclusions.
        keys = [rows.t // 60, rows.clicked]
        need = rows.loc[crossing].groupby(keys, observed=True).size()
        donors = rows.loc[(~crossing) & rows.t.lt(cutoff)].groupby(keys, observed=True)
        for seed in [42, 91]:
            rng = np.random.default_rng(seed)
            sample = [
                rng.choice(donors.get_group(key).row_id, size=n, replace=False)
                for key, n in need.items()
            ]
            exclusions[f"placebo_{seed}"] = pd.Index(np.concatenate(sample))
    result = []
    for tag, excluded in exclusions.items():
        path = OUT / f"{tag}_T3_{trees}.parquet"
        if not path.exists():
            evaluate(data, "T3", family, [trees], exclude_ids=excluded, run_name=tag)
        pred = (
            pd.read_parquet(path)
            .set_index("row_id")
            .loc[held.index]
            .prediction.to_numpy()
        )
        delta, lo, hi = compare(
            held.clicked.to_numpy(), orig, pred, held.user_code.to_numpy()
        )
        result.append(
            {
                "fold": "T3",
                "variant": tag,
                "trees": trees,
                "training_rows": int(rows.t.lt(cutoff).sum()) - len(excluded),
                "excluded_training_rows": len(excluded),
                "crossing_sessions": rows.loc[crossing, "session_id"].nunique(),
                "held_rows": len(held),
                "auc_all": roc_auc_score(held.clicked, orig),
                "auc_purged": roc_auc_score(held.clicked, pred),
                "delta_auc": delta,
                "ci95_lo": lo,
                "ci95_hi": hi,
            }
        )
    pd.DataFrame(result).to_csv(ROOT / "results/open_semantic_purge.csv", index=False)


def run():
    data = get_matrix()
    report = []
    result = ROOT / "results/open_semantic_boost.csv"
    for fold in ["T2", "T3"]:
        for family in FEATURE_SETS:
            report.extend(evaluate(data, fold, family, CHECKPOINTS))
            pd.DataFrame(report).to_csv(result, index=False)
    screen = (
        pd.DataFrame(report)
        .query("segment == 'all'")
        .pivot(index=["family", "trees"], columns="fold", values="auc")
    )
    rank = (0.4 * screen.T2 + 0.6 * screen.T3).sort_values(ascending=False)
    winner, best_trees = rank.index[0]
    (OUT / "selection.json").write_text(
        json.dumps(
            {
                "family": winner,
                "trees": int(best_trees),
                "rule": "0.4*T2 + 0.6*T3; all four arms transferred to V at this same tree count",
            }
        )
    )
    for family in FEATURE_SETS:
        report.extend(evaluate(data, "V", family, [int(best_trees)]))
        pd.DataFrame(report).to_csv(result, index=False)
    evaluate(data, "TEST", winner, [int(best_trees)])


def finish():
    selection = json.loads((OUT / "selection.json").read_text())
    family, trees = selection["family"], selection["trees"]
    nominee = {"name": f"semantic_lgb_{family}_{trees}", "family": "semantic"}
    for fold in ["T3", "V", "TEST"]:
        path = OUT / f"{family}_{fold}_{trees}.parquet"
        predicted = pd.read_parquet(path)
        reference = (
            pd.read_csv(ROOT / "data/sample_submission.csv", usecols=["row_id"])
            if fold == "TEST"
            else pd.read_parquet(CACHE / f"held_{fold}.parquet", columns=["row_id"])
        )
        assert (
            predicted.row_id.is_unique
            and reference.row_id.is_unique
            and len(predicted) == len(reference)
        )
        assert (
            reference.row_id.isin(predicted.row_id).all()
            and predicted.prediction.between(0, 1).all()
        )
        nominee[fold] = str(path.relative_to(ROOT))
    (OUT / "nominees.json").write_text(json.dumps([nominee], indent=2))
    support = pd.read_parquet(
        OUT / "features.parquet", columns=["row_id", "past_content_labels"]
    ).set_index("row_id")
    contrast = []
    for fold in ["T3", "V"]:
        held = pd.read_parquet(CACHE / f"held_{fold}.parquet").set_index("row_id")
        n = support.loc[held.index, "past_content_labels"].to_numpy()
        predictions = {
            group: pd.read_parquet(OUT / f"{group}_{fold}_{trees}.parquet")
            .set_index("row_id")
            .loc[held.index]
            .prediction.to_numpy()
            for group in FEATURE_SETS
        }
        for base, new in [
            ("base", "content"),
            ("base", "graph"),
            ("graph", "both"),
            ("base", "both"),
        ]:
            for segment, mask in {
                "all": np.ones(len(held), bool),
                "unseen": n == 0,
                "seen": n > 0,
            }.items():
                delta, lo, hi = compare(
                    held.clicked.to_numpy()[mask],
                    predictions[base][mask],
                    predictions[new][mask],
                    held.user_code.to_numpy()[mask],
                )
                contrast.append(
                    dict(
                        fold=fold,
                        base=base,
                        new=new,
                        segment=segment,
                        rows=mask.sum(),
                        delta_auc=delta,
                        ci95_lo=lo,
                        ci95_hi=hi,
                    )
                )
    pd.DataFrame(contrast).to_csv(
        ROOT / "results/open_semantic_contrasts.csv", index=False
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "stage",
        choices=["prepare", "boost", "finish", "purge", "all"],
        default="all",
        nargs="?",
    )
    args = cli.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(2):
        if args.stage in ("prepare", "all"):
            prepare()
        if args.stage in ("boost", "all"):
            run()
        if args.stage in ("boost", "finish", "all"):
            finish()
        if args.stage in ("purge", "all"):
            purge_check(controls=True)
