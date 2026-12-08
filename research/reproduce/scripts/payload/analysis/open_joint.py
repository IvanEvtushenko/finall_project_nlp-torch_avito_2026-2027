"""Combine independent strict-past feature families and test capacity, training window and shrinkage."""

import argparse
import gc
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score, log_loss

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/research_cache"
OUT = CACHE / "open_joint"
OUT.mkdir(exist_ok=True)
BLOCKS = ["T0", "T1", "T2", "T3", "V", "TEST"]
CONFIGS = {
    "echo_lgb": ("behaviour", "lgb", 31, 0.045, 160, 1.0, True),
    "all_lgb": ("all", "lgb", 31, 0.045, 160, 1.0, True),
    "all_deep": ("all", "lgb", 63, 0.04, 110, 1.0, True),
    "all_reg": ("all", "lgb", 21, 0.047, 300, 1.0, True),
    "all_prior_hours": ("all", "lgb", 31, 0.045, 160, 1.9, True),
    "all_recent": ("all", "lgb", 31, 0.045, 160, 1.0, False),
    "all_extra": ("all", "extra", 31, 0.055, 130, 1.0, True),
    "all_sym": ("all", "cat", 7, 0.09, 15, 1.0, True),
}
STAGES = [80, 160, 300, 500]


def prepare():
    base = pd.concat(
        [
            pd.read_parquet(CACHE / "open_projection/T0.parquet"),
            pd.read_parquet(CACHE / "full67.parquet"),
            pd.read_parquet(CACHE / "open_projection/TEST.parquet"),
        ],
        ignore_index=True,
    )
    # Row order inside a tied minute never becomes an input.
    base = base.sort_values("time_minute", kind="stable", ignore_index=True)
    meta = base[["row_id", "block", "time_minute", "clicked", "user_code"]].copy()
    assert meta.row_id.is_unique
    ids = pd.Index(meta.row_id)
    meta.to_parquet(OUT / "rows.parquet", index=False)
    base = base.drop(columns=[*meta.columns, "item_id"])
    cats = base.select_dtypes(exclude=[np.number, "bool"]).columns.tolist()
    old = [
        "text_view_mean",
        "image_view_mean",
        "text_unique_mean",
        "image_unique_mean",
        "text_profile_age_hours",
        "image_profile_age_hours",
    ]
    history = list(pq.read_schema(CACHE / "open_history/features.parquet").names)
    graph = list(pq.read_schema(CACHE / "open_history/graph_propagation.parquet").names)
    ctx = json.loads((CACHE / "open_context/groups.json").read_text())
    more = json.loads((CACHE / "open_context/extra_groups.json").read_text())
    feedback = list(pq.read_schema(CACHE / "open_feedback/features.parquet").names)
    sources = [
        (
            "prior",
            "context.parquet",
            [
                "prev_rows",
                "prev_requests",
                "prev_category_share",
                "prev_pair_seen",
                "peer_repeat_share",
                "hist_price_n",
                "hist_price_log_ratio",
            ],
        ),
        ("vector", "profiles.parquet", old),
        (
            "echo",
            "open_context/features.parquet",
            ctx["echo"] + ctx["transition"] + ctx["request"] + ctx["rates"],
        ),
        ("facet", "open_context/extra.parquet", more["facet"] + more["peerrank"]),
        ("history", "open_history/features.parquet", history),
        ("graph", "open_history/graph_propagation.parquet", graph),
        ("feedback", "open_feedback/features.parquet", feedback),
    ]
    allcols = list(base)
    groups = {"base": list(base)}
    for group, file, names in sources:
        groups[group] = [n for n in names if n != "row_id"]
        allcols += groups[group]
    assert len(set(allcols)) == len(allcols)
    mat = np.lib.format.open_memmap(
        OUT / "x.npy",
        mode="w+",
        dtype="float32",
        shape=(len(base), len(allcols)),
        fortran_order=True,
    )
    for j, c in enumerate(base):
        if c in cats:
            # Values appear in temporal order. New tokens never affect the codes of old ones.
            mat[:, j] = pd.factorize(base[c], sort=False)[0]
        else:
            mat[:, j] = base[c].to_numpy(dtype="float32")
    del base
    for group, file, _ in sources:
        names = groups[group]
        tab = pd.read_parquet(CACHE / file, columns=["row_id", *names]).set_index(
            "row_id"
        )
        take = tab.index.get_indexer(ids)
        assert np.min(take) >= 0 and tab.index.is_unique
        for c in names:
            vals = tab[c].to_numpy("float32")[take]
            assert not np.isinf(vals).any(), c
            mat[:, allcols.index(c)] = vals
        del tab
    mat.flush()
    (OUT / "fields.json").write_text(
        json.dumps({"columns": allcols, "groups": groups, "cats": cats})
    )
    print("joined matrix", mat.shape, flush=True)


def train(meta, config, fold, checkpoints):
    groups, engine, cap, lr, reg, repeat_weight, warm = CONFIGS[config]
    fields = json.loads((OUT / "fields.json").read_text())
    keep = (
        fields["columns"]
        if groups == "all"
        else sum(
            (fields["groups"][k] for k in ["base", "prior", "echo", "feedback"]), []
        )
    )
    indices = [fields["columns"].index(c) for c in keep]
    m = np.load(OUT / "x.npy", mmap_mode="r")
    i = BLOCKS.index(fold)
    fit = meta.block.astype(str).isin(BLOCKS[0 if warm else 1 : i]).to_numpy()
    evaluate = meta.block.eq(fold).to_numpy()
    xx = np.ascontiguousarray(m[np.ix_(fit, indices)])
    vv = np.ascontiguousarray(m[np.ix_(evaluate, indices)])
    y = meta.clicked.to_numpy()[fit]
    minute = meta.time_minute.to_numpy()[fit]
    assert np.max(minute) < meta.time_minute.to_numpy()[evaluate].min()
    same = (minute % 1440 >= 960) == (fold in ["T3", "TEST"])
    w = np.where(same, repeat_weight, 1.0) if repeat_weight != 1.0 else None
    cat_idx = [keep.index(c) for c in fields["cats"] if c in keep]
    if engine == "cat":
        # CatBoost receives integer category identities as numeric features only in this arm;
        # no fit-time CTR statistics. Drop their arbitrary order by one-hot encoding low-cardinality
        # fields, leaving the high-cardinality semantics to the explicit history features.
        cats = [j for j in cat_idx if np.nanmax(xx[:, j]) < 25]
        rest = [j for j in range(len(keep)) if j not in cat_idx]

        def design(raw):
            return np.column_stack(
                [raw[:, rest], *[raw[:, j] == v for j in cats for v in levels[j]]]
            ).astype("float32")

        levels = {j: np.unique(xx[:, j]) for j in cats}
        xx = design(xx)
        vv = design(vv)
        model = CatBoostClassifier(
            iterations=max(checkpoints),
            depth=cap,
            learning_rate=lr,
            l2_leaf_reg=reg,
            random_seed=1701,
            verbose=False,
            allow_writing_files=False,
            thread_count=2,
        )
        model.fit(xx, y, sample_weight=w)

        def predict(n):
            return model.predict_proba(vv, ntree_end=n, thread_count=2)[:, 1]
    else:
        ds = lgb.Dataset(xx, label=y, weight=w, categorical_feature=cat_idx)
        model = lgb.train(
            dict(
                objective="binary",
                verbosity=-1,
                seed=1701,
                num_threads=2,
                deterministic=True,
                force_col_wise=True,
                learning_rate=lr,
                num_leaves=cap,
                min_data_in_leaf=reg,
                lambda_l2=12,
                feature_fraction=0.78,
                max_bin=127,
                extra_trees=engine == "extra",
            ),
            ds,
            num_boost_round=max(checkpoints),
        )

        def predict(n):
            return model.predict(vv, num_iteration=n, num_threads=2)

    res = []
    for n in checkpoints:
        pred = predict(n)
        assert np.isfinite(pred).all()
        file = OUT / f"{config}_{fold}_{n}.parquet"
        pd.DataFrame(
            {"row_id": meta.row_id[evaluate], "prediction": pred.astype("float32")}
        ).to_parquet(file, index=False)
        if fold != "TEST":
            yt = meta.clicked[evaluate]
            res.append(
                dict(
                    fold=fold,
                    case=config,
                    trees=n,
                    auc=roc_auc_score(yt, pred),
                    logloss=log_loss(yt, pred),
                    train=len(y),
                    held=len(pred),
                )
            )
    print(config, fold, [(r["trees"], round(r["auc"], 6)) for r in res], flush=True)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    if args.rebuild or not (OUT / "fields.json").exists():
        prepare()
    meta = pd.read_parquet(OUT / "rows.parquet")
    all_results = []
    for spec in CONFIGS:
        all_results += train(meta, spec, "T3", STAGES)
        pd.DataFrame(all_results).to_csv(ROOT / "results/open_joint.csv", index=False)
        gc.collect()
    ranks = (
        pd.DataFrame(all_results)
        .sort_values("auc", ascending=False)
        .drop_duplicates("case")
    )
    # Preserve two parametrically different families, without using V in screening.
    champ = ranks.iloc[0]

    def family(x):
        return CONFIGS[x][1]

    challenger = ranks[ranks.case.map(family) != family(champ["case"])].iloc[0]
    selected = [(r["case"], int(r.trees)) for r in [champ, challenger]]
    (OUT / "selection.json").write_text(json.dumps(selected))
    for k, n in selected:
        all_results += train(meta, k, "V", [n])
        train(meta, k, "TEST", [n])
        pd.DataFrame(all_results).to_csv(ROOT / "results/open_joint.csv", index=False)


if __name__ == "__main__":
    main()
