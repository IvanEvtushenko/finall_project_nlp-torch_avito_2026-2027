"""Full, paired CatBoost experiments on the team's temporal windows. Run from project root."""

import argparse
import gc
import fcntl
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss
from threadpoolctl import threadpool_limits

from catboost_als_comparison import ROOT, TEAM, boosting, build_projection
from discovery import compare

CACHE = ROOT / "data/research_cache"
PROJECTION = CACHE / "full67.parquet"
RESULTS = ROOT / "results"
FOLDS = {
    "T3": (["T1", "T2"], 560186, 269481),
    "V": (["T1", "T2", "T3"], 829667, 200000),
}
CONTEXT = [
    "hist_price_n",
    "hist_price_log_ratio",
    "subcat_ctr",
    "subcat_n",
    "subcat_price_ctr",
    "subcat_price_n",
    "subcat_delivery_ctr",
    "subcat_delivery_n",
    "prev_rows",
    "prev_requests",
    "prev_category_share",
    "prev_pair_seen",
    "peer_repeat_share",
    "peer_fast_repeat_share",
    "peer_price_n",
    "peer_price_log_ratio",
]
VECTOR = [
    "text_unique_mean",
    "image_unique_mean",
    "text_unique_max",
    "text_unique_top3",
    "image_unique_max",
    "image_unique_top3",
    "text_view_mean",
    "image_view_mean",
    "text_view_decay72",
    "image_view_decay72",
    "text_profile_age_hours",
    "image_profile_age_hours",
]
STAND_RATES = [
    "b_item_labels_per_hour",
    "b_user_labels_per_hour",
    "b_pair_labels_per_hour",
    "b_ucat_labels_per_hour",
    "b_brand_labels_per_hour",
    "b_brand_ctr",
]
POPULARITY = [
    "item_subcat_recent_share",
    "item_subcat_previous_share",
    "subcat_recent_shows",
    "subcat_previous_shows",
    "item_subcat_pop_lift",
]
SOURCE_COLUMNS = {
    "context": CONTEXT,
    "profiles": VECTOR,
    "stand": STAND_RATES + POPULARITY,
}
BASE = "full67"
# Full model plus the listed columns. Nest the support-only controls before the value variables.
GROUPS = {
    BASE: [],
    "without_als": [],
    "without_brand_decay": [],
    "without_request_size": [],
    "without_repeat_flag": [],
    "price_support": CONTEXT[:1],
    "price": CONTEXT[:2],
    "parent_ctr": CONTEXT[2:4],
    "price_ctr": CONTEXT[2:6],
    "delivery_ctr": CONTEXT[2:4] + CONTEXT[6:8],
    "prev": CONTEXT[8:12],
    "peers": CONTEXT[12:14],
    "peer_price": CONTEXT[14:16],
    "mean_unique": VECTOR[:2],
    "nearest": VECTOR[:6],
    "mean_views": VECTOR[6:8],
    "recency": VECTOR[6:12],
    "stand_rates": STAND_RATES,
    "popularity": POPULARITY,
}
DROP = {
    "without_als": [boosting.BASE_ALS],
    "without_brand_decay": ["brand_category_decay_ctr"],
    "without_request_size": ["request_show_count"],
    "without_repeat_flag": ["user_item_recent_repeat_same_session"],
}
CONTROLS = {
    "price": "price_support",
    "price_ctr": "parent_ctr",
    "delivery_ctr": "parent_ctr",
    "nearest": "mean_unique",
    "recency": "mean_views",
}


# Families deliberately keep multiple definitions of the same signal together.
FAMILIES = {
    "history_price": ["price_support", "price"],
    "attribute_ctr": ["parent_ctr", "price_ctr", "delivery_ctr"],
    "session": ["prev"],
    "request_context": ["peers", "peer_price"],
    "history_vectors": ["mean_unique", "nearest", "mean_views", "recency"],
    "stand_history": ["stand_rates"],
    "recent_popularity": ["popularity"],
}


def select_joint():
    """Select two distinct mechanisms using only T3; never inspect V in this step."""
    held = pd.read_parquet(CACHE / "held_T3.parquet", columns=["clicked"])
    needed = [BASE] + [case for family in FAMILIES.values() for case in family]
    auc = {}
    for case in needed:
        for seed in [42, 91]:
            with np.load(CACHE / f"pred_T3_{seed}_{case}.npz") as prediction:
                auc[case, seed] = roc_auc_score(held.clicked, prediction["prediction"])
    records = []
    for family, options in FAMILIES.items():
        for case in options:
            own_reference = CONTROLS.get(case, BASE)
            base_deltas = [auc[case, seed] - auc[BASE, seed] for seed in (42, 91)]
            own_deltas = [
                auc[case, seed] - auc[own_reference, seed] for seed in (42, 91)
            ]
            records.append(
                dict(
                    model=case,
                    family=family,
                    delta42=base_deltas[0],
                    delta91=base_deltas[1],
                    mean_delta=np.mean(base_deltas),
                    reference=own_reference,
                    delta42_control=own_deltas[0],
                    delta91_control=own_deltas[1],
                    eligible=min(base_deltas + own_deltas) > 0,
                )
            )
    ranked = pd.DataFrame(records).sort_values(
        ["mean_delta", "model"], ascending=[False, True]
    )
    choices = (
        ranked.loc[ranked.eligible].drop_duplicates("family").model.head(2).tolist()
    )
    ranked["selected"] = ranked.model.isin(choices) & (len(choices) == 2)
    save_csv(ranked, RESULTS / "catboost_research_selection.csv")
    if len(choices) < 2:
        print("Fewer than two distinct families passed the T3 screen.", flush=True)
        return []
    combined = "joint_t3"
    GROUPS[combined] = list(
        dict.fromkeys(col for case in choices for col in GROUPS[case])
    )
    print("Selected on T3:", choices, "Columns:", GROUPS[combined], flush=True)
    return [combined]


def projection():
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / "projection.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if not PROJECTION.exists():
            with atomic_file(PROJECTION) as pending:
                build_projection(
                    pending, boosting.load_config(TEAM / "config/boosting.yaml")
                )


@contextmanager
def atomic_file(destination):
    with TemporaryDirectory(dir=destination.parent) as tmp:
        pending = Path(tmp) / destination.name
        yield pending
        pending.replace(destination)


def save_csv(frame, dest):
    with atomic_file(dest) as pending:
        frame.to_csv(pending, index=False)


def add_extra(rows, columns, sources):
    for filename, available in SOURCE_COLUMNS.items():
        names = [name for name in columns if name in available]
        if not names:
            continue
        path = CACHE / (filename + ".parquet")
        if filename not in sources:
            raw = pd.read_parquet(path, columns=["row_id", *names])
            if not raw.row_id.is_unique:
                raise ValueError(f"{path}: duplicated row IDs")
            sources[filename] = raw.set_index("row_id")
        extra = sources[filename]
        positions = extra.index.get_indexer(rows.row_id)
        if (positions < 0).any():
            raise ValueError(f"{path}: missing requested rows")
        for name in names:
            values = extra[name].to_numpy(dtype=np.float32)[positions]
            if np.isinf(values).any():
                raise ValueError(f"{path}: infinite values for {name}")
            rows[name] = values


def row_digest(ids):
    hashed = pd.util.hash_pandas_object(ids, index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def prediction_signature(columns, parameters, trees, seed, row_hash):
    versions = [PROJECTION.stat().st_mtime_ns]
    for source, available in SOURCE_COLUMNS.items():
        if set(columns).intersection(available):
            versions.append((CACHE / f"{source}.parquet").stat().st_mtime_ns)
    return json.dumps(
        [columns, parameters, trees, seed, row_hash, *versions], sort_keys=True
    )


def train(folds, seeds, cases, tree_curves=False):
    config = boosting.load_config(TEAM / "config/boosting.yaml")
    projection()
    for fold in folds:
        blocks, ntrain, nheld = FOLDS[fold]
        train_rows, base_cols, cats = boosting.configured_rows(
            PROJECTION, blocks, config
        )
        held, _, _ = boosting.configured_rows(PROJECTION, [fold], config)
        assert len(base_cols) == 67 and len(train_rows) == ntrain and len(held) == nheld
        assert held.row_id.is_unique and train_rows.row_id.is_unique
        assert train_rows.time_minute.max() < held.time_minute.min()
        extras = list(dict.fromkeys(col for case in cases for col in GROUPS[case]))
        sources = {}
        add_extra(train_rows, extras, sources)
        add_extra(held, extras, sources)
        del sources
        user_lookup = pd.read_parquet(
            PROJECTION, columns=["row_id", "user_code"], filters=[("block", "==", fold)]
        ).set_index("row_id")
        users = user_lookup.user_code.loc[held.row_id].to_numpy()
        y = held.clicked.to_numpy(dtype=np.int8)
        row_hash = row_digest(held.row_id)
        manifest = CACHE / f"held_{fold}.parquet"
        if not manifest.exists():
            meta = pd.DataFrame(
                {
                    "row_id": held.row_id,
                    "clicked": y,
                    "user_code": users,
                    "history_count": held.history_count,
                    "request_show_count": held.request_show_count,
                }
            )
            with atomic_file(manifest) as pending:
                meta.to_parquet(pending)
        elif row_hash != row_digest(
            pd.read_parquet(manifest, columns=["row_id"]).row_id
        ):
            raise ValueError("Held row IDs changed, use a fresh experiment cache")
        for case in cases:
            cols = [c for c in base_cols if c not in DROP.get(case, [])] + GROUPS[case]
            params = config["model"].copy()
            pool = validation = None
            for seed in seeds:
                tag = "curve" if tree_curves else "pred"
                limits = [117, 157, 187, 230] if tree_curves else [config["iterations"]]
                file = CACHE / f"{tag}_{fold}_{seed}_{case}.npz"
                signature = prediction_signature(
                    cols, params, max(limits), seed, row_hash
                )
                if file.exists():
                    with np.load(file) as saved:
                        if saved["signature"].item() == signature:
                            continue
                start = perf_counter()
                if pool is None:
                    pool = boosting.make_pool(
                        train_rows, cols, cats, params["thread_count"]
                    )
                    validation = boosting.make_pool(
                        held, cols, cats, params["thread_count"], with_target=False
                    )
                model = boosting.fit_fixed(
                    pool, dict(params, random_seed=seed), max(limits)
                )
                output = {}
                for trees in limits:
                    pred = model.predict_proba(
                        validation, ntree_end=trees, thread_count=params["thread_count"]
                    )[:, 1]
                    assert np.isfinite(pred).all()
                    key = f"p{trees}" if tree_curves else "prediction"
                    output[key] = pred
                seconds = perf_counter() - start
                assert model.tree_count_ == max(limits)
                with atomic_file(file) as pending:
                    np.savez(
                        pending,
                        **output,
                        signature=signature,
                        seconds=seconds,
                        features=len(cols),
                    )
                print(
                    f"{fold} seed={seed} {case} {roc_auc_score(y, pred):.8f} in {seconds:.1f}s",
                    flush=True,
                )
                del model
            del pool, validation
            gc.collect()
        del train_rows, held
        gc.collect()


def score_tree_curves(held, fold):
    records = []
    y, users = held.clicked.to_numpy(), held.user_code.to_numpy()
    for seed in [42, 91]:
        for arm in [BASE, "without_als"]:
            p = CACHE / f"curve_{fold}_{seed}_{arm}.npz"
            base = CACHE / f"pred_{fold}_{seed}_{BASE}.npz"
            if not (p.exists() and base.exists()):
                continue
            with np.load(base) as b:
                reference = b["prediction"]
            without_file = CACHE / f"curve_{fold}_{seed}_without_als.npz"
            without = {}
            if arm == BASE and without_file.exists():
                with np.load(without_file) as other:
                    without = {t: other[f"p{t}"] for t in (117, 157, 187, 230)}
            with np.load(p) as values:
                for trees in [117, 157, 187, 230]:
                    pred = values[f"p{trees}"]
                    d, lo, hi = compare(y, reference, pred, users)
                    als_delta, als_lo, als_hi = (
                        compare(y, without[trees], pred, users)
                        if trees in without
                        else (np.nan, np.nan, np.nan)
                    )
                    records.append(
                        dict(
                            fold=fold,
                            seed=seed,
                            model=arm,
                            trees=trees,
                            auc=roc_auc_score(y, pred),
                            delta_vs_full157=d,
                            ci_low=lo,
                            ci_high=hi,
                            delta_als_same_trees=als_delta,
                            ci_low_als=als_lo,
                            ci_high_als=als_hi,
                            eval_rows=len(y),
                            logloss=log_loss(y, pred),
                        )
                    )
    return records


def scorecard(metrics):
    # Populate every cell separately. Partial runs must not count as a four-way win.
    rows = []
    for (model, reference), g in metrics.groupby(["model", "reference"], sort=False):
        values = g.set_index(["fold", "seed"])
        row = dict(model=model, reference=reference, features=int(g.features.iloc[0]))
        for fold in FOLDS:
            for seed in [42, 91]:
                suffix = f"{fold}_{seed}"
                for metric in ["auc", "delta"]:
                    row[f"{metric}_{suffix}"] = (
                        values.at[(fold, seed), metric]
                        if (fold, seed) in values.index
                        else np.nan
                    )
            deltas = [row[f"delta_{fold}_{seed}"] for seed in [42, 91]]
            row[f"mean_delta_{fold}"] = np.mean(deltas)
        row["positive_delta_cells"] = int(g.delta.gt(0).sum())
        row["ci_above_zero_cells"] = int(g.ci_low.gt(0).sum())
        row["ci_below_zero_cells"] = int(g.ci_high.lt(0).sum())
        row["evaluated_cells"] = len(g)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["reference", "mean_delta_T3", "model"], ascending=[True, False, True]
    )


def evaluate():
    records, slices, curves = [], [], []
    for fold, (_, ntrain, _) in FOLDS.items():
        meta_path = CACHE / f"held_{fold}.parquet"
        if not meta_path.exists():
            continue
        held = pd.read_parquet(meta_path)
        row_hash = row_digest(held.row_id)
        parameters = boosting.load_config(TEAM / "config/boosting.yaml")["model"]
        curves.extend(score_tree_curves(held, fold))
        y = held.clicked.to_numpy()
        users = held.user_code.to_numpy()
        segments = {
            "empty_history": held.history_count.eq(0).to_numpy(),
            "multi_request": held.request_show_count.gt(1).to_numpy(),
        }
        for name, support, cuts in [
            ("context", "hist_price_n", (1, 3)),
            ("profiles", "text_unique_n", (2, 4)),
        ]:
            path = CACHE / f"{name}.parquet"
            if path.exists():
                source = pd.read_parquet(path, columns=["row_id", support]).set_index(
                    "row_id"
                )
                vals = source.loc[held.row_id, support].to_numpy()
                for cut in cuts:
                    segments[f"{support}_ge{cut}"] = vals >= cut
                if support == "hist_price_n":
                    segments["hist_price_n_eq1"] = vals == 1
                    segments["hist_price_n_ge2"] = vals >= 2
        for seed in (42, 91):
            prefix = f"pred_{fold}_{seed}_"
            preds, info = {}, {}
            for file in sorted(CACHE.glob(prefix + "*.npz")):
                name = file.stem[len(prefix) :]
                with np.load(file) as saved:
                    actual = saved["signature"].item()
                    columns = json.loads(actual)[0]
                    if actual != prediction_signature(
                        columns, parameters, 157, seed, row_hash
                    ):
                        raise ValueError(
                            f"Stale prediction cache: {file}. Refit the named arm."
                        )
                    preds[name] = saved["prediction"]
                    info[name] = int(saved["features"]), float(saved["seconds"])
            if BASE not in preds:
                continue
            for name, pred in preds.items():
                reference = [BASE]
                if name in CONTROLS and CONTROLS[name] in preds:
                    reference.append(CONTROLS[name])
                for ref in reference:
                    delta, lo, hi = compare(y, preds[ref], pred, users)
                    records.append(
                        dict(
                            fold=fold,
                            seed=seed,
                            model=name,
                            reference=ref,
                            train_rows=ntrain,
                            eval_rows=len(y),
                            features=info[name][0],
                            trees=157,
                            auc=roc_auc_score(y, pred),
                            ref_auc=roc_auc_score(y, preds[ref]),
                            delta=delta,
                            ci_low=lo,
                            ci_high=hi,
                            logloss=log_loss(y, pred),
                            seconds=info[name][1],
                        )
                    )
                for group, mask in segments.items():
                    auc = roc_auc_score(y[mask], pred[mask])
                    for ref in reference:
                        ref_auc = roc_auc_score(y[mask], preds[ref][mask])
                        slices.append(
                            dict(
                                fold=fold,
                                seed=seed,
                                model=name,
                                reference=ref,
                                segment=group,
                                rows=int(mask.sum()),
                                clicks=int(y[mask].sum()),
                                auc=auc,
                                ref_auc=ref_auc,
                                delta=auc - ref_auc,
                            )
                        )
    if curves:
        save_csv(pd.DataFrame(curves), RESULTS / "catboost_research_tree_curves.csv")
    if records:
        metrics = pd.DataFrame(records)
        save_csv(metrics, RESULTS / "catboost_research.csv")
        save_csv(scorecard(metrics), RESULTS / "catboost_research_summary.csv")
        save_csv(pd.DataFrame(slices), RESULTS / "catboost_research_slices.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases", nargs="+", choices=list(GROUPS), default=list(GROUPS)
    )
    parser.add_argument("--folds", nargs="+", choices=list(FOLDS), default=list(FOLDS))
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=[42, 91], choices=[42, 91]
    )
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument(
        "--joint",
        action="store_true",
        help="Fit the union of two distinct feature groups selected on T3.",
    )
    parser.add_argument(
        "--tree-curves",
        action="store_true",
        help="Train full67 and without_als to 230 trees and evaluate fixed prefixes.",
    )
    parser.add_argument(
        "--fit-only",
        action="store_true",
        help="Defer CSV evaluation to a single coordinator when training disjoint configurations concurrently.",
    )
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        cases = select_joint() if args.joint else args.cases
        if not args.evaluate_only and cases:
            train(
                args.folds,
                args.seeds,
                [BASE, "without_als"] if args.tree_curves else cases,
                args.tree_curves,
            )
        if not args.fit_only:
            evaluate()
