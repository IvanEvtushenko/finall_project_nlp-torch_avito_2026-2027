"""Chronological native-category CatBoost combining the shared strict-past feature banks.

Build open_joint, open_semantic and open_release caches before running. Shortlist on T3;
V and TEST only receive the frozen finalist and its native 67-column control.
"""

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score, log_loss
from threadpoolctl import threadpool_limits

from discovery import compare
from open_release import save
from open_semantic import SEMANTIC

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/research_cache"
OUT = CACHE / "open_fusion_cat"
RESULTS = ROOT / "results"
SEEDS = (1701, 2027)
THREADS = 3
GRID = [75, 135, 205, 295]
# Only time-complete training sessions. Current-minute chronology is never used as an input.
CUTS = {"T2": 1440, "T3": 2400, "V": 2880, "TEST": 3840}
CASES = {
    # features / depth / learning rate / L2 / mixed training snapshots
    "control": ("base", 7, 0.085, 28.0, False),
    "selected": ("top", 7, 0.085, 28.0, False),
    "selected_mix": ("top", 7, 0.085, 28.0, True),
    "compact": ("compact", 6, 0.11, 45.0, False),
    "wide": ("wide", 7, 0.085, 28.0, False),
    "deep": ("top", 8, 0.065, 45.0, False),
}


class Matrix:
    def __init__(self):
        shared = CACHE / "open_joint"
        self.meta = pd.read_parquet(shared / "rows.parquet")
        self.ids = pd.Index(self.meta.row_id)
        assert self.ids.is_unique
        self.fields = json.loads((shared / "fields.json").read_text())
        self.base = self.fields["groups"]["base"] + ["item_id"]
        self.arr = np.load(shared / "x.npy", mmap_mode="r")
        self.fields_by_name = dict(zip(self.fields["columns"], self.arr.T))
        self.cat = set(self.fields["cats"] + ["item_id"])
        self.groups = dict(self.fields["groups"])
        self.groups["semantic"] = SEMANTIC
        self.obs = self.align(
            "open_release/observations.parquet",
            ["item", "session", "session_end", "time"],
        )
        assert np.array_equal(self.meta.time_minute, self.obs.time)
        self.fields_by_name["item_id"] = self.obs.item.to_numpy()
        semantic = self.align("open_semantic/features.parquet", SEMANTIC)
        for c in SEMANTIC:
            self.fields_by_name[c] = semantic[c].to_numpy(dtype="float32")
        self.width = list(self.fields_by_name)
        delayed = pd.read_parquet(CACHE / "open_release/delay60.parquet").set_index(
            "row_id"
        )
        assert (
            delayed.index.is_unique
            and self.ids[self.meta.block.ne("T0")].difference(delayed.index).empty
        )
        self.delayed = delayed.reindex(self.ids)
        # IDs in open_joint are produced by factorizing category tokens, not target encoding.
        # All category IDs are passed as categorical, never as ordered numbers.
        self.hashes = pd.util.hash_pandas_object(
            self.meta.row_id, index=False
        ).to_numpy()
        self.sess_hash = pd.util.hash_pandas_object(
            self.obs.session, index=False
        ).to_numpy()

    def align(self, file, columns):
        df = pd.read_parquet(CACHE / file, columns=["row_id", *columns]).set_index(
            "row_id"
        )
        assert df.index.is_unique and self.ids.difference(df.index).empty, file
        return df.loc[self.ids]

    def rows(self, fold, sample):
        cutoff = CUTS[fold]
        ix = np.flatnonzero(
            (self.meta.time_minute < cutoff)
            & (self.obs.session_end.to_numpy() < cutoff)
        )
        held = np.flatnonzero(self.meta.block.eq(fold))
        assert (
            not pd.Index(self.obs.session.iloc[ix].unique())
            .isin(self.obs.session.iloc[held].unique())
            .any()
        )
        assert self.meta.clicked.iloc[ix].notna().all()
        if sample < len(ix):
            # One deterministic draw, reused by every screened arm.
            ix = ix[np.argpartition(self.hashes[ix], sample - 1)[:sample]]
        ix = ix[
            np.lexsort((self.hashes[ix], self.meta.time_minute.iloc[ix].to_numpy()))
        ]
        return ix, held

    def pool(self, idx, columns, training=False, mix=False):
        frame = {}
        replace = (
            (
                (self.sess_hash[idx] % 2 == 0)
                & self.meta.block.iloc[idx].ne("T0").to_numpy()
            )
            if mix
            else None
        )
        for c in columns:
            x = self.fields_by_name[c][idx]
            if c in self.cat:
                x = x.astype("int32")
            elif mix and c in self.delayed:
                x = x.copy()
                x[replace] = self.delayed[c].to_numpy()[idx[replace]]
            frame[c] = x
        return Pool(
            pd.DataFrame(frame),
            label=self.meta.clicked.iloc[idx].to_numpy() if training else None,
            cat_features=[c for c in columns if c in self.cat],
            thread_count=THREADS,
        )


def fit(data, fold, phase, case, cfg, columns, checkpoints, seed, sample):
    _, depth, rate, l2, mix = cfg
    started = perf_counter()
    idx, held = data.rows(fold, sample)
    train = data.pool(idx, columns, training=True, mix=mix)
    val = data.pool(held, columns)
    model = CatBoostClassifier(
        iterations=max(checkpoints),
        depth=depth,
        learning_rate=rate,
        l2_leaf_reg=l2,
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
        thread_count=THREADS,
        has_time=True,
        max_ctr_complexity=1,
        one_hot_max_size=16,
        counter_calc_method="SkipTest",
        border_count=64,
        random_strength=1.5,
    )
    model.fit(train)
    del train
    records = []
    for n in checkpoints:
        pred = model.predict_proba(val, ntree_end=n, thread_count=THREADS)[:, 1].astype(
            "float32"
        )
        if not np.isfinite(pred).all():
            raise ValueError(f"{fold} invalid probabilities")
        path = OUT / f"{phase}_{case}_{fold}_{seed}_{n}.parquet"
        if phase in ("full", "refit"):
            save(
                pd.DataFrame(
                    {"row_id": data.meta.row_id.iloc[held], "probability": pred}
                ),
                path,
            )
        yt = data.meta.clicked.iloc[held]
        records.append(
            dict(
                phase=phase,
                case=case,
                fold=fold,
                seed=seed,
                trees=n,
                auc=roc_auc_score(yt, pred) if fold != "TEST" else None,
                logloss=log_loss(yt, pred) if fold != "TEST" else None,
                fit_rows=len(idx),
                held_rows=len(held),
                columns=len(columns),
                seconds=round(perf_counter() - started, 1),
            )
        )
    if phase == "refit" and fold == "TEST":
        model.save_model(str(OUT / f"{case}_{seed}.cbm"))
    imp = pd.Series(model.get_feature_importance(), index=columns, dtype=float)
    print(
        phase,
        case,
        fold,
        seed,
        [
            (r["trees"], round(r["auc"], 6) if r["auc"] is not None else None)
            for r in records
        ],
        flush=True,
    )
    del val, model
    gc.collect()
    return records, imp


def select(data, importance):
    group_of = {c: g for g, cols in data.groups.items() for c in cols}
    group_of["item_id"] = "base"
    ranking = (
        importance.sort_values(ascending=False)
        .rename("importance")
        .rename_axis("feature")
        .reset_index()
    )
    ranking["group"] = ranking.feature.map(group_of)
    save(ranking, RESULTS / "open_fusion_cat_importance.csv")
    extra = ranking.loc[~ranking.feature.isin(data.base)].feature.tolist()
    top = list(dict.fromkeys(data.base + extra[:32]))
    compact = ranking.feature.iloc[:38].tolist()
    compact = list(
        dict.fromkeys(compact + ["item_id", "category", "subcategory", "brand"])
    )
    return {"base": data.base, "wide": data.width, "top": top, "compact": compact}


def main():
    OUT.mkdir(exist_ok=True)
    data = Matrix()
    scorefile = RESULTS / "open_fusion_cat_runs.csv"
    records = []

    def record(*args):
        rows, imp = fit(data, *args)
        records.extend(rows)
        save(pd.DataFrame(records), scorefile)
        return imp

    # Screen all columns on T0+T1, use only this earlier training fit for importances.
    imp = record(
        "T2", "ranking", "all", CASES["wide"], data.width, [115, 180], 1701, 200000
    )
    sets = select(data, imp)
    (OUT / "feature_sets.json").write_text(json.dumps(sets, indent=2))
    for case, cfg in CASES.items():
        record("T3", "screen", case, cfg, sets[cfg[0]], GRID, 1701, 245000)
    ranked = (
        pd.DataFrame(records)
        .query("phase=='screen' and case!='control'")
        .sort_values("auc", ascending=False)
        .drop_duplicates("case")
    )
    shortlist = ranked.case.head(2).tolist()
    # Full size and intact sessions for the finalist. No V data enter this choice.
    full = {}
    for case in ["control", *shortlist]:
        cfg = CASES[case]
        record("T3", "full", case, cfg, sets[cfg[0]], GRID, SEEDS[0], 10**9)
        sel = (
            pd.DataFrame(records)
            .query("phase=='full' and case==@case")
            .sort_values("auc", ascending=False)
            .iloc[0]
        )
        full[case] = (int(sel.trees), float(sel.auc))
    winner = max(shortlist, key=lambda k: full[k][1])
    selected = ["control", winner]
    (OUT / "selection.json").write_text(
        json.dumps({k: full[k] for k in selected}, indent=2)
    )
    print("LOCKED ON T3", winner, full, flush=True)
    for case in selected:
        cfg = CASES[case]
        n = full[case][0]
        cols = sets[cfg[0]]
        record("T3", "full", case, cfg, cols, [n], SEEDS[1], 10**9)
        if case == "control":
            for fold in ["V", "TEST"]:
                for seed in SEEDS:
                    record(fold, "refit", case, cfg, cols, [n], seed, 10**9)


def audit_predictions():
    """Score paired two-seed probabilities and check every promised row in each split."""
    nominees = json.loads((OUT / "nominees.json").read_text())
    rows = []
    for fold in ["T3", "V", "TEST"]:
        expected = pd.read_parquet(
            CACHE / "open_joint/rows.parquet", columns=["block", "row_id"]
        )
        expected = pd.Index(expected.loc[expected.block.eq(fold), "row_id"])
        predictions = []
        for candidate in nominees:
            frame = pd.read_parquet(ROOT / candidate[fold]).set_index("row_id")
            assert (
                frame.index.is_unique
                and frame.index.symmetric_difference(expected).empty
            )
            p = frame.loc[expected, "probability"].to_numpy()
            assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
            predictions.append(p)
        if fold == "TEST":
            continue
        columns = [
            "row_id",
            "block",
            "clicked",
            "user_code",
            "user_item_recent_repeat_same_session",
            "request_show_count",
            "item_prior_show_count",
            "als_plain_updated_items_updated_users_snapshot",
        ]
        evidence = (
            pd.read_parquet(
                CACHE / "full67.parquet",
                columns=columns,
                filters=[("block", "=", fold)],
            )
            .set_index("row_id")
            .loc[expected]
        )
        repeat = evidence.user_item_recent_repeat_same_session.eq(1).to_numpy()
        single = evidence.request_show_count.eq(1).to_numpy()
        warm = (
            evidence.als_plain_updated_items_updated_users_snapshot.notna().to_numpy()
        )
        cold = evidence.item_prior_show_count.fillna(0).eq(0).to_numpy()
        for segment, mask in {
            "all": np.ones(len(expected), dtype=bool),
            "same_session_repeat": repeat,
            "other": ~repeat,
            "single": single,
            "multiple": ~single,
            "als_warm": warm,
            "als_cold": ~warm,
            "never_exposed_item": cold,
            "exposed_item": ~cold,
        }.items():
            labels = evidence.clicked.to_numpy()[mask]
            if np.unique(labels).size < 2:
                continue
            b = predictions[0][mask]
            for candidate, prediction in zip(nominees[1:], predictions[1:]):
                p = prediction[mask]
                d, lo, hi = compare(labels, b, p, evidence.user_code.to_numpy()[mask])
                rows.append(
                    dict(
                        case=candidate["name"],
                        fold=fold,
                        segment=segment,
                        rows=mask.sum(),
                        clicks=labels.sum(),
                        control_auc=roc_auc_score(labels, b),
                        finalist_auc=roc_auc_score(labels, p),
                        delta=d,
                        ci_low=lo,
                        ci_high=hi,
                    )
                )
    save(pd.DataFrame(rows), RESULTS / "open_fusion_cat_slices.csv")


def selected_configuration():
    initial = json.loads((OUT / "selection.json").read_text())
    selected = next(case for case in initial if case != "control")
    trees = int(initial[selected][0])
    sets = json.loads((OUT / "feature_sets.json").read_text())
    return selected, selected + "_extended", trees, sets[CASES[selected][0]]


def extend_capacity():
    """Predeclared after T3 peaked at 295, before any V score for the wide model."""
    data = Matrix()
    selected, case, trees, columns = selected_configuration()
    cfg = CASES[selected]
    rows = []

    def extend(fold, phase, checkpoints, seed):
        records, _ = fit(
            data, fold, phase, case, cfg, columns, checkpoints, seed, 10**9
        )
        rows.extend(records)
        save(pd.DataFrame(rows), RESULTS / "open_fusion_cat_extended.csv")

    points = [trees, 400, 550, 700] if trees == max(GRID) else [trees]
    extend("T3", "full", points, SEEDS[0])
    scores = pd.DataFrame(rows).sort_values(["auc", "trees"], ascending=[False, True])
    n = int(scores.iloc[0].trees)
    (OUT / "selection_extended.json").write_text(
        json.dumps({"trees": n, "auc": float(scores.iloc[0].auc)})
    )
    print("LOCKED EXTENDED ON T3", n, scores.iloc[0].auc, flush=True)
    if n == trees:
        return
    extend("T3", "full", [n], SEEDS[1])


def refit_both(fold, seed):
    """Fit once per fold and seed for both frozen capacities; write unique worker outputs."""
    selection = json.loads((OUT / "selection_extended.json").read_text())
    extended = int(selection["trees"])
    winner, case, shallow, columns = selected_configuration()
    data = Matrix()
    records, _ = fit(
        data,
        fold,
        "refit",
        case,
        CASES[winner],
        columns,
        sorted(set([shallow, extended])),
        seed,
        10**9,
    )
    save(pd.DataFrame(records), RESULTS / f"open_fusion_cat_worker_{fold}_{seed}.csv")


def assemble_workers(t3_only=False):
    """Average two seeds in each window and verify row alignment before publishing the local manifest."""
    main_selection = json.loads((OUT / "selection.json").read_text())
    extended = int(json.loads((OUT / "selection_extended.json").read_text())["trees"])
    winner, extended_case, shallow, _ = selected_configuration()
    cases = {"control": int(main_selection["control"][0]), winner: shallow}
    if extended != shallow:
        cases[extended_case] = extended
    nominees = []
    for case, n in cases.items():
        entry = {"name": "fusion_cat_" + case, "family": "fusion_cat"}
        for fold in ["T3", "V", "TEST"]:
            phase = "full" if fold == "T3" else "refit"
            path = OUT / f"{case}_{fold}.parquet"
            entry[fold] = str(path.relative_to(ROOT))
            if t3_only and fold != "T3":
                continue
            storage = extended_case if case == winner and fold != "T3" else case
            files = [
                OUT / f"{phase}_{storage}_{fold}_{seed}_{n}.parquet" for seed in SEEDS
            ]
            a, b = [pd.read_parquet(f).set_index("row_id").probability for f in files]
            assert a.index.equals(b.index) and a.index.is_unique
            mean = ((a + b) * 0.5).rename("probability")
            if fold == "T3" and path.exists() and not t3_only:
                frozen = pd.read_parquet(path).set_index("row_id").probability
                pd.testing.assert_series_equal(mean, frozen, check_exact=True)
            else:
                save(mean.reset_index(), path)
        nominees.append(entry)
    manifest = json.dumps(nominees, indent=2)
    preview = OUT / "nominees_t3.json"
    if t3_only:
        preview.write_text(manifest)
        return
    if preview.exists():
        assert preview.read_text() == manifest
    (OUT / "nominees.json").write_text(manifest)
    audit_predictions()
    results = (
        pd.read_csv(RESULTS / "open_fusion_cat_slices.csv")
        .query("segment=='all'")
        .copy()
    )
    results["trees"] = results.case.str.removeprefix("fusion_cat_").map(cases)
    base = results.drop_duplicates("fold").copy()
    base["case"] = "fusion_cat_control"
    base["trees"] = cases["control"]
    base["finalist_auc"] = base.control_auc
    base[["delta", "ci_low", "ci_high"]] = 0.0
    results = pd.concat([base, results], ignore_index=True)
    save(results, RESULTS / "open_fusion_cat_final.csv")
    screen = pd.read_csv(RESULTS / "open_fusion_cat_runs.csv")
    ext = pd.read_csv(RESULTS / "open_fusion_cat_extended.csv")
    workers = [
        pd.read_csv(x) for x in sorted(RESULTS.glob("open_fusion_cat_worker_*.csv"))
    ]
    allruns = pd.concat([screen, ext, *workers], ignore_index=True).drop_duplicates(
        ["phase", "case", "fold", "seed", "trees"]
    )
    save(allruns, RESULTS / "open_fusion_cat_all_runs.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=["V", "TEST"])
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--assemble", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--extend-only", action="store_true")
    parser.add_argument("--t3-manifest", action="store_true")
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    THREADS = args.threads
    with threadpool_limits(limits=1, user_api="blas"):
        if args.worker:
            refit_both(args.worker, args.seed)
        elif args.assemble:
            assemble_workers()
        elif args.extend_only:
            extend_capacity()
        elif args.t3_manifest:
            assemble_workers(t3_only=True)
        elif args.audit_only:
            audit_predictions()
        else:
            main()
            extend_capacity()
            assemble_workers(t3_only=True)
            for fold in ["V", "TEST"]:
                for seed in SEEDS:
                    refit_both(fold, seed)
            assemble_workers()
