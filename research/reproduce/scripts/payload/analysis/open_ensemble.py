"""Combine out-of-time probabilities. Select component names and mixture on T3; assess on V."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score, log_loss
from threadpoolctl import threadpool_limits

from discovery import compare
from open_projection import check_submission

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/research_cache"
DEST = ROOT / "results"
OUT = CACHE / "open_ensemble"
OUT.mkdir(exist_ok=True)
SEED = 192721
MODES = [
    "single",
    "top3",
    "equal",
    "tree_plus_neural",
    "greedy_auc",
    "rank",
    "rank_shrink",
    "slice_rank",
]
PROBABILITY_MODES = {"single", "top3", "equal", "tree_plus_neural", "greedy_auc"}
POST_RULES = ["raw", "history", "groups", "history_groups"]
SPLITS = ["T3", "V", "TEST"]


def extras():
    def record(name, family, paths):
        return {
            "name": name,
            "family": family,
            **{f: str(p.relative_to(ROOT)) for f, p in zip(SPLITS, paths)},
        }

    data = [
        record(
            "legacy_mixed6",
            "legacy",
            [CACHE / "open_legacy" / f"mixed_{f}.parquet" for f in SPLITS],
        )
    ]
    for k in ["feedback", "joint"]:
        s = CACHE / f"open_{k}" / "selection.json"
        if not s.exists():
            raise FileNotFoundError(s)
        for case, trees in json.loads(s.read_text()):
            data.append(
                record(
                    f"{k}_{case}_{trees}",
                    k,
                    [s.parent / f"{case}_{f}_{trees}.parquet" for f in SPLITS],
                )
            )
    return data


def nominees(t3_only=False):
    data = extras()
    sources = [
        "open_boost",
        "open_cat",
        "open_context",
        "open_history",
        "open_neural",
        "open_release",
        "open_sparse",
        "open_semantic",
        "open_semantic_cat",
        "open_fusion_cat",
        "open_extra",
    ]
    for src in sources:
        name = CACHE / src / "nominees.json"
        preregistration = name.with_name("nominees_t3.json")
        if t3_only and preregistration.exists():
            name = preregistration
        if not name.exists():
            raise FileNotFoundError(name)
        data += json.loads(name.read_text())
    names = [r["name"] for r in data]
    if len(set(names)) != len(names):
        raise ValueError("Nonunique nominee names")
    return data


def metadata(fold):
    if fold == "TEST":
        q = pd.read_parquet(
            CACHE / "open_projection/TEST.parquet",
            columns=[
                "row_id",
                "time_minute",
                "user_code",
                "request_show_count",
                "history_count",
                "clicked",
            ],
        )
    else:
        q = pd.read_parquet(CACHE / f"held_{fold}.parquet")
        d = pd.read_parquet(
            CACHE / "full67.parquet",
            columns=["row_id", "time_minute"],
            filters=[("block", "==", fold)],
        )
        q = q.merge(d, on="row_id", how="left", validate="one_to_one")
    assert q.row_id.is_unique and not q.time_minute.isna().any()
    q = q.set_index("row_id")
    history = pd.read_parquet(
        CACHE / "open_history/graph_propagation.parquet",
        columns=["row_id", "hist_vs_subcat_share"],
    ).set_index("row_id")
    q["hist_vs_subcat_share"] = history.hist_vs_subcat_share.reindex(q.index)
    if not np.isfinite(q.hist_vs_subcat_share).all():
        raise ValueError(f"Incomplete history correction for {fold}")
    return q


def read_scores(items, fold, meta):
    cols = []
    for r in items:
        d = pd.read_parquet(ROOT / r[fold]).set_index("row_id")
        c = next(
            (x for x in ["prediction", "probability", "click_probability"] if x in d),
            None,
        )
        if c is None or len(d) != len(meta) or not d.index.is_unique:
            raise ValueError(f"Invalid predictions {r['name']} {fold}: {list(d)}")
        p = d[c].reindex(meta.index).to_numpy("float64")
        if not (np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()):
            raise ValueError(f"Missing or out of bounds {r['name']} {fold}")
        cols.append(p)
    return np.column_stack(cols)


def solve(x, y, prior, strength, seed):
    """Minimise regularised pairwise logistic loss for a nonnegative convex mixture."""
    rng = np.random.default_rng(seed)
    n = min(260000, max(25000, len(y) * 2))
    pos = rng.choice(np.flatnonzero(y == 1), n)
    neg = rng.choice(np.flatnonzero(y == 0), n)
    diff = np.ascontiguousarray((x[pos] - x[neg]) * 3.0)

    def objective(w):
        s = diff @ w
        z = w - prior
        return np.logaddexp(0.0, -s).mean() + strength * (z @ z), -(
            expit(-s) @ diff
        ) / n + 2 * strength * z

    fit = minimize(
        objective,
        prior,
        jac=True,
        method="SLSQP",
        bounds=[(0, 1)] * len(prior),
        constraints=[
            {
                "type": "eq",
                "fun": lambda w: w.sum() - 1,
                "jac": lambda w: np.ones_like(w),
            }
        ],
        options={"ftol": 1e-10, "maxiter": 80},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    w = np.maximum(fit.x, 0)
    return w / w.sum()


def strata(meta):
    return meta.history_count.gt(0).to_numpy("int8") + 2 * meta.request_show_count.gt(
        1
    ).to_numpy("int8")


def greedy_auc(x, y):
    """Approximate ensemble selection on a fixed stratified sample; evaluate on the next hours."""
    rng = np.random.default_rng(SEED)
    sample = np.concatenate(
        [
            rng.choice(
                np.flatnonzero(y == k), min(24000, (y == k).sum()), replace=False
            )
            for k in (0, 1)
        ]
    )
    target = y[sample]
    candidates = x[sample]
    total = np.zeros(len(sample))
    counts = np.zeros(x.shape[1])
    best_auc = -np.inf
    for step in range(1, 21):
        auction = [roc_auc_score(target, total + q) for q in candidates.T]
        winner = int(np.argmax(auction))
        total += candidates[:, winner]
        counts[winner] += 1
        if auction[winner] > best_auc:
            best_auc = auction[winner]
            best = counts.copy() / step
    return best


def representatives(items, p, y, mask):
    score = [roc_auc_score(y[mask], q[mask]) for q in p.T]
    families = dict.fromkeys(r["family"] for r in items)
    return [
        max(
            (j for j, r in enumerate(items) if r["family"] == family),
            key=score.__getitem__,
        )
        for family in families
    ]


def fit_mode(p, meta, mask, mode, items):
    y = meta.clicked.to_numpy("int8")[mask]
    x = p[mask]
    n = x.shape[1]
    prior = np.full(n, 1 / n)
    if mode == "tree_plus_neural":
        trees = [
            j
            for j, r in enumerate(items)
            if r["family"] not in {"neural", "sparse", "leaf"}
        ]
        neural = [j for j, r in enumerate(items) if r["family"] == "neural"]
        w = np.zeros(n)
        for group in (trees, neural):
            w[max(group, key=lambda j: roc_auc_score(y, x[:, j]))] = 0.5
        return {"default": w}
    if mode == "greedy_auc":
        return {"default": greedy_auc(x, y)}
    if mode in ["single", "top3"]:
        k = 1 if mode == "single" else min(3, n)
        best = np.argsort([roc_auc_score(y, x[:, j]) for j in range(n)])[::-1][:k]
        w = np.zeros(n)
        w[best] = 1 / k
        return {"default": w}
    if mode == "equal":
        return {"default": prior}
    logits = logit(np.clip(x, 1e-6, 1 - 1e-6))
    w = solve(logits, y, prior, 0.018 if mode == "rank_shrink" else 0.001, SEED)
    by = {"default": w}
    if mode == "slice_rank":
        pop = strata(meta)[mask]
        for g in np.unique(pop):
            sel = pop == g
            if (y[sel] == 1).sum() >= 350 and sel.sum() >= 3000:
                by[str(int(g))] = solve(
                    logits[sel], y[sel], w, 0.045, SEED + int(g) + 1
                )
    return by


def predict(p, meta, by, mode):
    if mode in PROBABILITY_MODES:
        return np.clip(p @ by["default"], 1e-8, 1 - 1e-8)
    x = logit(np.clip(p, 1e-6, 1 - 1e-6))
    out = x @ by["default"]
    for k, w in by.items():
        if k != "default":
            g = strata(meta) == int(k)
            out[g] = x[g] @ w
    return expit(out)


def calibration_groups(meta):
    history = np.searchsorted([1, 4, 16], meta.history_count.to_numpy(), side="right")
    n_ad = np.minimum(meta.request_show_count.to_numpy(), 4)
    return 4 * history + n_ad - 1


def offsets(p, meta):
    """Regularised intercepts learned on historical out-of-time probabilities."""
    groups = calibration_groups(meta)
    result = np.zeros(16)
    for group in np.unique(groups):
        used = groups == group
        z = logit(np.clip(p[used], 1e-6, 1 - 1e-6))
        observed = meta.clicked.to_numpy()[used].sum()
        offset = 0.0
        for _ in range(6):
            estimate = expit(z + offset)
            offset -= (estimate.sum() - observed + 180 * offset) / (
                (estimate * (1 - estimate)).sum() + 180
            )
        result[int(group)] = np.clip(offset, -0.35, 0.35)
    return result


def postprocess(p, meta, rule, corrections):
    if rule == "raw":
        return p
    z = logit(np.clip(p, 1e-8, 1 - 1e-8))
    if rule in {"history", "history_groups"}:
        z += 0.025 * np.clip(meta.hist_vs_subcat_share.to_numpy(), -3.0, 3.0)
    if rule in {"groups", "history_groups"}:
        z += corrections[calibration_groups(meta).astype(int)]
    return expit(z)


def write_submission(manifest, output):
    test = metadata("TEST")
    mode, rule = manifest["selected"], manifest["postprocess"]
    chosen = manifest["chosen"]
    weights = {k: np.array(v) for k, v in manifest["weights"][mode].items()}
    active = [
        j for j in range(len(chosen)) if any(w[j] > 1e-12 for w in weights.values())
    ]
    scores = read_scores([chosen[j] for j in active], "TEST", test)
    weights = {k: w[active] / w[active].sum() for k, w in weights.items()}
    final = postprocess(
        predict(scores, test, weights, mode), test, rule, np.array(manifest["offsets"])
    )
    template = pd.read_csv(
        ROOT / "data/sample_submission.csv", dtype={"row_id": "string"}
    )
    template["click_probability"] = (
        pd.Series(final, index=test.index).loc[template.row_id].to_numpy()
    )
    template.to_csv(output, index=False)
    print(check_submission(output))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-test", action="store_true", help="Only compute local diagnostics"
    )
    parser.add_argument(
        "--lock-only",
        action="store_true",
        help="Select and save the recipe using only T3; stop before loading V or TEST",
    )
    parser.add_argument(
        "--evaluate-recipe",
        type=Path,
        help="Score an already locked recipe and the fixed comparison arms without fitting weights",
    )
    parser.add_argument(
        "--apply-recipe",
        type=Path,
        help="Reuse a frozen recipe and its component TEST probabilities",
    )
    parser.add_argument(
        "--postprocess-override",
        choices=POST_RULES,
        help="Apply a named diagnostic adjustment when replaying the recipe",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEST / "open_submission.csv",
        help="Destination of the contest CSV",
    )
    args = parser.parse_args()
    if args.apply_recipe:
        manifest = json.loads(args.apply_recipe.read_text())
        if args.postprocess_override:
            manifest["postprocess"] = args.postprocess_override
        write_submission(manifest, args.output)
        return
    if args.postprocess_override:
        parser.error("--postprocess-override requires --apply-recipe")
    if args.evaluate_recipe:
        manifest = json.loads(args.evaluate_recipe.read_text())
        meta = metadata("T3")
        evaluate_recipe(
            manifest, meta, read_scores(manifest["nominees"], "T3", meta), args
        )
        return
    items = nominees(t3_only=args.lock_only)
    mt = metadata("T3")
    all_t = read_scores(items, "T3", mt)
    # Choose just one per source family using T3, including groups that never win alone.
    yt = mt.clicked.to_numpy(dtype=int)
    full_mask = np.ones(len(mt), bool)
    chosen = representatives(items, all_t, yt, full_mask)
    chosen_items = [items[j] for j in chosen]
    px = all_t[:, chosen]
    raw_hours = mt.time_minute.to_numpy() % 1440 // 60
    # Forward check inside T3. The second half remains unseen by the weight solver here.
    fit_mask = raw_hours < 20
    early_choice = representatives(items, all_t, yt, fit_mask)
    early_items = [items[j] for j in early_choice]
    early_scores = all_t[:, early_choice]
    folds = []
    for mode in MODES:
        prelim = fit_mode(early_scores, mt, fit_mask, mode, early_items)
        held = predict(early_scores[~fit_mask], mt.loc[~fit_mask], prelim, mode)
        folds.append(
            dict(
                mode=mode,
                evening_check_auc=roc_auc_score(yt[~fit_mask], held),
                evening_rows=len(held),
            )
        )
    score = pd.DataFrame(folds).sort_values(
        ["evening_check_auc", "mode"], ascending=[False, True]
    )
    mode = score.iloc[0]["mode"]
    first_weights = fit_mode(early_scores, mt, fit_mask, mode, early_items)
    first_predictions = predict(early_scores, mt, first_weights, mode)
    early_offsets = offsets(first_predictions[fit_mask], mt.loc[fit_mask])
    rules = POST_RULES
    post_scores = []
    for rule in rules:
        late = mt.loc[~fit_mask]
        candidate = postprocess(first_predictions[~fit_mask], late, rule, early_offsets)
        post_scores.append(dict(rule=rule, auc=roc_auc_score(yt[~fit_mask], candidate)))
    post = pd.DataFrame(post_scores).sort_values("auc", ascending=False, kind="stable")
    rule = post.iloc[0]["rule"]
    post.to_csv(DEST / "open_blend_adjustments.csv", index=False)
    # Freeze all recipes (and single nominated submission) before reading validation labels.
    weights = {m: fit_mode(px, mt, full_mask, m, chosen_items) for m in MODES}
    fitted_offsets = offsets(predict(px, mt, weights[mode], mode), mt)
    serial = {m: {k: w.tolist() for k, w in by.items()} for m, by in weights.items()}
    manifest = {
        "criterion": "max 20:00-24:00 T3 AUC after fitting 16:00-20:00 weights; refit weights on T3",
        "selected": mode,
        "postprocess": rule,
        "offsets": fitted_offsets.tolist(),
        "nominees": items,
        "chosen": chosen_items,
        "early_chosen": [it["name"] for it in early_items],
        "weights": serial,
    }
    (OUT / "recipe.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    (DEST / "open_recipe.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False)
    )
    score.to_csv(DEST / "open_blend_selection.csv", index=False)
    if args.lock_only:
        print("Locked on T3:", mode, rule)
        print(score.to_string(index=False))
        return
    evaluate_recipe(manifest, mt, all_t, args)


def evaluate_recipe(manifest, mt, all_t, args):
    items = manifest["nominees"]
    indices = {r["name"]: j for j, r in enumerate(items)}
    chosen = [indices[r["name"]] for r in manifest["chosen"]]
    px = all_t[:, chosen]
    mode, rule = manifest["selected"], manifest["postprocess"]
    fitted_offsets = np.array(manifest["offsets"])
    weights = {
        m: {k: np.array(w) for k, w in group.items()}
        for m, group in manifest["weights"].items()
    }
    mv = metadata("V")
    all_v = read_scores(items, "V", mv)
    pv = all_v[:, chosen]
    yt = mt.clicked.to_numpy()
    yv = mv.clicked.to_numpy()
    idx = next(j for j, r in enumerate(items) if r["name"] == "legacy_mixed6")
    rows = []
    bytime = []

    def add(name, family, pt, v, selected, kind):
        row = dict(model=name, family=family, kind=kind, submission=bool(selected))
        for f, meta, p, y, b in [
            ("T3", mt, pt, yt, all_t[:, idx]),
            ("V", mv, v, yv, all_v[:, idx]),
        ]:
            result = compare(y, b, p, meta.user_code.to_numpy())
            row.update(
                {
                    f"auc_{f}": roc_auc_score(y, p),
                    f"logloss_{f}": log_loss(y, p),
                    f"delta_{f}": result[0],
                    f"ci_low_{f}": result[1],
                    f"ci_high_{f}": result[2],
                }
            )
            h = meta.time_minute.to_numpy() % 1440 // 60
            for key, mask in [
                ("empty_history", meta.history_count.eq(0)),
                ("has_history", meta.history_count.gt(0)),
                ("singleton", meta.request_show_count.eq(1)),
                ("multi", meta.request_show_count.gt(1)),
            ] + [
                (f"hour_{start}", (h >= start) & (h < start + 4))
                for start in range(0, 24, 4)
            ]:
                if mask.sum() > 0:
                    bytime.append(
                        dict(
                            model=name,
                            fold=f,
                            segment=key,
                            rows=int(mask.sum()),
                            clicks=int(y[mask].sum()),
                            auc=roc_auc_score(y[mask], p[mask]),
                            reference_auc=roc_auc_score(y[mask], b[mask]),
                        )
                    )
        rows.append(row)

    for i, r in enumerate(items):
        add(r["name"], r["family"], all_t[:, i], all_v[:, i], False, "nominee")
    for m in MODES:
        t = predict(px, mt, weights[m], m)
        v = predict(pv, mv, weights[m], m)
        add(m, "ensemble", t, v, m == mode and rule == "raw", "mixture")
        if m == mode:
            for other in POST_RULES[1:]:
                st = postprocess(t, mt, other, fitted_offsets)
                sv = postprocess(v, mv, other, fitted_offsets)
                add(m + "+" + other, "ensemble", st, sv, other == rule, "postprocess")
            t = postprocess(t, mt, rule, fitted_offsets)
            v = postprocess(v, mv, rule, fitted_offsets)
            for fold, meta, p in [("T3", mt, t), ("V", mv, v)]:
                pd.DataFrame({"row_id": meta.index, "prediction": p}).to_parquet(
                    OUT / f"selected_{fold}.parquet", index=False
                )
    board = pd.DataFrame(rows).sort_values("auc_V", ascending=False)
    board.to_csv(DEST / "open_leaderboard.csv", index=False)
    pd.DataFrame(bytime).to_csv(DEST / "open_leaderboard_slices.csv", index=False)
    if not args.skip_test:
        write_submission(manifest, args.output)
    print("Locked recipe", mode, rule)
    print(
        board[["model", "auc_T3", "auc_V", "delta_V"]].head(14).to_string(index=False)
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
