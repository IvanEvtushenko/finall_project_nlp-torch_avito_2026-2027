"""Average CatBoost seeds and test a fixed T3-to-V residual correction on held-out predictions."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import log_loss, roc_auc_score

from discovery import compare

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/research_cache"
RESULTS = ROOT / "results"
BASE = "full67"
SEEDS = (42, 91)


def heldout(fold):
    meta = pd.read_parquet(CACHE / f"held_{fold}.parquet")
    subset = pd.read_parquet(
        CACHE / "full67.parquet",
        columns=["row_id", "block", "user_item_recent_repeat_same_session"],
        filters=[("block", "==", fold)],
    ).set_index("row_id", verify_integrity=True)
    assert meta.row_id.is_unique and len(meta) == len(subset)
    flag = subset.loc[meta.row_id, "user_item_recent_repeat_same_session"]
    assert flag.notna().all()
    meta["short_repeat"] = flag.to_numpy(dtype=int)
    split = "train" if fold == "T3" else "val"
    original = pd.read_parquet(
        ROOT / "data" / f"{split}.parquet",
        columns=["row_id", "request_id", "clicked", "hour"],
        dtype_backend="pyarrow",
    ).set_index("row_id", verify_integrity=True)
    aligned = original.loc[meta.row_id]
    np.testing.assert_array_equal(aligned.clicked, meta.clicked)
    meta["request_code"] = pd.factorize(aligned.request_id)[0]
    meta["start_hour"] = 4 * (aligned.hour.to_numpy(dtype=int) // 4)
    return meta


def read_predictions(fold, seed, name, size):
    with np.load(CACHE / f"pred_{fold}_{seed}_{name}.npz") as saved:
        p = saved["prediction"]
    assert len(p) == size and np.isfinite(p).all() and np.all((0 < p) & (p < 1))
    return p


def groups(meta, mode):
    size = meta.request_show_count.clip(upper=3).to_numpy(dtype=int)
    repeat = meta.short_repeat.to_numpy()
    if mode == "request_size":
        return size
    if mode == "short_repeat":
        return repeat
    return 2 * size + repeat


def group_offsets(p, y, labels):
    # Regularized logistic intercept per group, with the original logit as fixed offset.
    # A zero-centred N(0, 0.12^2) prior keeps estimates with very few clicks near zero.
    offsets = {}
    logits = logit(p)
    for group in np.unique(labels):
        mask = labels == group
        lgt, target = logits[mask], y[mask]
        shift = 0.0
        precision = 1 / 0.12**2
        for _ in range(20):
            fitted = expit(lgt + shift)
            step = ((target - fitted).sum() - precision * shift) / (
                (fitted * (1 - fitted)).sum() + precision
            )
            shift += step
            if abs(step) < 1e-10:
                break
        offsets[int(group)] = shift
    return offsets


def score(y, user, pred, base, **keys):
    delta, lo, hi = compare(y, base, pred, user)
    return dict(
        **keys,
        rows=len(y),
        auc=roc_auc_score(y, pred),
        reference_auc=roc_auc_score(y, base),
        delta=delta,
        ci_low=lo,
        ci_high=hi,
        logloss=log_loss(y, pred),
    )


def within_request(meta, prediction):
    """A positive/negative pair per request, weighted by the number of such pairs."""
    data = pd.DataFrame(
        {"request": meta.request_code, "clicked": meta.clicked, "p": prediction}
    )
    data = data.loc[meta.request_show_count.gt(1)].copy()
    data["positive_rank"] = (
        data.groupby("request").p.rank(method="average") * data.clicked
    )
    agg = data.groupby("request").agg(
        rows=("clicked", "size"),
        pos=("clicked", "sum"),
        pos_rank=("positive_rank", "sum"),
    )
    pairs = agg.pos * (agg.rows - agg.pos)
    credit = agg.pos_rank - agg.pos * (agg.pos + 1) / 2
    return {
        "mixed_requests": int(pairs.gt(0).sum()),
        "pairs": int(pairs.sum()),
        "within_auc": credit.sum() / pairs.sum(),
    }


def run():
    # The candidate names and order of comparisons are fixed prior to inspecting V.
    # The sweep's primary cases are single changes to the 157-tree full model.
    runs = pd.read_csv(RESULTS / "catboost_research.csv")
    runs = runs[runs.reference.eq(BASE) & runs.trees.eq(157)]
    # Compare mixing predictions and combining features for the very same two
    # mechanisms, chosen by the earlier T3 screen without using V scores.
    selection = pd.read_csv(RESULTS / "catboost_research_selection.csv")
    chosen = selection.loc[selection.selected, "model"].tolist()
    rows, adjustments, within, windows, base_scores, metas = [], [], [], [], {}, {}
    for fold in ["T3", "V"]:
        meta = heldout(fold)
        metas[fold] = meta
        y = meta.clicked.to_numpy()
        users = meta.user_code.to_numpy()
        available = runs[runs.fold.eq(fold)].groupby("model").seed.nunique()
        all_seeds = sorted(available[available == len(SEEDS)].index)
        blends = {}
        for case in [BASE] + [n for n in all_seeds if n != BASE]:
            preds = [read_predictions(fold, seed, case, len(meta)) for seed in SEEDS]
            mean = np.mean(preds, axis=0)
            blends[case] = mean
            if case == BASE:
                base_scores[fold] = mean
                for seed, ref in zip(SEEDS, preds):
                    rows.append(
                        score(
                            y,
                            users,
                            mean,
                            ref,
                            fold=fold,
                            method="seed_average",
                            model=case,
                            reference=f"{BASE}_seed_{seed}",
                        )
                    )
            rows.append(
                score(
                    y,
                    users,
                    mean,
                    blends[BASE],
                    fold=fold,
                    method="seed_average",
                    model=case,
                    reference=f"{BASE}_seed_average",
                )
            )
            within.append(dict(fold=fold, model=case, **within_request(meta, mean)))
        if chosen:
            missing = set(chosen) - set(blends)
            if missing:
                raise ValueError(
                    f"{fold} needs second-seed predictions for {sorted(missing)}"
                )
            blend = np.mean([blends[n] for n in [BASE, *chosen]], axis=0)
            rows.append(
                score(
                    y,
                    users,
                    blend,
                    blends[BASE],
                    fold=fold,
                    method="selected_blend",
                    model="+".join([BASE, *chosen]),
                    reference=f"{BASE}_seed_average",
                )
            )
            within.append(
                dict(
                    fold=fold,
                    model="+".join([BASE, *chosen]),
                    **within_request(meta, blend),
                )
            )
            blends["+".join([BASE, *chosen])] = blend
        for case, pred in blends.items():
            for hour, idx in meta.groupby("start_hour").indices.items():
                auc = roc_auc_score(y[idx], pred[idx])
                ref_auc = roc_auc_score(y[idx], blends[BASE][idx])
                windows.append(dict(fold=fold, model=case, start_hour=int(hour),
                                    rows=len(idx), clicks=int(y[idx].sum()),
                                    auc=auc, ref_auc=ref_auc, delta=auc-ref_auc))
    # T3 targets are all released at the train/val boundary. Only V is an evaluation here.
    t3, val = metas["T3"], metas["V"]
    for mode in ["request_size", "short_repeat", "request_size_and_repeat"]:
        gtrain, gval = groups(t3, mode), groups(val, mode)
        offsets = group_offsets(base_scores["T3"], t3.clicked.to_numpy(), gtrain)
        changes = np.array([offsets.get(int(g), 0.0) for g in gval])
        corrected = expit(logit(base_scores["V"]) + changes)
        rows.append(
            score(
                val.clicked.to_numpy(),
                val.user_code.to_numpy(),
                corrected,
                base_scores["V"],
                fold="V",
                method="t3_group_offset",
                model=mode,
                reference=f"{BASE}_seed_average",
            )
        )
        for g, offset in offsets.items():
            idx = gtrain == g
            adjustments.append(
                {
                    "grouping": mode,
                    "group": g,
                    "t3_rows": int(idx.sum()),
                    "t3_clicks": int(t3.clicked.to_numpy()[idx].sum()),
                    "t3_mean_prediction": float(base_scores["T3"][idx].mean()),
                    "log_odds_offset": offset,
                    "v_rows": int((gval == g).sum()),
                }
            )
    pd.DataFrame(rows).to_csv(RESULTS / "catboost_blends.csv", index=False)
    pd.DataFrame(adjustments).to_csv(
        RESULTS / "catboost_group_offsets.csv", index=False
    )
    pd.DataFrame(within).to_csv(RESULTS / "catboost_within_request.csv", index=False)
    pd.DataFrame(windows).to_csv(RESULTS / "catboost_time_slices.csv", index=False)


if __name__ == "__main__":
    run()
