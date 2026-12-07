"""Reproduce the selected probabilities and evaluate them against the organizer files by row_id."""

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from discovery import compare
from open_ensemble import (
    CACHE,
    DEST,
    OUT,
    ROOT,
    metadata,
    postprocess,
    predict,
    read_scores,
)
from open_projection import check_submission


def main():
    recipe = json.loads((OUT / "recipe.json").read_text())
    mode, rule = recipe["selected"], recipe["postprocess"]
    weight = {k: np.array(v) for k, v in recipe["weights"][mode].items()}
    offsets = np.array(recipe["offsets"])
    label = mode if rule == "raw" else f"{mode}+{rule}"
    published = pd.read_csv(DEST / "open_leaderboard.csv")
    selected = published[published.submission].set_index("model")
    assert selected.index.tolist() == [label]
    answer = DEST / "open_submission.csv"
    verified = {
        "submission": check_submission(answer),
        "model": label,
        "sha256": hashlib.sha256(answer.read_bytes()).hexdigest(),
        "folds": {},
    }
    slices, comparisons, component_results = [], [], []
    for fold, file in [("T3", "train"), ("V", "val"), ("TEST", "test")]:
        cols = ["row_id", "user_id", "category", "history_count", "day_index", "hour"]
        raw = pd.read_parquet(
            ROOT / "data" / f"{file}.parquet",
            columns=cols + ([] if fold == "TEST" else ["clicked"]),
        )
        if fold == "T3":
            raw = raw.loc[raw.day_index.eq(1) & raw.hour.ge(16)]
        raw = raw.set_index("row_id")
        meta = metadata(fold)
        assert raw.index.is_unique and raw.index.symmetric_difference(meta.index).empty
        meta = meta.loc[raw.index]
        bank = read_scores(recipe["chosen"], fold, meta)
        p = predict(bank, meta, weight, mode)
        p = postprocess(p, meta, rule, offsets)
        if fold == "TEST":
            saved = (
                pd.read_csv(answer).set_index("row_id").click_probability.loc[raw.index]
            )
        else:
            saved = (
                pd.read_parquet(OUT / f"selected_{fold}.parquet")
                .set_index("row_id")
                .prediction.loc[raw.index]
            )
        error = float(np.max(np.abs(p - saved)))
        assert error < 1e-8, (fold, error)
        proj = CACHE / (
            "open_projection/TEST.parquet" if fold == "TEST" else "full67.parquet"
        )
        counts = (
            pd.read_parquet(
                proj,
                columns=["row_id", "user_prior_show_count", "item_prior_show_count"],
                filters=None if fold == "TEST" else [("block", "==", fold)],
            )
            .set_index("row_id")
            .loc[raw.index]
        )
        groups = {
            "all": np.ones(len(raw), bool),
            "empty_history": raw.history_count.eq(0),
            "has_history": raw.history_count.gt(0),
            "singleton": meta.request_show_count.eq(1),
            "multi": meta.request_show_count.gt(1),
            "new_item": counts.item_prior_show_count.eq(0),
            "known_item": counts.item_prior_show_count.gt(0),
            "new_device": counts.user_prior_show_count.eq(0),
            "known_device": counts.user_prior_show_count.gt(0),
        }
        groups.update(
            {str(cat): raw.category.eq(cat) for cat in sorted(raw.category.unique())}
        )
        if fold != "TEST":
            y = raw.clicked.to_numpy()
            np.testing.assert_array_equal(y, meta.clicked.to_numpy())
            base = (
                pd.read_parquet(CACHE / f"open_legacy/mixed_{fold}.parquet")
                .set_index("row_id")
                .prediction.loc[raw.index]
                .to_numpy()
            )
            auc = roc_auc_score(y, saved)
            assert abs(auc - selected.loc[label, f"auc_{fold}"]) < 1e-9
            for rival in ["single", "top3", "tree_plus_neural", "equal"]:
                frozen = {k: np.array(v) for k, v in recipe["weights"][rival].items()}
                rival_prediction = predict(bank, meta, frozen, rival)
                delta, lo, hi = compare(y, rival_prediction, p, raw.user_id.to_numpy())
                comparisons.append(
                    dict(
                        fold=fold,
                        reference=rival,
                        selected=auc,
                        reference_auc=roc_auc_score(y, rival_prediction),
                        delta=delta,
                        ci_low=lo,
                        ci_high=hi,
                    )
                )
            for j, member in enumerate(recipe["chosen"]):
                if max(w[j] for w in weight.values()) <= 1e-8:
                    continue
                reduced = {k: w.copy() for k, w in weight.items()}
                for w in reduced.values():
                    w[j] = 0.0
                if min(w.sum() for w in reduced.values()) < 1e-6:
                    continue
                reduced = {k: w / w.sum() for k, w in reduced.items()}
                alternative = postprocess(
                    predict(bank, meta, reduced, mode), meta, rule, offsets
                )
                delta, lo, hi = compare(y, alternative, p, raw.user_id.to_numpy())
                component_results.append(
                    dict(
                        fold=fold,
                        removed=member["name"],
                        selected=auc,
                        auc_without=roc_auc_score(y, alternative),
                        gain_of_inclusion=delta,
                        ci_low=lo,
                        ci_high=hi,
                    )
                )
        verified["folds"][fold] = {
            "rows": len(raw),
            "row_keys_match": True,
            "max_score_reconstruction_error": error,
        }
        if fold != "TEST":
            verified["folds"][fold].update(
                auc=auc, positives=int(y.sum()), devices=raw.user_id.nunique()
            )
        for segment, mask in groups.items():
            idx = np.asarray(mask)
            record = dict(
                fold=fold,
                segment=segment,
                rows=int(idx.sum()),
                share=float(idx.mean()),
                mean_prediction=float(p[idx].mean()),
            )
            if fold != "TEST":
                estimate, low, high = compare(
                    y[idx], base[idx], p[idx], raw.user_id.to_numpy()[idx]
                )
                record.update(
                    auc=roc_auc_score(y[idx], p[idx]),
                    reference=roc_auc_score(y[idx], base[idx]),
                    ctr=y[idx].mean(),
                    delta=estimate,
                    ci_low=low,
                    ci_high=high,
                )
            slices.append(record)
    pd.DataFrame(slices).to_csv(DEST / "open_final_segments.csv", index=False)
    pd.DataFrame(comparisons).to_csv(DEST / "open_final_comparisons.csv", index=False)
    pd.DataFrame(
        component_results,
        columns=[
            "fold",
            "removed",
            "selected",
            "auc_without",
            "gain_of_inclusion",
            "ci_low",
            "ci_high",
        ],
    ).to_csv(DEST / "open_blend_leave_one_out.csv", index=False)
    (DEST / "open_verification.json").write_text(
        json.dumps(verified, ensure_ascii=False, indent=2)
    )
    print(json.dumps(verified, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
