"""Summarise the locked T3 finalists and compare to equal-seed CatBoost controls."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss
from discovery import compare
from open_cat_search import CACHE, OUT, ROOT, SCORES, SEEDS


def main():
    selection = pd.read_csv(OUT / "selection_T3.csv", index_col="candidate")
    results = []
    slices = []
    for fold in ["T3", "V", "TEST"]:
        manifest = (
            OUT / "held_TEST.parquet"
            if fold == "TEST"
            else CACHE / f"held_{fold}.parquet"
        )
        if not manifest.exists():
            continue
        meta = pd.read_parquet(manifest)
        if not meta.row_id.is_unique:
            raise ValueError(f"{fold} contains duplicated impression keys")
        reference = None
        if fold != "TEST":
            reference = np.mean(
                [
                    np.load(CACHE / f"pred_{fold}_{s}_full67.npz")["prediction"]
                    for s in SEEDS
                ],
                axis=0,
            )
        else:
            template = pd.read_csv(
                ROOT / "data/sample_submission.csv", usecols=["row_id"]
            )
            if set(template.row_id) != set(meta.row_id) or len(meta) != len(template):
                raise ValueError("Invalid TEST coverage")
        individual = {}
        for name, row in selection.iterrows():
            trees = int(row.trees)
            files = [OUT / f"{fold}_{name}_{s}_{trees}.npy" for s in SEEDS]
            if not all(p.is_file() for p in files):
                continue
            preds = [np.load(p) for p in files]
            individual[name] = np.mean(preds, axis=0)
        if not individual:
            continue
        if len(individual) == len(selection):
            individual["mixed_two"] = np.mean(list(individual.values()), axis=0)
        for name, pred in individual.items():
            if (
                len(pred) != len(meta)
                or not np.isfinite(pred).all()
                or np.any((pred < 0) | (pred > 1))
            ):
                raise ValueError("Invalid predictions")
            # Each file is independently joinable by row_id.
            path = OUT / f"predictions_{fold}_{name}.parquet"
            pd.DataFrame({"row_id": meta.row_id, "prediction": pred}).to_parquet(
                path, index=False
            )
            if reference is not None:
                for segment, mask in {
                    "empty_user_history": meta.history_count.eq(0),
                    "user_history_present": meta.history_count.gt(0),
                    "singleton_request": meta.request_show_count.eq(1),
                    "multiple_items_request": meta.request_show_count.gt(1),
                }.items():
                    base_auc = roc_auc_score(meta.clicked[mask], reference[mask])
                    candidate_auc = roc_auc_score(meta.clicked[mask], pred[mask])
                    slices.append(
                        dict(
                            fold=fold,
                            model=name,
                            segment=segment,
                            rows=int(mask.sum()),
                            positives=int(meta.clicked[mask].sum()),
                            base_auc=base_auc,
                            auc=candidate_auc,
                            delta=candidate_auc - base_auc,
                        )
                    )
                delta, lo, hi = compare(
                    meta.clicked.to_numpy(), reference, pred, meta.user_code.to_numpy()
                )
                results.append(
                    dict(
                        fold=fold,
                        model=name,
                        n_rows=len(meta),
                        auc=roc_auc_score(meta.clicked, pred),
                        logloss=log_loss(meta.clicked, pred.astype("float64")),
                        base_two_seed_auc=roc_auc_score(meta.clicked, reference),
                        delta_to_base=delta,
                        delta_ci_low=lo,
                        delta_ci_high=hi,
                    )
                )
    nominees = []
    declared = []
    for candidate in selection.index:
        paths = {
            fold: OUT / f"predictions_{fold}_{candidate}.parquet"
            for fold in ["T3", "V", "TEST"]
        }
        entry = {
            "name": f"cat_{candidate}",
            "family": "cat",
            **{fold: str(path.relative_to(ROOT)) for fold, path in paths.items()},
        }
        declared.append(entry)
        if all(path.is_file() for path in paths.values()):
            nominees.append(entry)
    (OUT / "nominees_t3.json").write_text(json.dumps(declared, indent=2) + "\n")
    if nominees:
        (OUT / "nominees.json").write_text(json.dumps(nominees, indent=2) + "\n")
    pd.DataFrame(results).to_csv(ROOT / "results/open_cat_final.csv", index=False)
    pd.DataFrame(slices).to_csv(ROOT / "results/open_cat_slices.csv", index=False)
    runs = pd.read_csv(SCORES)
    best = selection.index[0]
    trees = int(selection.iloc[0].trees)
    controls = runs.loc[
        (runs.candidate == best)
        & (runs.seed == 42)
        & (runs.trees == trees)
        & runs.fold.isin(["V", "T3"])
        & runs.phase.isin(["base67_control", "without_new_ratios", "refit", "final"])
    ].copy()
    controls["configuration"] = controls.phase.replace(
        {
            "refit": "full",
            "final": "full",
            "base67_control": "tuned_base67",
            "without_new_ratios": "base67_plus_old",
        }
    )
    if controls.configuration.nunique() == 3:
        controls = controls.rename(columns={"auc": "roc_auc"})
        control_scores = controls.pivot(
            index="fold", columns="configuration", values="roc_auc"
        )
        for fold in ["T3", "V"]:
            base = np.load(CACHE / f"pred_{fold}_42_full67.npz")["prediction"]
            truth = pd.read_parquet(
                CACHE / f"held_{fold}.parquet", columns=["clicked"]
            ).clicked
            control_scores.loc[fold, "historical_base67"] = roc_auc_score(truth, base)
        control_scores["delta_tuning"] = (
            control_scores.tuned_base67 - control_scores.historical_base67
        )
        control_scores["delta_old_extra"] = (
            control_scores.base67_plus_old - control_scores.tuned_base67
        )
        control_scores["delta_new_ratios"] = (
            control_scores.full - control_scores.base67_plus_old
        )
        control_scores.to_csv(ROOT / "results/open_cat_ablation.csv")
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()
