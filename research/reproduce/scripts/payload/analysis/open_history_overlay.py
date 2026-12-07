"""One pre-specified graph signal as a bounded residual to the CatBoost log-odds.

Select the feature and strength only on T3 using the base (or nominated) model,
then persist/reuse the same rule for V and TEST. No fitting on validation rows.
"""

import argparse
import json
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score, log_loss
from open_history import OUT, ROOT, SOURCE, MANIFEST, save_predictions


def features(ids):
    frame = (
        pd.read_parquet(
            OUT / "graph_propagation.parquet",
            columns=[
                "row_id",
                "nbr_ctr",
                "nbr_blend_item_ctr",
                "hist_pop_per_exposure",
                "hist_vs_subcat_share",
            ],
            dtype_backend="pyarrow",
        )
        .set_index("row_id")
        .loc[ids]
    )
    return {col: frame[col].to_numpy(dtype="float64") for col in frame}


def run(use_selected=False, include_test=False):
    key = "selected" if use_selected else "base"
    plan = json.loads(MANIFEST.read_text()) if use_selected else {}
    rec = []
    chosen = None
    for fold in ["T3", "V"] + (["TEST"] if include_test else []):
        if fold == "TEST":
            data = pd.read_parquet(
                SOURCE / "open_projection/TEST.parquet",
                columns=["row_id", "item_prior_ctr"],
            )
        else:
            data = pd.read_parquet(
                SOURCE / "full67.parquet",
                columns=["row_id", "item_prior_ctr", "clicked"],
                filters=[("block", "==", fold)],
            ).set_index("row_id")
            ids = pd.read_parquet(
                SOURCE / f"held_{fold}.parquet", columns=["row_id"]
            ).row_id
            data = data.loc[ids].reset_index()
        ids = data.row_id
        if use_selected:
            if fold == "TEST":
                avg = (
                    pd.read_parquet(OUT / "TEST_selected_mean.parquet")
                    .set_index("row_id")
                    .loc[ids]
                    .prediction.to_numpy()
                )
            else:
                g = plan["group"]
                s = plan["shape"]
                trees = plan["trees"]
                avg = np.mean(
                    [
                        pd.read_parquet(
                            OUT / f"{fold}_{g}_{s}_s{seed}_n{trees}.parquet"
                        )
                        .set_index("row_id")
                        .loc[ids]
                        .prediction.to_numpy()
                        for seed in [42, 91]
                    ],
                    axis=0,
                )
        else:
            if fold == "TEST":
                raise ValueError("base pilot only runs on T3 and V")
            avg = np.mean(
                [
                    np.load(SOURCE / f"pred_{fold}_{seed}_full67.npz")["prediction"]
                    for seed in [42, 91]
                ],
                axis=0,
            )
        graph = features(ids)
        own = np.clip(data.item_prior_ctr.to_numpy(), 1e-5, 1 - 1e-5)
        x = {
            "neighbor_lift": np.clip(
                logit(graph["nbr_blend_item_ctr"]) - logit(own), -1, 1
            ),
            "hist_pop_per_exposure": np.clip(graph["hist_pop_per_exposure"], -3, 3),
            "hist_vs_subcat_share": np.clip(graph["hist_vs_subcat_share"], -3, 3),
        }
        baseline = logit(np.clip(avg, 1e-7, 1 - 1e-7))
        trials = (
            [("hist_pop_per_exposure", 0.0)]
            + [(name, w) for name in x for w in [0.025, 0.05, 0.1, 0.2]]
            if fold == "T3"
            else [chosen]
        )
        for name, w in trials:
            score = expit(baseline + w * np.nan_to_num(x[name]))
            if fold != "TEST":
                auc = roc_auc_score(data.clicked, score)
                rec.append(
                    dict(
                        anchor=key,
                        fold=fold,
                        feature=name,
                        weight=w,
                        auc=auc,
                        delta=auc - roc_auc_score(data.clicked, avg),
                        logloss=log_loss(data.clicked, score),
                    )
                )
            if fold != "T3":
                save_predictions(ids, score, OUT / f"{fold}_{key}_overlay.parquet")
        if fold == "T3":
            best = max(rec, key=lambda a: a["auc"])
            chosen = (best["feature"], best["weight"])
            pred = expit(baseline + chosen[1] * np.nan_to_num(x[chosen[0]]))
            save_predictions(ids, pred, OUT / f"T3_{key}_overlay.parquet")
    pd.DataFrame(rec).to_csv(
        ROOT / f"results/open_history_{key}_overlay.csv", index=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--selected", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    run(args.selected, args.test)
