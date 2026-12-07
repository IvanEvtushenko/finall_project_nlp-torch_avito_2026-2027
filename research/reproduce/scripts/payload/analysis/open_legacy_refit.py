"""Reproduce the two existing contest ensembles row by row and refit the mixed one on TEST."""

import numpy as np
import pandas as pd
from catboost_research import CACHE, PROJECTION, TEAM, boosting, GROUPS, add_extra

OUT = CACHE / "open_legacy"
OUT.mkdir(exist_ok=True)


def run():
    for fold in ["T3", "V"]:
        ids = pd.read_parquet(CACHE / f"held_{fold}.parquet", columns=["row_id"])
        for label, inputs in [
            (
                "mixed",
                [
                    CACHE / f"pred_{fold}_{s}_{v}.npz"
                    for s in [42, 91]
                    for v in ["full67", "mean_views", "prev"]
                ],
            ),
            (
                "base_six",
                [CACHE / f"pred_{fold}_{s}_full67.npz" for s in [42, 91]]
                + [CACHE / f"seed_control_{fold}_{s}.npz" for s in [11, 17, 29, 71]],
            ),
        ]:
            scores = []
            for path in inputs:
                with np.load(path) as pred:
                    scores.append(pred["prediction"])
            ids.assign(prediction=np.mean(scores, axis=0)).to_parquet(
                OUT / f"{label}_{fold}.parquet", index=False
            )
    cfg = boosting.load_config(TEAM / "config/boosting.yaml")
    tr, base, cats = boosting.configured_rows(PROJECTION, ["T1", "T2", "T3", "V"], cfg)
    te, _, _ = boosting.configured_rows(
        CACHE / "open_projection/TEST.parquet", ["TEST"], cfg
    )
    all_preds = []
    for group in ["full67", "prev", "mean_views"]:
        name = OUT / f"{group}_TEST.parquet"
        if name.exists():
            saved = pd.read_parquet(name)
            assert np.array_equal(te.row_id, saved.row_id)
            all_preds.append(saved.prediction.to_numpy())
            continue
        columns = GROUPS[group]
        if columns:
            src = {}
            add_extra(tr, columns, src)
            add_extra(te, columns, src)
        features = base + columns
        train = boosting.make_pool(tr, features, cats, 2)
        test = boosting.make_pool(te, features, cats, 2, with_target=False)
        pred = []
        for seed in [42, 91]:
            mdl = boosting.fit_fixed(
                train, dict(cfg["model"], random_seed=seed, thread_count=2), 157
            )
            pred.append(mdl.predict_proba(test, thread_count=2)[:, 1])
        out = np.mean(pred, axis=0)
        pd.DataFrame({"row_id": te.row_id, "prediction": out}).to_parquet(
            name, index=False
        )
        all_preds.append(out)
    te[["row_id"]].assign(prediction=np.mean(all_preds, axis=0)).to_parquet(
        OUT / "mixed_TEST.parquet", index=False
    )


if __name__ == "__main__":
    run()
