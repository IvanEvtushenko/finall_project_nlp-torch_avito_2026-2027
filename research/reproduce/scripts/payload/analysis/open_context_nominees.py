"""Write the post-selection two-seed candidate and row-keyed predictions for each fold."""

import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss
from open_context import CACHE, DATA, OUT
from discovery import compare


def finalize():
    choice = json.loads((OUT / "open_context_selection.json").read_text())
    family, depth, trees = (choice[k] for k in ("family", "depth", "trees"))
    basename = f"{family}_d{depth}_t{trees}"
    record = {"name": "context_" + basename + "_two_seeds", "family": "context"}
    metrics = []
    for fold in ["T3", "V", "TEST"]:
        copies = [
            pd.read_parquet(CACHE / f"{fold}_{basename}_s{seed}.parquet").set_index(
                "row_id"
            )
            for seed in [42, 91]
        ]
        assert copies[0].index.is_unique and copies[0].index.equals(copies[1].index)
        combined = (copies[0] + copies[1]) / 2
        name = CACHE / f"{fold}_{basename}_two_seeds.parquet"
        combined.reset_index().to_parquet(name, index=False)
        record[fold] = str(name.relative_to(DATA.parent))
        if fold != "TEST":
            held = pd.read_parquet(
                DATA / "research_cache" / f"held_{fold}.parquet",
                columns=["row_id", "clicked", "user_code"],
            ).set_index("row_id")
            base_scores = []
            for seed in [42, 91]:
                with np.load(
                    DATA / "research_cache" / f"pred_{fold}_{seed}_full67.npz"
                ) as predictions:
                    base_scores.append(predictions["prediction"])
            held["base"] = np.mean(base_scores, axis=0)
            truth = held.reindex(combined.index)
            delta, lower, upper = compare(
                truth.clicked.to_numpy(),
                truth.base.to_numpy(),
                combined.prediction.to_numpy(),
                truth.user_code.to_numpy(),
            )
            metrics.append(
                {
                    "fold": fold,
                    "model": record["name"],
                    "auc": roc_auc_score(truth.clicked, combined.prediction),
                    "logloss": log_loss(truth.clicked, combined.prediction),
                    "n": len(combined),
                    "delta_vs_base_two_seeds": delta,
                    "ci_low": lower,
                    "ci_high": upper,
                }
            )
        else:
            expected = pd.read_csv(
                DATA / "sample_submission.csv", usecols=["row_id"]
            ).row_id
            assert (
                np.isfinite(combined.prediction).all()
                and expected.isin(combined.index).all()
                and len(expected) == len(combined)
            )
    pd.DataFrame(metrics).to_csv(OUT / "open_context_nominees.csv", index=False)
    (CACHE / "nominees.json").write_text(json.dumps([record], indent=2))
    print(metrics, flush=True)


if __name__ == "__main__":
    finalize()
