"""Where do both seed-averaged context and baseline classifiers gain or lose AUC?"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from open_context import CACHE, DATA, OUT, PROJECTION


def run():
    rows = []
    for fold in ["T3", "V"]:
        truth = pd.read_parquet(
            DATA / "research_cache" / f"held_{fold}.parquet",
            columns=["row_id", "clicked"],
        ).set_index("row_id")
        seed_scores = []
        echo_scores = []
        for seed in [42, 91]:
            with np.load(
                DATA / "research_cache" / f"pred_{fold}_{seed}_full67.npz"
            ) as f:
                seed_scores.append(f["prediction"])
            echo = pd.read_parquet(CACHE / f"{fold}_echo_d9_t157_s{seed}.parquet")
            echo_scores.append(echo.set_index("row_id").loc[truth.index, "prediction"])
        truth["base"] = np.mean(seed_scores, axis=0)
        truth["echo"] = np.mean(echo_scores, axis=0)
        fields = ["request_show_count", "item_prior_show_count"]
        keys = pd.read_parquet(
            PROJECTION, columns=["row_id", *fields], filters=[("block", "==", fold)]
        ).set_index("row_id")
        observed = truth.join(keys, validate="1:1")
        assert observed[fields].notna().all().all()
        observed["request_size"] = pd.cut(
            observed.request_show_count, [0, 1, 2, np.inf], labels=["1", "2", "3+"]
        )
        observed["prior_item_shows"] = pd.cut(
            observed.item_prior_show_count,
            [-1, 0, 19, 99, np.inf],
            labels=["0", "1-19", "20-99", "100+"],
        )
        for view in ["request_size", "prior_item_shows"]:
            for name, group in observed.groupby(view, observed=True):
                auc_base = roc_auc_score(group.clicked, group.base)
                auc_echo = roc_auc_score(group.clicked, group.echo)
                rows.append(
                    {
                        "fold": fold,
                        "view": view,
                        "group": name,
                        "n": len(group),
                        "clicks": int(group.clicked.sum()),
                        "auc_base": auc_base,
                        "auc_echo": auc_echo,
                        "delta": auc_echo - auc_base,
                    }
                )
    pd.DataFrame(rows).to_csv(OUT / "open_context_slices.csv", index=False)


if __name__ == "__main__":
    run()
