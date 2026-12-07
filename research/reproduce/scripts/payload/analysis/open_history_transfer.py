"""Measure the fixed history correction on all already-nominated model families."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from open_history import OUT, ROOT, SOURCE


def run():
    report = []
    hist = pd.read_parquet(
        OUT / "graph_propagation.parquet",
        columns=["row_id", "hist_vs_subcat_share"],
        dtype_backend="pyarrow",
    ).set_index("row_id")
    for fold in ["T3", "V"]:
        audit = pd.read_parquet(
            SOURCE / f"held_{fold}.parquet", columns=["row_id", "clicked"]
        )
        ids = audit.row_id
        correction = 0.025 * np.clip(
            hist.loc[ids].hist_vs_subcat_share.to_numpy(dtype="float64"), -3, 3
        )
        for file in sorted(SOURCE.glob("open_*/nominees.json")):
            for rec in json.loads(file.read_text()):
                path = ROOT / rec[fold]
                if not path.exists():
                    continue
                pred = pd.read_parquet(path).set_index("row_id")
                name = next(
                    c
                    for c in ["prediction", "probability", "click_probability"]
                    if c in pred
                )
                p = pred.loc[ids, name].to_numpy(dtype="float64")
                assert len(pred) == len(ids) and np.isfinite(p).all()
                p2 = expit(logit(np.clip(p, 1e-8, 1 - 1e-8)) + correction)
                a, b = [roc_auc_score(audit.clicked, x) for x in [p, p2]]
                report.append(
                    dict(
                        fold=fold,
                        recipe=rec["name"],
                        reference=a,
                        with_fixed_history=b,
                        delta=b - a,
                    )
                )
    pd.DataFrame(report).to_csv(
        ROOT / "results/open_history_overlay_transfer.csv", index=False
    )


if __name__ == "__main__":
    run()
