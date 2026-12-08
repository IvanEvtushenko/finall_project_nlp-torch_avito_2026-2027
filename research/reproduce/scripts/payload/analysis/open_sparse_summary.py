"""Align forecasts by row_id, publish the sparse-family manifest and paired readout."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss

from discovery import compare
from open_sparse import OUT, CACHE, ROOT


def main():
    nominees = []
    stats = []
    variants = {
        "sparse": ["fm_single", "lr_single", "lr_cross", "stable"],
        "leaf": ["leaf_only", "leaf_offset", "stable_leaf_offset"],
    }
    for family, names in variants.items():
        for name in names:
            record = {"name": "open_" + name, "family": family}
            for fold, count in [("T3", 269481), ("V", 200000), ("TEST", 200000)]:
                path = OUT / f"{name}_{fold}.parquet"
                file = pd.read_parquet(path)
                assert (
                    len(file) == count
                    and file.row_id.is_unique
                    and file.probability.between(0, 1).all()
                )
                record[fold] = str(path.relative_to(ROOT))
            nominees.append(record)
    manifest = OUT / "nominees.json"
    pending = manifest.with_suffix(".tmp")
    pending.write_text(json.dumps(nominees, indent=2) + "\n")
    pending.replace(manifest)
    families = [name for names in variants.values() for name in names] + [
        "pair_sparse",
        "pair_leaf",
    ]
    if (OUT / "ffm_V.parquet").exists():
        families += ["ffm"]
    for fold in ["T3", "V"]:
        meta = pd.read_parquet(CACHE / f"held_{fold}.parquet")
        base = np.stack(
            [
                np.load(CACHE / f"pred_{fold}_{s}_{model}.npz")["prediction"]
                for s in (42, 91)
                for model in ["full67", "mean_views", "prev"]
            ]
        ).mean(axis=0)
        for family in families:
            file = OUT / f"{family}_{fold}.parquet"
            if not file.exists():
                continue
            d = pd.read_parquet(file).set_index("row_id")
            pred = d.loc[meta.row_id].probability.to_numpy(np.float64)
            assert np.isfinite(pred).all() and len(d) == len(meta) and d.index.is_unique
            for prop in [1.0, 0.2]:
                prob = (1 - prop) * base + prop * pred
                delta, lo, hi = compare(
                    meta.clicked.to_numpy(), base, prob, meta.user_code.to_numpy()
                )
                stats.append(
                    dict(
                        fold=fold,
                        family=family,
                        model_weight=prop,
                        baseline="previous_mixed_six",
                        baseline_auc=roc_auc_score(meta.clicked, base),
                        auc=roc_auc_score(meta.clicked, prob),
                        logloss=log_loss(meta.clicked, prob),
                        delta=delta,
                        cluster_lo=lo,
                        cluster_hi=hi,
                        correlation=np.corrcoef(base, pred)[0, 1],
                        n=len(meta),
                    )
                )
    pd.DataFrame(stats).to_csv(ROOT / "results/open_sparse_summary.csv", index=False)


if __name__ == "__main__":
    main()
