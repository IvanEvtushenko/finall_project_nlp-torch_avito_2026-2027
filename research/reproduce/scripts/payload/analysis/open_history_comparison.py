"""Paired uncertainty and covered-population checks for the T3-selected recipe."""

import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from open_history import ROOT, SOURCE, MANIFEST
from discovery import compare
from open_history_gate import predictions


def run():
    plan = json.loads(MANIFEST.read_text())
    records = []
    for fold in ["T3", "V"]:
        ids, candidate = predictions(fold, plan["group"], plan["shape"], plan["trees"])
        rid, base = predictions(fold, "base", plan["shape"], plan["trees"])
        assert np.array_equal(ids, rid)
        meta = (
            pd.read_parquet(
                SOURCE / f"held_{fold}.parquet",
                columns=["row_id", "user_code", "clicked", "history_count"],
            )
            .set_index("row_id")
            .loc[ids]
        )
        y = meta.clicked.to_numpy()
        users = meta.user_code.to_numpy()
        cnt = meta.history_count.to_numpy()
        references = {"full67": base}
        if plan["shape"] == "d9" and plan["trees"] == 157:
            # The earlier 73-input model contains the same four context and two
            # cosine features, in their original order, but no open-history features.
            held_ids = pd.read_parquet(
                SOURCE / f"held_{fold}.parquet", columns=["row_id"]
            ).row_id
            assert np.array_equal(held_ids, ids)
            pair = []
            for seed in [42, 91]:
                with np.load(SOURCE / f"pred_{fold}_{seed}_joint_t3.npz") as cached:
                    pair.append(cached["prediction"])
            references["joint73_existing_order"] = np.mean(pair, axis=0)
        for reference, control in references.items():
            for name, mask in [
                ("all", np.ones(len(y), bool)),
                ("empty", cnt == 0),
                ("nonempty", cnt > 0),
                ("long", cnt >= 3),
            ]:
                delta, low, high = compare(
                    y[mask], control[mask], candidate[mask], users[mask]
                )
                records.append(
                    dict(
                        fold=fold,
                        reference=reference,
                        population=name,
                        rows=int(mask.sum()),
                        users=int(np.unique(users[mask]).size),
                        recipe=plan["group"],
                        auc=roc_auc_score(y[mask], candidate[mask]),
                        base_auc=roc_auc_score(y[mask], control[mask]),
                        delta=delta,
                        ci_low=low,
                        ci_high=high,
                    )
                )
    pd.DataFrame(records).to_csv(ROOT / "results/open_history_paired.csv", index=False)


if __name__ == "__main__":
    run()
