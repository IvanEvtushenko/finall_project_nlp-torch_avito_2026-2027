"""Select a history-present gate on T3; transfer exactly to V and TEST."""

import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss
from open_history import OUT, SOURCE, MANIFEST, ROOT, save_predictions


def predictions(fold, group, shape, trees):
    frames = []
    for seed in [42, 91]:
        path = OUT / f"{fold}_{group}_{shape}_s{seed}_n{trees}.parquet"
        frame = pd.read_parquet(path)
        if frames:
            assert np.array_equal(frame.row_id, frames[0].row_id)
        frames.append(frame)
    return frames[0].row_id, np.mean([f.prediction for f in frames], axis=0)


def run(test):
    plan = json.loads(MANIFEST.read_text())
    rows = []
    selected = None
    for fold in ["T3", "V"] + (["TEST"] if test else []):
        ids, full = predictions(fold, plan["group"], plan["shape"], plan["trees"])
        compare_ids, base = predictions(fold, "base", plan["shape"], plan["trees"])
        assert np.array_equal(ids, compare_ids)
        if fold == "TEST":
            needs = pd.read_parquet(
                SOURCE / "open_projection/TEST.parquet",
                columns=["row_id", "history_count"],
            )
        else:
            needs = pd.read_parquet(
                SOURCE / f"held_{fold}.parquet",
                columns=["row_id", "clicked", "history_count"],
            )
        meta = needs.set_index("row_id").loc[ids]
        # Score gate via a short fixed grid. Implicitly weight 0 off the selected support.
        masks = {
            "all": np.ones(len(ids), bool),
            "any_history": meta.history_count.to_numpy() > 0,
            "long_history": meta.history_count.to_numpy() >= 3,
        }
        if fold == "T3":
            candidates = [(a, b) for a in masks for b in [0.0, 0.5, 1.0]]
        else:
            candidates = [selected]
        for gate, alpha in candidates:
            pred = base.copy()
            jj = masks[gate]
            pred[jj] = (1 - alpha) * base[jj] + alpha * full[jj]
            if fold != "TEST":
                rows.append(
                    dict(
                        fold=fold,
                        gate=gate,
                        weight=alpha,
                        rows=len(ids),
                        active=int(jj.sum()),
                        auc=roc_auc_score(meta.clicked, pred),
                        logloss=log_loss(meta.clicked, pred),
                    )
                )
            if fold != "T3":
                save_predictions(ids, pred, OUT / f"{fold}_gate_mean.parquet")
        if fold == "T3":
            winning = max(rows, key=lambda a: a["auc"])
            selected = (winning["gate"], winning["weight"])
            active = masks[selected[0]]
            p = base.copy()
            p[active] = (1 - selected[1]) * base[active] + selected[1] * full[active]
            save_predictions(ids, p, OUT / "T3_gate_mean.parquet")
    pd.DataFrame(rows).to_csv(ROOT / "results/open_history_gate.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    run(parser.parse_args().test)
