"""Publish the best additive history recipe selected using T3 only (two seeds)."""

import json
import numpy as np
import pandas as pd
from open_history import OUT, ROOT, SOURCE, MANIFEST, save_predictions


def publish():
    plan = json.loads(MANIFEST.read_text())
    name = plan["group"]
    files = {}
    for fold in ["T3", "V", "TEST"]:
        arrays = []
        ids = None
        for seed in [42, 91]:
            with_seed = (
                OUT / f"{fold}_{name}_{plan['shape']}_s{seed}_n{plan['trees']}.parquet"
            )
            frame = pd.read_parquet(with_seed)
            if ids is None:
                ids = frame.row_id
            else:
                assert np.array_equal(ids, frame.row_id)
            arrays.append(frame.prediction.to_numpy())
        target = OUT / f"{fold}_selected_mean.parquet"
        if fold == "TEST":
            expected = pd.read_csv(
                ROOT / "data/sample_submission.csv", usecols=["row_id"]
            )
        else:
            expected = pd.read_parquet(
                SOURCE / f"held_{fold}.parquet", columns=["row_id"]
            )
        assert ids.is_unique and expected.row_id.is_unique
        assert len(ids) == len(expected) and ids.isin(expected.row_id).all()
        prediction = np.mean(arrays, axis=0)
        assert np.isfinite(prediction).all() and np.all(
            (prediction >= 0) & (prediction <= 1)
        )
        save_predictions(ids, prediction, target)
        files[fold] = str(target.relative_to(ROOT))
    doc = [
        dict(
            name=f"history_{name}_{plan['shape']}_{plan['trees']}_two_seeds",
            family="history",
            **files,
        )
    ]
    (OUT / "nominees.json").write_text(json.dumps(doc, indent=2))
    print(doc)


if __name__ == "__main__":
    publish()
