"""Export named neural finalists for a common ensemble, in row_id order.

Confirm curricula, checkpoint epochs and feature choices on T3 before calling.
Each requested seed needs T3 / V / TEST from open_neural.py.
"""
import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from discovery import compare

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/research_cache"
OUT = CACHE / "open_neural"


def export(cases, seeds, averaged_case=None):
    names = []
    scores = []
    for case in cases:
        recipe_seeds = seeds if averaged_case is None or case == averaged_case else [42]
        suffix = "_s" + "_".join(map(str, recipe_seeds)) if len(recipe_seeds) > 1 else ""
        key = case + suffix
        row = {"name":"neural_" + key, "family":"neural"}
        for fold in ["T3", "V", "TEST"]:
            if fold == "TEST":
                ids = pd.read_csv(ROOT / "data/sample_submission.csv", usecols=["row_id"], dtype_backend="pyarrow")
            else:
                ids = pd.read_parquet(CACHE / f"held_{fold}.parquet", columns=["row_id","clicked","user_code"],
                                      dtype_backend="pyarrow")
            pred = np.mean([np.load(OUT / f"{fold}_{case}_{seed}.npz")["prediction"]
                            for seed in recipe_seeds],axis=0, dtype=np.float64)
            assert len(ids)==len(pred) and ids.row_id.is_unique and np.isfinite(pred).all()
            assert np.all((pred >= 0) & (pred <= 1))
            if fold != "TEST":
                labels = ids.clicked.to_numpy()
                auc = roc_auc_score(labels, pred)
                old = np.mean([np.load(CACHE / f"pred_{fold}_{s}_{g}.npz")["prediction"]
                               for g in ("full67","mean_views","prev") for s in (42,91)], axis=0)
                delta, lo, hi = compare(labels, old, pred, ids.user_code.to_numpy())
                scores.append(dict(model=row["name"],fold=fold,seeds=",".join(map(str,recipe_seeds)),
                                   rows=len(labels),auc=auc,delta_vs_old_six=delta,ci_low=lo,ci_high=hi))
                print(key, fold, auc, flush=True)
            dest = OUT / f"{fold}_{key}_nominee.parquet"
            with tempfile.NamedTemporaryFile(dir=OUT, suffix=".parquet", delete=False) as tmp:
                ids[["row_id"]].assign(prediction=pred).to_parquet(tmp.name,index=False)
            os.replace(tmp.name, dest)
            row[fold] = str(dest.relative_to(ROOT))
        names.append(row)
    with tempfile.NamedTemporaryFile("w", dir=OUT, suffix=".json", delete=False) as tmp:
        json.dump(names, tmp, indent=2)
    os.replace(tmp.name, OUT / "nominees.json")
    results = ROOT / "results"
    with tempfile.NamedTemporaryFile("w", dir=results, suffix=".csv", delete=False) as tmp:
        pd.DataFrame(scores).to_csv(tmp, index=False)
    os.replace(tmp.name, results / "open_neural_finalists.csv")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--averaged-case", help="Apply --seeds only to this case, keep seed 42 for the rest")
    cli=parser.parse_args()
    if cli.averaged_case and cli.averaged_case not in cli.cases:
        parser.error("--averaged-case must be present in --cases")
    export(cli.cases, cli.seeds, cli.averaged_case)
