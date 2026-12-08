"""Участник из нескольких вариантов: среднее рангов их pred_<окно>.parquet (ранги внутри окна).
python scratch/div/tabdl/combine.py <папка-результат> <папка1> <папка2> ..."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

out, ins = Path(sys.argv[1]), [Path(a) for a in sys.argv[2:]]
out.mkdir(parents=True, exist_ok=True)
for w in ("V8", "V", "TEST"):
    fr = [pd.read_parquet(d / f"pred_{w}.parquet") for d in ins]
    for f in fr[1:]:
        assert (f.row_id.values == fr[0].row_id.values).all()
    p = np.mean([rankdata(f.p.values) / len(f) for f in fr], 0).astype(np.float32)
    fr[0][["rid", "row_id"]].assign(p=p).to_parquet(out / f"pred_{w}.parquet", index=False)
print("готово:", out, [str(d) for d in ins])
