"""Выгрузка разрешённых правилами инженерных входов fusion_cat_wide по row_id (для объединения с нашим стендом).
Сырые поля организаторов и категориальные коды не выгружаются: они у нас уже есть.
Запуск из корня рабочей копии: python strict_compare/export_strict_features.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import open_fusion_cat as F  # noqa: E402

data = F.Matrix()
inp = pd.read_csv(ROOT / "strict_compare/inputs_strict.csv")
keep = inp[inp.kept.astype(bool) & inp.group.ne("organizer") & ~inp.input.isin(data.cat)].copy()
letters = keep.reason.map(lambda r: re.match(r"\(([а-г,]+)\)", r).group(1))
keep["label_based"] = letters.str.contains("в")
out = pd.DataFrame({"row_id": data.meta.row_id.values, "block": data.meta.block.values})
for c in keep.input:
    out["tm_" + c] = np.asarray(data.fields_by_name[c], dtype="float32")
out.to_parquet(ROOT / "strict_compare/strict_features.parquet", index=False)
names = {"label_free": ["tm_" + c for c in keep.input[~keep.label_based]],
         "label_based": ["tm_" + c for c in keep.input[keep.label_based]]}
(ROOT / "strict_compare/strict_features.json").write_text(json.dumps(names, ensure_ascii=False, indent=1))
print(out.shape, {k: len(v) for k, v in names.items()})
print(out.block.value_counts().to_dict())
print(keep.groupby(["group", "label_based"]).size().to_string())
