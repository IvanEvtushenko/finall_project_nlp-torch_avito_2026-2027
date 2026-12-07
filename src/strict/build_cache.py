"""Строит кеш для стенда: компактная база строк, история, эмбеддинги, базовые признаки по блокам.

Запуск: python -m src.strict.build_cache /путь/к/папке/с/parquet папка_кеша
Обычно вызывается из pipeline.py (этап cache), если в paths.cache нет meta.json. Около 40 секунд и 3 ГБ памяти.
Перенесено из scratch/build_cache.py без изменения логики (по умолчанию кеш пишется в data/strict/cache).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np, pandas as pd
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc

if len(sys.argv) < 2:
    sys.exit(__doc__)
DATA = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else str(Path(__file__).resolve().parents[2] / "data" / "strict" / "cache")
Path(OUT).mkdir(parents=True, exist_ok=True)
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)

cols = [c for c in pq.ParquetFile(f"{DATA}/train.parquet").schema_arrow.names if c != "history"]
ID_COLS = ["row_id", "user_id", "request_id", "session_id", "item_id"]
NUM = ["price", "image_count", "delivery_available", "seller_rating", "seller_reviews", "seller_is_pro", "has_image", "history_count"]

# ---------- эмбеддинги задают пространство кодов объявлений
e = pq.read_table(f"{DATA}/item_embeddings.parquet")
emb_ids = e["item_id"].to_pandas()
assert emb_ids.is_unique
T = np.asarray(e["text_embedding"].combine_chunks().flatten().to_numpy(zero_copy_only=False)).reshape(len(emb_ids), 384)
I = np.asarray(e["image_embedding"].combine_chunks().flatten().to_numpy(zero_copy_only=False)).reshape(len(emb_ids), 512)
np.save(f"{OUT}/text.npy", T.astype(np.float16)); np.save(f"{OUT}/img.npy", I.astype(np.float16))
item_code = pd.Series(np.arange(len(emb_ids), dtype=np.int32), index=emb_ids.values)
del e, T, I
log("embeddings", len(emb_ids))

# ---------- строки
parts = []
for k, n in enumerate(["train", "val", "test"]):
    df = pd.read_parquet(f"{DATA}/{n}.parquet", columns=[c for c in cols if not (n == "test" and c == "clicked")])
    df["split"] = np.int8(k); parts.append(df)
a = pd.concat(parts, ignore_index=True); del parts
a["rid"] = np.arange(len(a), dtype=np.int32)
a["t"] = (a.day_index.astype(np.int32) * 1440 + a.hour.astype(np.int32) * 60 + a.minute.astype(np.int32)).astype(np.int32)
for key, code in [("user_id", "u"), ("request_id", "r"), ("session_id", "s")]:
    a[code] = pd.factorize(a[key])[0].astype(np.int32)
a["i"] = a.item_id.map(item_code)
assert a.i.notna().all(); a["i"] = a.i.astype(np.int32)
for c in ["delivery_available", "seller_is_pro", "has_image"]:
    a[c] = a[c].astype("float32")
CAT = [c for c in cols if c not in ID_COLS + NUM + ["day_index", "hour", "minute", "clicked"]]
log("rows", len(a), "cat cols", len(CAT))

# ---------- история: статична по пользователю, берём первую строку каждого
hparts = []; off = 0
for n in ["train", "val", "test"]:
    t = pq.read_table(f"{DATA}/{n}.parquet", columns=["history"])
    h = t["history"].combine_chunks()
    parent = pc.list_parent_indices(h).to_numpy() + off
    flat = pc.list_flatten(h)
    d = {"rid": parent.astype(np.int32)}
    for f in flat.type:
        d[f.name] = flat.field(f.name).to_pandas()
    hparts.append(pd.DataFrame(d)); off += len(h); del t, h, flat
H = pd.concat(hparts, ignore_index=True); del hparts
H["h_i"] = H.item_id.map(item_code); assert H.h_i.notna().all(); H["h_i"] = H.h_i.astype(np.int32)
H["u"] = a.u.values[H.rid.values]
log("history events", len(H), "rows with history", H.rid.nunique())
# проверки статичности
hc = a.groupby("u").history_count.nunique()
sig = (H.h_i.astype(np.int64) * (H.recency_rank + 7)).groupby(H.rid).sum()
sig_u = pd.DataFrame({"u": a.u.values[sig.index.values], "sig": sig.values}).groupby("u").sig.nunique()
static = {"users_with_varying_history_count": int((hc > 1).sum()), "users_with_varying_history_items": int((sig_u > 1).sum()),
          "len_matches_history_count": bool((H.groupby("rid").size().reindex(a.rid, fill_value=0).values == a.history_count.values).all())}
log("history static check", static)
first_rid = a.groupby("u").rid.min()
Hu = H[H.rid.isin(first_rid.values)].copy()

# ---------- коды категориальных полей по объединению строк и истории
code_maps = {}
for c in CAT:
    vc = pd.concat([a[c], Hu[c]]).value_counts()
    code_maps[c] = pd.Series(np.arange(len(vc), dtype=np.float32), index=vc.index)
    a[c + "_code"] = a[c].map(code_maps[c]).astype("float32")
    Hu[c + "_code"] = Hu[c].map(code_maps[c]).astype("float32")
a["cat"] = a.category_code.astype(np.int8)
for c in ["delivery_available", "seller_is_pro", "has_image"]:
    Hu[c] = Hu[c].astype("float32")
A_FEATS = ["price", "image_count", "delivery_available", "seller_rating", "seller_reviews", "seller_is_pro", "has_image", "history_count", "hour"] + [c + "_code" for c in CAT]

base_cols = ["rid", "split", "t", "day_index", "hour", "minute", "u", "r", "s", "i", "cat"] + NUM + [c + "_code" for c in CAT]
a[base_cols].to_parquet(f"{OUT}/base.parquet", index=False)
a[["rid", "clicked"]].to_parquet(f"{OUT}/labels.parquet", index=False)
a[["rid"] + ID_COLS + CAT].to_parquet(f"{OUT}/raw.parquet", index=False)
hist_cols = ["u", "h_i", "recency_rank", "hours_before_training", "price", "image_count", "delivery_available", "seller_rating", "seller_reviews", "seller_is_pro", "has_image"] + [c + "_code" for c in CAT]
Hu[hist_cols].rename(columns={"recency_rank": "rank", "hours_before_training": "hours"}).sort_values(["u", "rank"]).to_parquet(f"{OUT}/hist.parquet", index=False)
# таблица объявлений: атрибуты из первой встречи в строках, иначе из истории
it_rows = a[["i"] + NUM[:-1] + [c + "_code" for c in CAT]].drop_duplicates("i")
it_hist = Hu[["h_i"] + NUM[:-1] + [c + "_code" for c in CAT]].rename(columns={"h_i": "i"}).drop_duplicates("i")
items = pd.concat([it_rows.assign(in_rows=True), it_hist[~it_hist.i.isin(it_rows.i)].assign(in_rows=False)], ignore_index=True)
items = items.set_index("i").reindex(np.arange(len(emb_ids))).reset_index()
items.to_parquet(f"{OUT}/items.parquet", index=False)
log("saved base/labels/raw/hist/items; hist events per-user:", len(Hu), "items table:", len(items), "items w/o attrs:", int(items.in_rows.isna().sum()))
del H, Hu

# ---------- базовые признаки по блокам
N_ITEMS = len(emb_ids)
a["ui"] = a.u.astype(np.int64) * N_ITEMS + a.i
a["uc"] = a.u.astype(np.int64) * 8 + a.cat
KEYS = [("u", "u"), ("ui", "ui"), ("s", "s"), ("uc", "uc"), ("i", "i")]
LAB = [("i", "item", 20), ("u", "user", 5), ("ui", "pair", 2), ("uc", "ucat", 5), ("brand_code", "brand", 50)]
PRIOR = 0.095
D = 1440
BLOCKS = {"T0": (0, 960, 960), "T1": (960, D, D), "T2": (D, D + 960, D + 960), "T3": (D + 960, 2 * D, 2 * D),
          "V": (2 * D, 2 * D + 960, 2 * D + 960), "TEST": (2 * D + 960, 3 * D, 3 * D)}
groups = {"A": A_FEATS, "causal": [], "look": [], "lab": []}

def build(name, b0, b1, cut):
    w = a[a.t < cut]
    out = {}
    for key, nm in KEYS:
        g = w.groupby(key, sort=False).t
        n = g.transform("size"); before = g.rank(method="min") - 1; after = n - g.rank(method="max")
        u = w[[key, "t"]].drop_duplicates().sort_values([key, "t"]); gu = u.groupby(key, sort=False).t
        u["prev_t"] = gu.shift(1); u["next_t"] = gu.shift(-1)
        m = w[[key, "t"]].merge(u, on=[key, "t"], how="left")
        out[f"{nm}_before"] = before.values; out[f"{nm}_dt_prev"] = (m.t - m.prev_t).values
        out[f"{nm}_after"] = after.values; out[f"{nm}_dt_next"] = (m.next_t - m.t).values
        out[f"{nm}_same_min"] = (n - before - after - 1).values
    out["req_n"] = w.groupby("r").t.transform("size").values
    rq = w[["s", "r", "t"]].drop_duplicates("r").sort_values(["s", "t"])
    rq["s_req_idx"] = rq.groupby("s").cumcount(); rq["s_req_n"] = rq.groupby("s").r.transform("size")
    mm = w[["r"]].merge(rq[["r", "s_req_idx", "s_req_n"]], on="r", how="left")
    out["s_req_idx"] = mm.s_req_idx.values; out["s_req_left"] = (mm.s_req_n - mm.s_req_idx - 1).values
    F = pd.DataFrame(out, index=w.index).astype("float32")
    sel = ((w.t >= b0) & (w.t < b1)).values
    blk = w[sel]; F = F[sel]
    F["t_to_cut"] = (cut - blk.t).values.astype("float32"); F["t_from_b0"] = (blk.t - b0).values.astype("float32")
    src = a[(a.t < b0) & a.clicked.notna()]
    hours = b0 / 60.0
    for key, nm, k in LAB:
        if len(src):
            s = src.groupby(key).clicked.agg(["sum", "size"]).reset_index()
            m = blk[[key]].merge(s, on=key, how="left")
            F[f"{nm}_n_ph"] = (m["size"].fillna(0) / hours).values.astype("float32")
            F[f"{nm}_clk"] = m["sum"].fillna(0).values.astype("float32")
            F[f"{nm}_ctr"] = ((m["sum"].fillna(0) + PRIOR * k) / (m["size"].fillna(0) + k)).values.astype("float32")
        else:
            for sfx in ("n_ph", "clk", "ctr"): F[f"{nm}_{sfx}"] = np.float32(np.nan)
    X = pd.concat([blk[["rid"] + A_FEATS].reset_index(drop=True), F.reset_index(drop=True)], axis=1)
    X["y"] = blk.clicked.values.astype("float32") if name != "TEST" else np.float32(np.nan)
    X.to_parquet(f"{OUT}/blk_{name}.parquet", index=False)
    if not groups["causal"]:
        fc = list(F.columns)
        groups["look"] = [c for c in fc if c.endswith("_after") or c.endswith("_dt_next") or c.endswith("_same_min") or c in ("s_req_left", "t_to_cut")]
        groups["lab"] = [c for c in fc if c.endswith("_ctr") or c.endswith("_clk") or c.endswith("_n_ph")]
        groups["causal"] = [c for c in fc if c not in groups["look"] + groups["lab"]]
    log("block", name, X.shape, "CTR", None if name == "TEST" else round(float(X.y.mean()), 4))

for name, (b0, b1, cut) in BLOCKS.items():
    build(name, b0, b1, cut)

meta = {"blocks": BLOCKS, "groups": groups, "n_rows": int(len(a)), "n_items": int(N_ITEMS), "n_users": int(a.u.max() + 1),
        "cat_cols": CAT, "num_cols": NUM, "history_static": static, "prior": PRIOR,
        "category_codes": {str(k): float(v) for k, v in code_maps["category"].items()}}
json.dump(meta, open(f"{OUT}/meta.json", "w"), ensure_ascii=False, indent=1)
log("done")
