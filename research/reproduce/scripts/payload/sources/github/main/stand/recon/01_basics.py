"""Разведка 1: размеры, пересечения выборок, доля кликов по срезам. Запуск: python 01_basics.py /путь/к/данным"""
import sys
import pandas as pd, numpy as np
import pyarrow.parquet as pq
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 200)
d = sys.argv[1]
cols = [c for c in pq.ParquetFile(f"{d}/train.parquet").schema_arrow.names if c != "history"]
tr = pd.read_parquet(f"{d}/train.parquet", columns=cols)
va = pd.read_parquet(f"{d}/val.parquet", columns=cols)
te = pd.read_parquet(f"{d}/test.parquet", columns=[c for c in cols if c != "clicked"])
print(tr.head(5).T)
print("CTR train", round(tr.clicked.mean(),5), "val", round(va.clicked.mean(),5))
for n, df in [("train", tr), ("val", va), ("test", te)]:
    print("==", n, "rows", len(df), {k: df[k].nunique() for k in ["user_id","request_id","session_id","item_id"]})
    rs = df.groupby("request_id").size()
    print("  rows/request:", rs.describe().round(2).to_dict())
    print("  req/user:", df.groupby("user_id").request_id.nunique().describe().round(2).to_dict())
    print("  rows/item:", df.groupby("item_id").size().describe().round(2).to_dict())
    print("  day/hour range:", df.groupby("day_index").hour.agg(["min","max","size"]).to_dict("index"))
    if "clicked" in df:
        cr = df.groupby("request_id").clicked.sum()
        print("  clicks/request dist:", cr.value_counts(normalize=True).sort_index().round(4).head(8).to_dict())
        print("  CTR by category:", df.groupby("category").clicked.agg(["mean","size"]).round(4).to_dict("index"))
        print("  CTR by day:", df.groupby("day_index").clicked.mean().round(4).to_dict())
        print("  CTR by hour:", df.groupby("hour").clicked.mean().round(3).to_dict())
        print("  CTR by history_count bucket:", df.groupby(pd.cut(df.history_count,[-1,0,1,3,10,29,30])).clicked.agg(["mean","size"]).round(4).to_dict("index"))
print("== overlaps")
for a, b, na, nb in [(tr, va, "train","val"), (tr, te, "train","test"), (va, te, "val","test")]:
    for k in ["user_id","item_id","session_id","request_id"]:
        sa = set(a[k].unique()); 
        print(f"  {nb} rows with {k} seen in {na}: {b[k].isin(sa).mean():.4f}; uniq share {pd.Series(b[k].unique()).isin(sa).mean():.4f}")
print("== cardinalities / null share (train)")
info = pd.DataFrame({"dtype": tr.dtypes.astype(str), "nunique": tr.nunique(), "null": tr.isna().mean().round(4)})
print(info)
print("== row_id / ids samples")
print(tr[["row_id","user_id","request_id","session_id","item_id"]].head(8).to_string())
print(te[["row_id","user_id","request_id","session_id","item_id"]].head(4).to_string())
print("== price", tr.price.describe(percentiles=[.01,.05,.25,.5,.75,.95,.99]).round(1).to_dict())
print("== seller_rating", tr.seller_rating.describe().round(3).to_dict(), "reviews", tr.seller_reviews.describe().round(1).to_dict())
print("== category x subcategory"); print(tr.groupby(["category","subcategory"]).clicked.agg(["size","mean"]).round(4))
# order within request: is file order grouped by request? position effect?
tr["pos"] = tr.groupby("request_id").cumcount()
print("== contiguous requests in file order:", (tr.request_id != tr.request_id.shift()).sum(), "vs n_requests", tr.request_id.nunique())
print("== CTR by in-file position within request:", tr.groupby("pos").clicked.agg(["mean","size"]).round(4).head(25).to_dict("index"))
print("== row_id sorted == file order?", tr.row_id.is_monotonic_increasing)
# item-level CTR concentration
it = tr.groupby("item_id").clicked.agg(["sum","size"])
print("== items with >=20 shows:", (it["size"]>=20).sum(), "share of rows:", it.loc[it["size"]>=20,"size"].sum()/len(tr))
# repeated user-item pairs
ui = tr.groupby(["user_id","item_id"]).clicked.agg(["sum","size"])
print("== user-item pairs repeated:", (ui["size"]>1).mean().round(4), "rows in repeated pairs:", (ui.loc[ui["size"]>1,"size"].sum()/len(tr)).round(4))
print("   CTR in pairs by size:", ui.groupby(ui["size"].clip(upper=5)).apply(lambda g: g["sum"].sum()/g["size"].sum()).round(4).to_dict())
# session/request per user time span
print("== sessions per user (train):", tr.groupby("user_id").session_id.nunique().describe().round(2).to_dict())
print("== requests per session (train):", tr.groupby("session_id").request_id.nunique().describe().round(2).to_dict())
