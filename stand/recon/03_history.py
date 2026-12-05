"""Разведка 3: история просмотров и близость эмбеддингов на val. Запуск: python 03_history.py /путь/к/данным"""
import sys
import pandas as pd, numpy as np
import pyarrow.parquet as pq, pyarrow as pa, pyarrow.compute as pc
from sklearn.metrics import roc_auc_score
d = sys.argv[1]
t = pq.read_table(f"{d}/val.parquet", columns=["row_id","user_id","item_id","clicked","category","subcategory","price","history_count","history"])
h = t["history"].combine_chunks()
parent = pc.list_parent_indices(h).to_numpy()
flat = pc.list_flatten(h)
hist = pd.DataFrame({"row": parent,
                     "h_item": flat.field("item_id").to_pandas(),
                     "rank": flat.field("recency_rank").to_numpy(zero_copy_only=False),
                     "hours": flat.field("hours_before_training").to_numpy(zero_copy_only=False),
                     "h_cat": flat.field("category").to_pandas(),
                     "h_sub": flat.field("subcategory").to_pandas(),
                     "h_price": flat.field("price").to_numpy(zero_copy_only=False)})
va = t.drop(["history"]).to_pandas()
print("history events:", len(hist), "rows with history:", hist.row.nunique(), "of", len(va))
print("hours_before_training quantiles:", hist.hours.quantile([0,.01,.1,.25,.5,.75,.9,.99,1]).to_dict())
print("history categories:", hist.h_cat.value_counts(dropna=False).head(12).to_dict())
print("unique hist items:", hist.h_item.nunique())
# static per user?
uh = va.assign(hc=va.history_count).groupby("user_id").hc.nunique()
print("users with >1 distinct history_count:", (uh>1).sum(), "of", len(uh))
hist = hist.join(va[["item_id","category","subcategory","price","clicked"]], on="row")
hist["same_item"] = hist.h_item == hist.item_id
hist["same_cat"] = hist.h_cat == hist.category
hist["same_sub"] = hist.h_sub == hist.subcategory
agg = hist.groupby("row").agg(in_hist=("same_item","max"), cat_share=("same_cat","mean"), sub_share=("same_sub","mean"),
                              min_hours=("hours","min"), med_logp=("h_price", lambda s: np.log1p(s).median()))
va = va.join(agg)
hh = va[va.history_count>0].copy()
print("rows w/ history:", len(hh), "CTR", hh.clicked.mean().round(4))
print("candidate in history: share", hh.in_hist.mean().round(4), "CTR if in:", hh.clicked[hh.in_hist==True].mean().round(4), "else:", hh.clicked[hh.in_hist!=True].mean().round(4))
print("CTR by cat_share bucket:", hh.groupby(pd.cut(hh.cat_share,[-.01,0,.25,.5,.75,.99,1])).clicked.agg(["mean","size"]).round(4).to_dict("index"))
print("CTR by sub_share bucket:", hh.groupby(pd.cut(hh.sub_share,[-.01,0,.25,.5,.75,.99,1])).clicked.agg(["mean","size"]).round(4).to_dict("index"))
print("CTR by min_hours bucket:", hh.groupby(pd.cut(hh.min_hours,[-1,1,6,24,72,168,720,100000])).clicked.agg(["mean","size"]).round(4).to_dict("index"))
hh["dlogp"] = (np.log1p(hh.price) - hh.med_logp).abs()
print("AUC within has-history: cat_share", round(roc_auc_score(hh.clicked, hh.cat_share),4), "sub_share", round(roc_auc_score(hh.clicked, hh.sub_share),4), "-min_hours", round(roc_auc_score(hh.clicked, -hh.min_hours),4), "-|dlogprice|", round(roc_auc_score(hh.clicked, -hh.dlogp),4), "history_count", round(roc_auc_score(hh.clicked, hh.history_count),4))
# embeddings
e = pq.read_table(f"{d}/item_embeddings.parquet")
ids = e["item_id"].to_pandas()
T = np.asarray(e["text_embedding"].combine_chunks().flatten().to_numpy(zero_copy_only=False), dtype=np.float32).reshape(len(ids), 384)
I = np.asarray(e["image_embedding"].combine_chunks().flatten().to_numpy(zero_copy_only=False), dtype=np.float32).reshape(len(ids), 512)
print("emb items:", len(ids), "text norm mean", np.linalg.norm(T,axis=1).mean().round(3), "img zero share", (np.abs(I).sum(1)==0).mean().round(4), "img norm mean", np.linalg.norm(I,axis=1).mean().round(3), "img min", I.min().round(3))
idx = pd.Series(np.arange(len(ids)), index=ids.values)
print("val items covered:", va.item_id.isin(idx.index).mean().round(4), "hist items covered:", hist.h_item.isin(idx.index).mean().round(4))
Tn = T / (np.linalg.norm(T,axis=1,keepdims=True)+1e-9); In = I / (np.linalg.norm(I,axis=1,keepdims=True)+1e-9)
hist = hist[hist.h_item.isin(idx.index) & hist.item_id.isin(idx.index)]
ci = idx.loc[hist.item_id].values; hi = idx.loc[hist.h_item].values
hist["ts"] = np.einsum("ij,ij->i", Tn[ci], Tn[hi]); hist["is"] = np.einsum("ij,ij->i", In[ci], In[hi])
a2 = hist.groupby("row").agg(ts_max=("ts","max"), ts_mean=("ts","mean"), is_max=("is","max"), is_mean=("is","mean"))
hist_sorted = hist.sort_values(["row","rank"]); last = hist_sorted.groupby("row").head(3).groupby("row").agg(ts_last3=("ts","mean"), is_last3=("is","mean"))
hh = hh.join(a2).join(last)
for c in ["ts_max","ts_mean","ts_last3","is_max","is_mean","is_last3"]:
    m = hh[c].notna(); print(f"AUC within has-history {c}:", round(roc_auc_score(hh.clicked[m], hh[c][m]),4))
# same but excluding rows where candidate in history
m = (hh.in_hist!=True) & hh.ts_max.notna(); print("AUC ts_max excl in-hist:", round(roc_auc_score(hh.clicked[m], hh.ts_max[m]),4), "is_max:", round(roc_auc_score(hh.clicked[m], hh.is_max[m]),4))
# item text-embedding duplicates (same listing reposted?)
print("history len distribution:", va.history_count.describe().round(2).to_dict())
