"""Разведка 2: размер запроса и повторные показы пары пользователь-объявление. Запуск: python 02_pairs.py /путь/к/данным"""
import sys
import pandas as pd, numpy as np
import pyarrow.parquet as pq, pyarrow as pa, pyarrow.compute as pc
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 200)
d = sys.argv[1]
base = ["row_id","user_id","request_id","session_id","item_id","day_index","hour","minute","clicked","category","subcategory","price","history_count"]
tr = pd.read_parquet(f"{d}/train.parquet", columns=base)
va = pd.read_parquet(f"{d}/val.parquet", columns=base)
te = pd.read_parquet(f"{d}/test.parquet", columns=[c for c in base if c!="clicked"])
tr["t"] = tr.day_index.astype(int)*1440 + tr.hour.astype(int)*60 + tr.minute.astype(int)

# ---- request-size effect
tr["req_n"] = tr.groupby("request_id").row_id.transform("size")
print("CTR by req_n:", tr.groupby(tr.req_n.clip(upper=6)).clicked.agg(["mean","size"]).round(4).to_dict("index"))
print("P(request has click) by req_n:", tr.groupby("request_id").agg(n=("clicked","size"), c=("clicked","max")).groupby(lambda i: 0).apply(lambda g: g.groupby(g.n.clip(upper=6)).c.mean().round(4).to_dict()).iloc[0])
tr["ses_n"] = tr.groupby("session_id").row_id.transform("size")
print("CTR by session rows:", tr.groupby(tr.ses_n.clip(upper=8)).clicked.agg(["mean","size"]).round(4).to_dict("index"))
tr["usr_n"] = tr.groupby("user_id").row_id.transform("size")
print("CTR by user rows (train):", tr.groupby(pd.cut(tr.usr_n,[0,1,2,3,5,10,20,50,1000])).clicked.agg(["mean","size"]).round(4).to_dict("index"))
tr["item_n"] = tr.groupby("item_id").row_id.transform("size")
print("CTR by item rows (train):", tr.groupby(pd.cut(tr.item_n,[0,1,2,5,10,20,50,100,500,2000,100000])).clicked.agg(["mean","size"]).round(4).to_dict("index"))

# ---- repeated user-item pairs
tr = tr.sort_values(["user_id","item_id","t"]).reset_index(drop=True)
g = tr.groupby(["user_id","item_id"])
tr["ui_n"] = g.row_id.transform("size")
tr["ui_k"] = g.cumcount()
tr["ui_prev_click"] = g.clicked.shift(1)
tr["ui_next_click"] = g.clicked.shift(-1)
tr["ui_dt_prev"] = tr.t - g.t.shift(1)
tr["same_req_prev"] = (tr.request_id == g.request_id.shift(1))
tr["same_ses_prev"] = (tr.session_id == g.session_id.shift(1))
rep = tr[tr.ui_n > 1]
print("repeated-pair rows:", len(rep), "share", round(len(rep)/len(tr),4))
print("CTR by occurrence index k (pairs n>=2):", rep.groupby(rep.ui_k.clip(upper=5)).clicked.agg(["mean","size"]).round(4).to_dict("index"))
print("CTR of k>=1 rows by prev click:", rep[rep.ui_k>=1].groupby("ui_prev_click").clicked.agg(["mean","size"]).round(4).to_dict("index"))
print("CTR of rows by NEXT click (k<n-1):", rep[rep.ui_next_click.notna()].groupby("ui_next_click").clicked.agg(["mean","size"]).round(4).to_dict("index"))
print("k>=1: same request as prev:", rep[rep.ui_k>=1].same_req_prev.mean().round(4), "same session:", rep[rep.ui_k>=1].same_ses_prev.mean().round(4))
print("k>=1: dt to prev (min) quantiles:", rep[rep.ui_k>=1].ui_dt_prev.quantile([.1,.25,.5,.75,.9,.99]).to_dict())
print("CTR k>=1 by dt bucket:", rep[rep.ui_k>=1].groupby(pd.cut(rep[rep.ui_k>=1].ui_dt_prev,[-1,0,1,5,30,120,720,3000])).clicked.agg(["mean","size"]).round(4).to_dict("index"))
print("CTR by pair size n and k (n<=4):"); print(rep[rep.ui_n<=4].pivot_table(index="ui_n", columns="ui_k", values="clicked", aggfunc="mean").round(4))
print("CTR single pairs:", tr[tr.ui_n==1].clicked.mean().round(4))
# single pairs split by user activity
s = tr[tr.ui_n==1]
print("single-pair CTR by user rows:", s.groupby(pd.cut(s.usr_n,[0,1,2,3,5,10,20,50,1000])).clicked.agg(["mean","size"]).round(4).to_dict("index"))

# ---- user prior activity (causal): cumulative past rows & clicks
tr = tr.sort_values(["user_id","t"]).reset_index(drop=True)
gu = tr.groupby("user_id")
tr["u_past_rows"] = gu.cumcount()
tr["u_past_clicks"] = gu.clicked.cumsum() - tr.clicked
print("CTR by user past rows:", tr.groupby(tr.u_past_rows.clip(upper=10)).clicked.agg(["mean","size"]).round(4).to_dict("index"))
print("CTR by user past clicks:", tr.groupby(tr.u_past_clicks.clip(upper=5)).clicked.agg(["mean","size"]).round(4).to_dict("index"))

# ---- val-side: features from train for val rows
it = tr.groupby("item_id").clicked.agg(["sum","size"])
va = va.join(it, on="item_id")
va["item_ctr"] = (va["sum"]+0.095*20)/(va["size"]+20)
from sklearn.metrics import roc_auc_score
m = va["size"].notna()
print("val AUC of smoothed train item CTR (seen items only):", round(roc_auc_score(va.clicked[m], va.item_ctr[m]),4), "all (fill prior):", round(roc_auc_score(va.clicked, va.item_ctr.fillna(0.095)),4))
ut = tr.groupby("user_id").clicked.agg(["sum","size"]).rename(columns={"sum":"u_sum","size":"u_size"})
va = va.join(ut, on="user_id")
va["u_ctr"] = (va.u_sum.fillna(0)+0.095*5)/(va.u_size.fillna(0)+5)
print("val AUC of smoothed train user CTR:", round(roc_auc_score(va.clicked, va.u_ctr),4))
print("val AUC of history_count:", round(roc_auc_score(va.clicked, va.history_count),4))
va["req_n"] = va.groupby("request_id").row_id.transform("size")
va["ui_n"] = va.groupby(["user_id","item_id"]).row_id.transform("size")
va["usr_n"] = va.groupby("user_id").row_id.transform("size")
va["ses_n"] = va.groupby("session_id").row_id.transform("size")
print("val AUC of -req_n:", round(roc_auc_score(va.clicked, -va.req_n),4), "ui_n:", round(roc_auc_score(va.clicked, va.ui_n),4), "usr_n:", round(roc_auc_score(va.clicked, va.usr_n),4), "ses_n:", round(roc_auc_score(va.clicked, va.ses_n),4))
print("val CTR by ui_n (within val):", va.groupby(va.ui_n.clip(upper=5)).clicked.agg(["mean","size"]).round(4).to_dict("index"))
# user-item pair seen in train
uit = tr.groupby(["user_id","item_id"]).clicked.agg(["sum","size"]).rename(columns={"sum":"ui_sum","size":"ui_size"})
va = va.join(uit, on=["user_id","item_id"])
print("val rows with (user,item) seen in train:", va.ui_size.notna().mean().round(4), "CTR there:", va.clicked[va.ui_size.notna()].mean().round(4), "CTR by train clicks on pair:", va[va.ui_size.notna()].groupby(va.ui_sum.clip(upper=2)).clicked.agg(["mean","size"]).round(4).to_dict("index"))
te["ui_n"] = te.groupby(["user_id","item_id"]).row_id.transform("size")
print("test share rows with repeated pair inside test:", (te.ui_n>1).mean().round(4), "val:", (va.ui_n>1).mean().round(4))
