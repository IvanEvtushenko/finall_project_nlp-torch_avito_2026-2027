"""Сдвиг признаков: классификатор «обучающие строки против строк test» (и против V8).

Метки кликов здесь не используются вообще: цель классификатора — из какого набора строка.
Запуск: python scratch/geo/exp_drift.py [after]
  без аргумента — матрицы базы harness;
  after         — база без feats6.DRIFT и с колонками feats6.drift_feats;
  fp            — до и после, но без hour и без sub_*, brand_* (по ним узнаётся блок) -> out/drift_fp.json.
Пишет out/drift_<before|after>.json: AUC различения, топ-25 колонок по важности, одномерный сдвиг (|AUC-0,5|) по колонкам.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness
import geo

TEST = (3840, 4320, 2880)


def mats(D, after):
    bf = []
    if after:
        import feats6
        bf = [feats6.drift_feats]
    Xtr, _, rid_tr, Xv8, _, rid_v8 = harness.matrices(D, "V8", block_feats=bf)
    Xt, _, rid_t, _ = D.matrix([TEST], use=harness.BASE, block_feats=[harness.graph_item] + bf, purge=False)
    Xt = Xt.drop(columns=[c for c in harness.DROP if c in Xt.columns])
    if after:
        drop = [c for c in feats6.DRIFT if c in Xtr.columns]
        Xtr, Xv8, Xt = Xtr.drop(columns=drop), Xv8.drop(columns=drop), Xt.drop(columns=drop)
    return Xtr, D.a.u.values[rid_tr], Xv8, D.a.u.values[rid_v8], Xt, D.a.u.values[rid_t]


def uni(Xa, Xb):
    """Одномерный сдвиг: AUC колонки как разделителя двух наборов (NaN -> ниже всех)."""
    out = {}
    lab = np.r_[np.zeros(len(Xa)), np.ones(len(Xb))]
    for c in Xa.columns:
        v = np.r_[Xa[c].to_numpy(np.float64), Xb[c].to_numpy(np.float64)]
        v = np.where(np.isnan(v), -1e30, v)
        out[c] = round(abs(roc_auc_score(lab, v) - 0.5), 4)
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def adv(Xa, ua, Xb, ub, seed=0):
    """XGBoost на процессоре (3 потока: очередь на карту длинная), деление по устройствам пополам; AUC на отложенной половине и важность (gain)."""
    import xgboost as xgb
    X = pd.concat([Xa, Xb], ignore_index=True)
    y = np.r_[np.zeros(len(Xa)), np.ones(len(Xb))]
    u = np.r_[ua, ub].astype(np.int64)
    hold = (u * 2654435761 % 1000) < 500
    p = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", device="cpu", eta=0.1, max_depth=6,
             subsample=0.8, colsample_bytree=0.8, nthread=3, seed=seed)
    dtr = xgb.QuantileDMatrix(X[~hold], y[~hold], nthread=3)
    dte = xgb.QuantileDMatrix(X[hold], ref=dtr, nthread=3)
    m = xgb.train(p, dtr, num_boost_round=200)
    auc = float(roc_auc_score(y[hold], m.predict(dte)))
    imp = m.get_score(importance_type="total_gain")
    tot = sum(imp.values())
    top = sorted(imp.items(), key=lambda kv: -kv[1])[:25]
    return auc, {k: round(v / tot, 4) for k, v in top}


def fingerprint_free(D):
    """AUC различения без hour и без колонок уровня рубрики и бренда (sub_*, brand_*): у них одно значение на (рубрика, граница),
    и классификатор узнаёт по ним блок, даже когда сдвига нет. До и после починки, против test и V8."""
    res = {}
    for after in (False, True):
        Xtr, utr, Xv8, uv8, Xt, ut = mats(D, after)
        keep = [c for c in Xtr.columns if c != "hour" and not c.startswith(("sub_", "brand_"))]
        for name, Xb, ub in (("test", Xt, ut), ("V8", Xv8, uv8)):
            auc, top = adv(Xtr[keep], utr, Xb[keep], ub)
            res[f"{'after' if after else 'before'}_{name}"] = {"cols": len(keep), "adv_auc": round(auc, 4),
                                                               "top_gain": dict(list(top.items())[:12])}
            geo.log("после" if after else "до", name, len(keep), "колонок, AUC", round(auc, 4), dict(list(top.items())[:12]))
    (geo.OUT / "drift_fp.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


def main():
    if "fp" in sys.argv:
        return fingerprint_free(harness.data())
    after = "after" in sys.argv
    D = harness.data()
    Xtr, utr, Xv8, uv8, Xt, ut = mats(D, after)
    geo.log("строк: train", len(Xtr), "V8", len(Xv8), "test", len(Xt), "колонок", Xtr.shape[1])
    res = {"cols": int(Xtr.shape[1])}
    for name, Xb, ub in (("test", Xt, ut), ("V8", Xv8, uv8)):
        auc, top = adv(Xtr, utr, Xb, ub)
        u1 = uni(Xtr, Xb)
        res[name] = {"adv_auc": round(auc, 4), "top_gain": top, "uni_top": dict(list(u1.items())[:40])}
        if name == "test":   # час суток у test другой по построению (16–24), это не порча признаков
            nh = [c for c in Xtr.columns if c != "hour"]
            res[name]["adv_auc_no_hour"] = round(adv(Xtr[nh], utr, Xb[nh], ub)[0], 4)
            geo.log(f"train против test без hour: {res[name]['adv_auc_no_hour']}")
        geo.log(f"train против {name}: AUC различения {auc:.4f}")
        geo.log("  топ по важности:", top)
        geo.log("  одномерный сдвиг:", dict(list(u1.items())[:25]))
    path = geo.OUT / f"drift_{'after' if after else 'before'}.json"
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
