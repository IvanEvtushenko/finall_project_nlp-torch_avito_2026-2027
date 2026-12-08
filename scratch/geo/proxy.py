"""Модель суррогата: вероятность того, что показ потом повторят тому же устройству. Её прогноз — признак модели клика.

Повтор пары устройство–объявление через 1–4 минуты или в ту же минуту в другом запросе — след клика: человек кликнул,
ушёл на карточку, вернулся, лента показала объявление снова. Этот след виден в ленте без меток, поэтому цель есть
у любой прошлой строки, в том числе там, где настоящих меток нет или они отстают на 16–24 часа.

Для блока (b0, b1, cut) модель суррогата учится на строках ленты с t' <= b0 - 5 (окно повтора у них закрылось до
начала блока) и оценивает строки блока. Меток клика модель не видит совсем. Входы — только поля строки, лента из
строго более ранних минут и выданная история: то же, что доступно модели клика.

Два варианта обучающих строк модели суррогата:
  train  — только строки train (t' < 2880);
  stream — все строки ленты до начала блока, включая показы val и test без меток.
Для обучающих блоков варианты совпадают; различаются они только для блоков val и test.
"""
import numpy as np
import pandas as pd

import geo
import harness

TARGETS = ("any", "echo")
ROUNDS = 300


def targets(D):
    """Суррогатные цели каждой строки ленты и минута, с которой цель известна."""
    if hasattr(D, "_px"):
        return D._px
    a, K = D.a, D.keys["ui"]
    t = a.t.values
    ones = np.ones(len(a))
    c1 = K.cs(ones)
    nxt = K.next_t(t + 1)
    gap = nxt - t
    own = a.groupby(["r", "i"], sort=False).rid.transform("size").values       # строки пары в своём запросе
    dup = K.wsum(c1, t, t + 1) > own                                           # пара в ту же минуту в другом запросе
    echo = gap <= geo.ECHO
    # размер собственного запроса прошлой строки и продолжение её сессии: для текущей строки это прошлое
    req_n = a.groupby("r", sort=False).rid.transform("size").values
    Ks = D.keys["s"]
    s_next = Ks.next_t(t + 1) - t
    D._px = {"any": (echo | dup).astype(np.float32), "echo": echo.astype(np.float32),
             "again60": (dup | (gap <= 60)).astype(np.float32),
             "single": (req_n == 1).astype(np.float32), "ge3": (req_n >= 3).astype(np.float32),
             "next5": (s_next <= 5).astype(np.float32)}
    # через сколько минут цель известна: повтор за 1–4 минуты — через 5, размер запроса — когда минута закончилась
    D._px_ready = {"any": geo.ECHO + 1, "echo": geo.ECHO + 1, "again60": 61, "single": 1, "ge3": 1, "next5": 6}
    return D._px


def inputs(D):
    if not hasattr(D, "_px_X"):
        a = D.a
        D._px_X = pd.concat([D.Af.reset_index(drop=True), D.S.reset_index(drop=True),
                             D.extra["H"].reindex(a.rid.values).reset_index(drop=True)], axis=1)
    return D._px_X


def fit_predict(Xtr, ytr, Xte, seed=0):
    import xgboost as xgb
    params = dict(objective="binary:logistic", tree_method="hist", device="cuda", eta=0.05, max_depth=7, min_child_weight=40,
                  subsample=0.8, colsample_bytree=0.5, reg_lambda=20.0, max_bin=256, nthread=3, seed=seed)
    with harness.gpu_slot():
        dtr = xgb.QuantileDMatrix(Xtr, ytr, max_bin=256)
        m = xgb.train(params, dtr, num_boost_round=ROUNDS)
        return m.predict(xgb.QuantileDMatrix(Xte, ref=dtr))


def proxy_feats(D, blocks, variant="train", names=TARGETS):
    """Прогноз суррогатных целей для строк блоков. variant: train или stream (см. описание модуля)."""
    a = D.a
    Y = targets(D)
    t_all = a.t.values
    parts = []
    X = None
    for b0, b1, cut in geo.norm(blocks):
        v = "train" if b0 <= 2880 else variant                    # до конца train варианты совпадают
        path = geo.OUT / f"proxy_{v}_{'-'.join(names)}_{b0}_{b1}.parquet"
        if path.exists():
            f = pd.read_parquet(path).set_index("rid")
        else:
            X = inputs(D) if X is None else X
            rows = np.flatnonzero((t_all >= b0) & (t_all < b1))
            limit = b0 if v == "stream" else min(b0, 2880)
            F = {}
            for nm in names:
                train = np.flatnonzero(t_all <= limit - D._px_ready[nm])   # цель смотрит на минуты до limit - 1
                F[f"px_{nm}"] = fit_predict(X.iloc[train], Y[nm][train], X.iloc[rows])
                geo.log(f"  суррогат {nm} блок {b0} ({v}): обучающих строк {len(train)}, доля цели "
                        f"{Y[nm][train].mean():.4f}, средний прогноз {F[f'px_{nm}'].mean():.4f}")
            f = pd.DataFrame(F, index=a.rid.values[rows]).astype("float32")
            f.index.name = "rid"
            f.reset_index().to_parquet(path, index=False)
        parts.append(f[[f"px_{nm}" for nm in names]])
    return pd.concat(parts)


def proxy_train(D, blocks):
    return proxy_feats(D, blocks, "train")


def proxy_stream(D, blocks):
    return proxy_feats(D, blocks, "stream")


def size_train(D, blocks):
    """Прогноз размера собственного запроса и продолжения сессии по прошлому (сам размер запроса использовать нельзя)."""
    return proxy_feats(D, blocks, "train", ("single", "ge3", "next5"))


def size_stream(D, blocks):
    return proxy_feats(D, blocks, "stream", ("single", "ge3", "next5"))


if __name__ == "__main__":
    import sys
    from sklearn.metrics import roc_auc_score
    D = harness.data()
    Y = targets(D)
    lab = D.a.y.values
    ok = ~np.isnan(lab)
    for nm in Y:
        y1 = Y[nm][ok] > 0
        print(f"цель {nm}: доля {Y[nm].mean():.4f}; доля кликов при цели 1 = {lab[ok][y1].mean():.4f}, при 0 = {lab[ok][~y1].mean():.4f}")
    if "size" in sys.argv:
        f = size_train(D, [(2400, 2880, 1440)])
        rid = f.index.values
        for nm in ("single", "ge3", "next5"):
            print(f"прогноз {nm} на блоке 2400–2880: AUC по самой цели {roc_auc_score(Y[nm][rid], f['px_' + nm].values):.4f}, "
                  f"AUC по клику {roc_auc_score(lab[rid], f['px_' + nm].values):.4f}")
        harness.measure(D, "+прогноз размера запроса (train)", block_feats=[size_train])
        harness.measure(D, "+прогноз размера запроса (лента)", block_feats=[size_stream], folds=("V8", "V"))
    else:
        harness.measure(D, "+суррогат (обучен на train)", block_feats=[proxy_train])
        harness.measure(D, "+суррогат (вся лента до блока)", block_feats=[proxy_stream], folds=("V8", "V"))
