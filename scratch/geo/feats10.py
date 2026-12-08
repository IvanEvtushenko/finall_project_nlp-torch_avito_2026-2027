"""Сплит-модель (гипотеза Дениса): две башни, устройство и объявление, на конце скалярное произведение, цель — клик.
Произведение (и смещения, нормы башен) идёт признаком в бустинг.

Правила:
  сеть для границы меток cut учится только на строках train с t < cut из сессий, закончившихся до cut (как feats8);
  башня объявления: атрибуты, полные векторы текста и фото, по желанию эмбеддинг id;
  башня устройства: выданная история (главные компоненты векторов, цена, давность), прошлые показы устройства из
  строго более ранних минут (среднее компонент, число), признаки ленты устройства и сессии без меток (u_*, s_* из
  geo.stream, без req_*), по желанию эмбеддинг id устройства. Строк той же минуты нет нигде.
  Нормировка входов — BatchNorm по обучающим строкам; эмбеддинги id и категорий стартуют с нуля, поэтому у id, которых
  не было в обучении, вклад нулевой.
Варианты: c — только содержимое; id — содержимое и id; e — цель «показ повторят за 1–4 минуты» (без меток),
  граница — начало блока.
Запуск (из корня рабочей копии):
  GEO_GEOM=g2f GEO_OUT=scratch/geo/out_full python scratch/geo/feats10.py measure
  GEO_GEOM=g2f GEO_OUT=scratch/geo/out_full python scratch/geo/feats10.py audit      # порча меток на cut и позже
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

import geo

DIM = 32
BATCH = 4096
# эпохи и шаг выбраны по сети с границей 1920 и AUC логита на [1920, 2400) — только метки train (tower.log, «подбор»):
# дольше двух эпох сеть переобучается (векторы объявления работают как его id)
VARS = {"c": dict(ids=False, target="click", ep=2, lr=5e-4, id_lr=0),
        "id": dict(ids=True, target="click", ep=1, lr=2e-3, id_lr=0.05),
        "e": dict(ids=False, target="echo", ep=2, lr=5e-4, id_lr=0)}
COLS = ("dot", "logit", "bu", "bi", "nu", "ni")
DEV = "cuda"


# ----------------------------------------------------------------- входы башен
def prep(D):
    """Тензоры входов на карте (считаются один раз на D)."""
    if hasattr(D, "_tt"):
        return D._tt
    import feats8
    a = D.a
    n_items = int(a.i.max()) + 1
    t = a.t.values
    I = pd.read_parquet(geo.CACHE / "items.parquet").set_index("i").reindex(np.arange(n_items))
    num = pd.DataFrame({"lp": np.log1p(I.price.clip(lower=0)), "img_n": I.image_count, "deliv": I.delivery_available,
                        "rating": I.seller_rating, "lrev": np.log1p(I.seller_reviews.clip(lower=0)),
                        "pro": I.seller_is_pro, "has_img": I.has_image})
    num = np.hstack([num.fillna(0).values, num.isna().values]).astype(np.float32)
    cat_cols = [c for c in I.columns if c.endswith("_code")]
    Ic = np.stack([I[c].fillna(-1).values.astype(np.int64) + 1 for c in cat_cols], 1)
    vec = []
    for file in ("text.npy", "img.npy"):
        E = np.load(geo.CACHE / file).astype(np.float32)
        nrm = np.linalg.norm(E, axis=1, keepdims=True)
        vec += [E / np.maximum(nrm, 1e-6), np.log1p(nrm)]
    Xi = np.hstack(vec + [num]).astype(np.float32)

    # устройство: выданная история (до 30 просмотров, от минуты строки не зависит)
    T = feats8.item_table(D)
    Z = T[[f"txt{d}" for d in range(32)] + [f"img{d}" for d in range(32)]].values.astype(np.float32)
    Z /= Z.std(0, keepdims=True)
    n_users = int(a.u.max()) + 1
    H = pd.read_parquet(geo.CACHE / "hist.parquet", columns=["u", "h_i", "rank", "hours", "price"]).sort_values(["u", "rank"])
    H = H[H.groupby("u").cumcount() < 30]
    hu = H.u.values
    cnt = np.bincount(hu, minlength=n_users).astype(np.float32)
    Hz = np.zeros((n_users, Z.shape[1]), np.float32)
    np.add.at(Hz, hu, Z[H.h_i.values])
    Hz /= np.maximum(cnt, 1)[:, None]
    lp = np.bincount(hu, weights=np.log1p(H.price.clip(lower=0).values), minlength=n_users) / np.maximum(cnt, 1)
    hmin = pd.Series(H.hours.values).groupby(hu).min().reindex(np.arange(n_users)).values
    hmin = np.where(np.isnan(hmin), 0, np.log1p(np.nan_to_num(hmin)))
    Xh = np.hstack([Hz, np.log1p(cnt)[:, None], (cnt > 0)[:, None], lp[:, None], hmin[:, None]]).astype(np.float32)

    # устройство: прошлые показы из строго более ранних минут (среднее компонент и число), лента устройства и сессии
    K = D.keys["u"]
    hi = K.pos(t)
    lo = K.pos(np.zeros_like(t))
    npast = (hi - lo).astype(np.float32)
    Zs = Z[a.i.values[K.order]]
    past = np.zeros((len(a), Z.shape[1]), np.float32)
    for d0 in range(0, Z.shape[1], 16):
        cs = np.concatenate([np.zeros((1, 16)), np.cumsum(Zs[:, d0:d0 + 16], axis=0, dtype=np.float64)])
        past[:, d0:d0 + 16] = (cs[hi] - cs[lo]) / np.maximum(npast, 1)[:, None]
    del Zs
    sc = [c for c in D.S.columns if c.startswith(("u_", "s_"))]
    S = D.S[sc].values.astype(np.float64)
    S = np.hstack([np.nan_to_num(np.sign(S) * np.log1p(np.abs(S))), np.isnan(S)]).astype(np.float32)
    Xr = np.hstack([past, np.log1p(npast)[:, None], S]).astype(np.float32)

    # цель без меток: пару показали снова через 1..ECHO минут
    nxt = D.keys["ui"].next_t(t + 1)
    echo = ((nxt - t) <= geo.ECHO).astype(np.float32)
    g = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt, device=DEV)
    D._tt = dict(Xi=g(Xi), Ic=g(Ic, torch.long), cat_n=(Ic.max(0) + 1).tolist(), Xh=g(Xh), Xr=g(Xr),
                 u=g(a.u.values, torch.long), i=g(a.i.values, torch.long), echo=echo, n_items=n_items, n_users=n_users)
    geo.log(f"  башни: объявление {Xi.shape[1]} чисел + {len(cat_cols)} категорий, история {Xh.shape[1]}, "
            f"строка {Xr.shape[1]} (из них лента {len(sc)} колонок); строк с прошлыми показами {float((npast > 0).mean()):.3f}")
    return D._tt


# ----------------------------------------------------------------- сеть
class Tower(nn.Module):
    def __init__(self, d_in, cat_n=(), n_id=0, hidden=256):
        super().__init__()
        self.cats = nn.ModuleList([nn.Embedding(n, 8) for n in cat_n])
        d = d_in + 8 * len(cat_n)
        self.bn = nn.BatchNorm1d(d_in)
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, hidden // 2), nn.ReLU(),
                                 nn.Linear(hidden // 2, DIM + 1))
        self.id = nn.Embedding(n_id, DIM + 1) if n_id else None
        for e in list(self.cats) + ([self.id] if n_id else []):
            nn.init.zeros_(e.weight)

    def forward(self, x, c=None, ids=None):
        h = [self.bn(x)] + [e(c[:, k]) for k, e in enumerate(self.cats)]
        out = self.mlp(torch.cat(h, 1))
        if self.id is not None:
            out = out + self.id(ids)
        return out[:, :DIM], out[:, DIM]


class TwoTower(nn.Module):
    def __init__(self, P, ids):
        super().__init__()
        self.it = Tower(P["Xi"].shape[1], P["cat_n"], P["n_items"] if ids else 0)
        self.ut = Tower(P["Xh"].shape[1] + P["Xr"].shape[1], (), P["n_users"] if ids else 0)
        self.b0 = nn.Parameter(torch.tensor(-2.25))

    def forward(self, P, r):
        ii, uu = P["i"][r], P["u"][r]
        ei, bi = self.it(P["Xi"][ii], P["Ic"][ii], ii)
        eu, bu = self.ut(torch.cat([P["Xh"][uu], P["Xr"][r]], 1), None, uu)
        dot = (eu * ei).sum(1)
        return torch.stack([dot, dot + bu + bi + self.b0, bu, bi, eu.norm(dim=1), ei.norm(dim=1)], 1)


def fit_predict(D, var, bound, y=None, seed=0):
    """Обучить сеть варианта var на строках до bound и вернуть (n_rows, 6) для всех строк. y — подмена меток для проверки."""
    import harness
    a = D.a
    P = prep(D)
    t = a.t.values
    cfg = VARS[var]
    EPOCHS, LR, ID_LR = cfg["ep"], cfg["lr"], cfg["id_lr"]
    if cfg["target"] == "click":
        y = a.y.values if y is None else y
        tr = np.flatnonzero(~np.isnan(y) & (t < bound) & (a.split.values == 0) & (a.s_end.values < bound))
        target = y[tr]
    else:
        tr = np.flatnonzero(t < bound - geo.ECHO)
        target = P["echo"][tr]
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    rng = np.random.RandomState(seed)
    t0 = time.time()
    with harness.gpu_slot():
        m = TwoTower(P, cfg["ids"]).to(DEV)
        ids = [p for n, p in m.named_parameters() if n.endswith("id.weight")]
        dense = [p for n, p in m.named_parameters() if not n.endswith("id.weight")]
        opts = [torch.optim.AdamW(dense, lr=LR, weight_decay=1e-5)] + ([torch.optim.Adagrad(ids, lr=ID_LR)] if ids else [])
        yt = torch.as_tensor(target, dtype=torch.float32, device=DEV)
        rt = torch.as_tensor(tr, dtype=torch.long, device=DEV)
        lossf = nn.BCEWithLogitsLoss()
        for ep in range(EPOCHS):
            m.train()
            perm = torch.as_tensor(rng.permutation(len(tr)), device=DEV)
            tot = 0.0
            for k in range(0, len(tr), BATCH):
                j = perm[k:k + BATCH]
                if len(j) < 2:
                    continue
                loss = lossf(m(P, rt[j])[:, 1], yt[j])
                for o in opts:
                    o.zero_grad(set_to_none=True)
                loss.backward()
                for o in opts:
                    o.step()
                tot += float(loss.detach()) * len(j)
            geo.log(f"  башни {var} граница {bound}: эпоха {ep}, строк {len(tr)}, logloss {tot / len(tr):.4f}")
        m.eval()
        out = np.zeros((len(a), len(COLS)), np.float32)
        with torch.no_grad():
            for k in range(0, len(a), 65536):
                r = torch.arange(k, min(k + 65536, len(a)), device=DEV)
                out[k:k + len(r)] = m(P, r).cpu().numpy()
        del m, opts
        torch.cuda.empty_cache()
    # для лога: AUC логита на 8 часах после границы (метки только для замера, в обучение не идут)
    nxt = np.flatnonzero((t >= bound) & (t < bound + 480) & ~np.isnan(a.y.values))
    if len(nxt):
        geo.log(f"  башни {var} граница {bound}: {time.time() - t0:.0f} с, AUC логита на [{bound}, {bound + 480}) "
                f"{roc_auc_score(a.y.values[nxt], out[nxt, 1]):.4f}, произведения {roc_auc_score(a.y.values[nxt], out[nxt, 0]):.4f}")
    return out


def predict_all(D, var, bound):
    path = geo.OUT / f"tower_{var}_b{bound}.npy"
    if path.exists():
        return np.load(path)
    out = fit_predict(D, var, bound)
    np.save(path, out)
    return out


def make(var, cols=COLS):
    """Признак блока: f(D, blocks) -> DataFrame по rid."""
    def f(D, blocks):
        a = D.a
        t = a.t.values
        parts = []
        for b0, b1, cut in geo.norm(blocks):
            bound = cut if VARS[var]["target"] == "click" else b0
            P = predict_all(D, var, bound)
            rows = np.flatnonzero((t >= b0) & (t < b1))
            sel = [COLS.index(c) for c in cols]
            f_ = pd.DataFrame(P[rows][:, sel], index=a.rid.values[rows], columns=[f"tt{var}_{c}" for c in cols])
            f_.index.name = "rid"
            parts.append(f_)
        return pd.concat(parts)
    f.__name__ = f"tower_{var}"
    return f


def single_auc(D, var):
    """AUC самого произведения и логита как одиночного признака на V8 и V."""
    import harness
    a = D.a
    t, y = a.t.values, a.y.values
    res = {}
    for fold in ("V8", "V"):
        b0, b1, cut = harness.FOLDS[fold]
        bound = cut if VARS[var]["target"] == "click" else b0
        P = predict_all(D, var, bound)
        rows = np.flatnonzero((t >= b0) & (t < b1))
        res[fold] = {c: round(roc_auc_score(y[rows], P[rows, k]), 4) for k, c in enumerate(COLS)}
        geo.log(f"одиночный AUC, вариант {var}, {fold} (n = {len(rows)}): {res[fold]}")
    return res


# ----------------------------------------------------------------- проверка на утечку
def audit(D, cut=960, var="id"):
    """Метки с t >= cut инвертированы (это train после cut и весь val): прогноз для строк блока (cut, cut + 480) не должен
    измениться. Контроль: инверсия меток t < 480 обязана его менять."""
    a = D.a
    t, y = a.t.values, a.y.values
    rows = np.flatnonzero((t >= cut) & (t < cut + 480))
    ref = fit_predict(D, var, cut)
    bad = np.where((t >= cut) & ~np.isnan(y), 1 - y, y)
    alt = fit_predict(D, var, cut, y=bad)
    ctl = np.where((t < 480) & ~np.isnan(y), 1 - y, y)
    con = fit_predict(D, var, cut, y=ctl)
    d_alt = int((np.abs(ref[rows] - alt[rows]) > 1e-6 * (1 + np.abs(ref[rows]))).sum())
    d_con = int((np.abs(ref[rows] - con[rows]) > 1e-6 * (1 + np.abs(ref[rows]))).sum())
    geo.log(f"ПРОВЕРКА вариант {var}, граница {cut}: инвертировано меток с t >= {cut}: {int(((t >= cut) & ~np.isnan(y)).sum())}; "
            f"ячеек блока {ref[rows].size}, расхождений {d_alt} -> {'OK' if d_alt == 0 else 'УТЕЧКА'}; "
            f"контроль (метки t < 480 инвертированы): расхождений {d_con} -> {'OK' if d_con > 0 else 'ПРОВЕРКА НИЧЕГО НЕ ЛОВИТ'}")


if __name__ == "__main__":
    import harness
    what = sys.argv[1] if len(sys.argv) > 1 else "measure"
    D = harness.data()
    if what == "audit":
        audit(D, int(sys.argv[2]) if len(sys.argv) > 2 else 960, sys.argv[3] if len(sys.argv) > 3 else "id")
    elif what == "smoke":
        for v in sys.argv[2].split(","):
            single_auc(D, v)
    elif what == "measure":
        # постановка exp_union.py: обучающие блоки G0, наши признаки + 109 признаков команды без меток, окна V8 и V
        import json
        import feats8
        SRC = Path("/home/ivan/Desktop/MIPT_2026-2027_hw/final_project_team_strict/strict_compare")
        names = json.loads((SRC / "strict_features.json").read_text())
        MOVE = ["tm_context_ctr_item_state", "tm_context_n_item_state"]
        LF = [c for c in names["label_free"] if c not in MOVE]
        raw = pd.read_parquet(geo.CACHE / "raw.parquet", columns=["rid", "row_id"])
        tm = raw.merge(pd.read_parquet(SRC / "strict_features.parquet").drop(columns="block"), on="row_id", how="left",
                       validate="one_to_one").drop(columns="row_id").set_index("rid").sort_index()
        assert len(tm) == len(raw) and tm[LF].notna().any(axis=1).mean() > 0.99
        harness.TRAIN = [(b, b + 480, b) for b in range(480, 2880, 480)]
        C = [feats8.content_feats]
        runs = {"control": ("башни: контроль", C),
                "c_dot": ("башни: + произведение, без id", C + [make("c", ("dot",))]),
                "c": ("башни: + 6 колонок, без id", C + [make("c")]),
                "id": ("башни: + 6 колонок, с id", C + [make("id")]),
                "id_dot": ("башни: + произведение, с id", C + [make("id", ("dot",))]),
                "e": ("башни: + 6 колонок, цель повтор", C + [make("e")])}
        for v in ("c", "id", "e"):
            if any(k.startswith(v) for k in sys.argv[2].split(",")):
                single_auc(D, v)
        for k in sys.argv[2].split(","):
            name, bf = runs[k]
            harness.measure(D, name, block_feats=bf, static={"TM": tm[LF]}, folds=("V8", "V"))
