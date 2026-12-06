"""Замер: что даёт утро val, если проверять на вечере того же дня.

Три варианта на одних и тех же проверочных строках (val после 10:00):
утро не используем; метки утра попадают в статистики прошлого; строки утра ещё и добавлены в обучение.
Запуск: python scratch/checks/val_morning.py (кеш стенда должен быть собран).
"""
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import lab

t0 = time.time()
a = lab.base().reset_index()
a["clicked"] = pd.read_parquet(lab.CACHE / "labels.parquet").set_index("rid").clicked.reindex(a.rid).values
a["ui"] = a.u.astype(np.int64) * lab.N_ITEMS + a.i
a["uc"] = a.u.astype(np.int64) * 8 + a.cat
KEYS = [("u", "u"), ("ui", "ui"), ("s", "s"), ("uc", "uc"), ("i", "i")]
LAB = [("i", "item", 20), ("u", "user", 5), ("ui", "pair", 2), ("uc", "ucat", 5), ("brand_code", "brand", 50)]
A = lab.GROUPS["A"]; D = 1440

def build(b0, b1, cut, lab_before):
    """Как в build_cache.build, но граница размеченного прошлого задаётся отдельно от начала блока."""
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
    src = a[(a.t < lab_before) & a.clicked.notna()]
    hours = lab_before / 60.0
    for key, nm, k in LAB:
        s = src.groupby(key).clicked.agg(["sum", "size"]).reset_index()
        m = blk[[key]].merge(s, on=key, how="left")
        F[f"{nm}_n_ph"] = (m["size"].fillna(0) / hours).values.astype("float32")
        F[f"{nm}_clk"] = m["sum"].fillna(0).values.astype("float32")
        F[f"{nm}_ctr"] = ((m["sum"].fillna(0) + 0.095 * k) / (m["size"].fillna(0) + k)).values.astype("float32")
    X = pd.concat([blk[["rid"] + A].reset_index(drop=True), F.reset_index(drop=True)], axis=1).set_index("rid")
    return X, blk.clicked.values.astype("float32")

val = a[a.split == 1]
print("строк val по часам:", val.groupby("hour").size().to_dict())
cum = val.groupby("hour").size().cumsum()
h0 = int((cum - 100000).abs().idxmin()) + 1
b0H = 2 * D + h0 * 60
print(f"граница: {h0}:00, в раннюю часть {int((val.t < b0H).sum())}, в позднюю {int((val.t >= b0H).sum())}")

# сверка копии с кешем стенда
Xc, yc = build(2 * D, 2 * D + 960, 2 * D + 960, 2 * D); ref = lab.block("V")
same = all(np.allclose(Xc[c].values, ref[c].reindex(Xc.index).values, equal_nan=True) for c in lab.SETS["C"])
print("копия построителя совпадает с кешем:", same, flush=True)

CUT = 2 * D + 960
H_stale, yH = build(b0H, CUT, CUT, 2 * D)        # поздняя часть val, метки утра НЕ известны
H_fresh, _ = build(b0H, CUT, CUT, b0H)           # поздняя часть val, метки утра известны
V1, yV1 = build(2 * D, b0H, b0H, 2 * D)          # ранняя часть val как обучающий блок, будущее обрезано на границе
T = pd.concat([lab.block(b) for b in ("T1", "T2", "T3")]); yT = T.pop("y").values
print("блоки построены", round(time.time() - t0), "с", flush=True)

def run(Xtr, ytr, Xte, cols):
    return float(np.mean([lab.auc(yH, lab.fit_predict(Xtr[cols], ytr, Xte[cols], seed=k)[0]) for k in (0, 1)]))

TV = pd.concat([T, V1]); yTV = np.concatenate([yT, yV1])
for s in ("B", "C"):
    cols = lab.SETS[s]
    r1 = run(T, yT, H_stale, cols)
    r3 = run(T, yT, H_fresh, cols)
    r2 = run(TV, yTV, H_fresh, cols)
    print(f"набор {s}: без утра {r1:.4f} | свежие метки утра в признаках {r3:.4f} ({r3 - r1:+.4f}) | плюс строки утра в обучении {r2:.4f} ({r2 - r1:+.4f})", flush=True)
print("всего", round(time.time() - t0), "с")
