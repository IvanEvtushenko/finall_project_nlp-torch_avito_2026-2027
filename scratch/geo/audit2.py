"""Проверка трёх правил организаторов на строгом конвейере (GEO_GEOM=g2, семейства A,S,L,H,G,K).

  trunc  — обрезка ленты: для строк val, test (и пары строк train) оставить только t' < t и саму строку, пересчитать
           geo.stream, geo.label_feats и feats5.cluster_feats для её блока с её cut, сверить с полной лентой
           (правила 1 и 2). s_start и s_end пересчитываются по обрезанной ленте: в момент показа будущее сессии неизвестно;
  labels — метки val инвертированы: признаки L, G, K блока test и обучающих блоков не должны измениться (правило 3);
           метки после cut испорчены: признаки обучающего блока (2400, 2880, 1440) не должны измениться (правило 3);
           контроль чувствительности: порча меток до cut обязана менять признаки;
  mats   — матрицы out/mat_<тег>_TEST_*: обучающие строки только из train-блоков, нет req_* и pr_*, и значения S, L, G, K
           совпадают со свежим пересчётом текущим кодом (кеш out/ не устарел).

Кеш признаков пишется в отдельную папку GEO_OUT (по умолчанию временная), out/ только читается в части mats.
Запуск: GEO_GEOM=g2 python scratch/geo/audit2.py [trunc|labels|mats|all] [число строк для trunc] [тег матриц]
"""
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("GEO_OUT", tempfile.mkdtemp(prefix="geo_audit2_"))
os.environ.setdefault("GEO_GEOM", "g2")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd

import geo
assert geo.OUT.resolve() != (HERE / "out").resolve(), "GEO_OUT должен указывать не на out/"
import feats3
import feats5
import final
import run

WHAT = sys.argv[1] if len(sys.argv) > 1 else "all"
N_ROWS = int(sys.argv[2]) if len(sys.argv) > 2 else 10
TAG = sys.argv[3] if len(sys.argv) > 3 else "s2"
TEST = run.FOLDS["TEST"]                 # (3840, 4320, 2880) в g2
TRAIN = list(final.TRAIN_BLOCKS)         # (1440,1920,480), (1920,2400,960), (2400,2880,1440)
assert TEST == (3840, 4320, 2880) and final.GEOM == "g2", (TEST, final.GEOM)
LAB_DROP = ["lab_hours", "lab_prior"]
RESULT = {}


class D_:
    """Минимальный аналог run.Data для feats3/feats5: только строки."""
    def __init__(self, a):
        self.a = a


def ndiff(x, y):
    """Число несовпавших значений по колонкам (NaN == NaN; NaN против числа — расхождение)."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.ndim == 1:
        x, y = x[:, None], y[:, None]
    nan2 = np.isnan(x) & np.isnan(y)
    close = np.abs(x - y) <= 1e-6 * (1 + np.abs(x))
    return (~(nan2 | close)).sum(axis=0)


def report(name, cols, d):
    bad = [(c, int(k)) for c, k in zip(cols, d) if k]
    geo.log(f"  {name}: значений {int(np.size(d))} колонок, расхождений {int(np.sum(d))}", bad[:6])
    return int(np.sum(d))


_CLU = {}
_clusters = feats5.clusters


def memo_clusters(*args):
    """Кластеры считаются один раз (по векторам, без меток; первый вызов — по полным строкам) и дальше не пересчитываются."""
    if "tc" not in _CLU:
        fresh_out("clusters")
        _CLU["tc"], _CLU["ic"] = _clusters(*args)
    return _CLU["tc"], _CLU["ic"]


feats5.clusters = memo_clusters


def fresh_out(name):
    """Своя пустая папка кеша на каждый пересчёт: кеш одного варианта не подменяет другой."""
    p = Path(os.environ["GEO_OUT"]) / name
    p.mkdir(parents=True, exist_ok=True)
    assert not any(p.iterdir()), p
    geo.OUT = p
    return p


def families(a, keys, block, gb=None, tag="x"):
    """L, G (все колонки), K для одного блока, без чтения кеша."""
    b0, b1, cut = block
    L = geo.label_feats(a, keys, b0, b1, "full", None, cut)
    D = D_(a)
    gb = gb if gb is not None else feats3.graph_base(D)
    G = feats3.one_block(D, gb, b0, b1, cut)
    fresh_out(f"k_{tag}_{b0}_{b1}_{cut}")
    K = feats5.cluster_feats(D, [block])
    return {"L": L, "G": G, "K": K}


# ----------------------------------------------------------------- 1. обрезка ленты
def check_trunc(a, keys, S_full):
    rng = np.random.RandomState(11)
    t = a.t.values
    base = (S_full.u_before.values >= 5) & (S_full.req_n.values >= 2)      # с прошлым и с соседями по запросу
    # соседи в ту же минуту у того же устройства: если бы строки минуты протекали, здесь это было бы видно
    same_min_u = keys["u"].wsum(keys["u"].cs(np.ones(len(a))), t, t + 1) >= 3
    pools = {"test": np.flatnonzero(base & same_min_u & (t >= 3840)),
             "val": np.flatnonzero(base & same_min_u & (t >= 2880) & (t < 3840)),
             "train": np.flatnonzero(base & same_min_u & (t >= 2400) & (t < 2880))}
    n_tr = 2 if N_ROWS >= 8 else 0
    take = {"test": (N_ROWS - n_tr + 1) // 2, "val": (N_ROWS - n_tr) // 2, "train": n_tr}
    picked = [(k, int(x)) for k, m in take.items() for x in rng.choice(pools[k], m, replace=False)]
    S_cols = [c for c in S_full.columns if not c.startswith("req_")]       # колонки, которые идут в модель
    rows, tot, full = [], 0, {}
    gb_full = feats3.graph_base(D_(a))
    for part, x in picked:
        c = int(t[x])
        block = TEST if c >= 3840 else (3360, 3840, 2400) if c >= 3360 else (2880, 3840, 2880) if c >= 2880 else (2400, 2880, 1440)
        keep = (t < c) | (a.rid.values == x)
        sub = a[keep].copy()
        old = sub.rid.values
        sub["rid"] = np.arange(len(sub), dtype=np.int32)
        sub.index = sub.rid.values
        g = sub.groupby("s").t                                                 # будущее сессии в момент показа неизвестно
        sub["s_start"] = g.transform("min").astype(np.int32)
        sub["s_end"] = g.transform("max").astype(np.int32)
        j = int(np.flatnonzero(old == x)[0])
        k2 = geo.make_keys(sub)
        S2 = geo.stream(sub, k2)
        dS = ndiff(S_full.loc[[x], S_cols].to_numpy(), S2.loc[[j], S_cols].to_numpy())
        # контроль чувствительности: req_* (состав своего запроса, в модель не идут) обязаны поменяться от обрезки
        R_cols = [c for c in S_full.columns if c.startswith("req_")]
        dR = int(ndiff(S_full.loc[[x], R_cols].to_numpy(), S2.loc[[j], R_cols].to_numpy()).sum())
        geo.log(f"  контроль req_* (выброшены из модели, должны отличаться): отличаются {dR} из {len(R_cols)}")
        if block not in full:
            full[block] = families(a, keys, block, gb_full, tag="tfull")
        fr = full[block]
        tr = families(sub, k2, block, tag=f"tc{x}")
        dL = ndiff(fr["L"].loc[[x]].to_numpy(), tr["L"].loc[[j]].to_numpy())
        dK = ndiff(fr["K"].loc[[x]].to_numpy(), tr["K"].loc[[j]].to_numpy())
        dG = ndiff(fr["G"].loc[[x]].to_numpy(), tr["G"].loc[[j]].to_numpy())
        same = int(((t == c) & (a.u.values == a.u.values[x])).sum() - 1)
        geo.log(f"trunc {part:5s} rid {x} минута {c} блок {block}: убрано строк той же минуты у устройства {same}, "
                f"всего строк минуты {int((t == c).sum()) - 1}, позже {int((t > c).sum())}")
        n = report("S", S_cols, dS) + report("L", list(fr["L"].columns), dL) + report("K", list(fr["K"].columns), dK) \
            + report("G", list(fr["G"].columns), dG)
        tot += n
        rows.append(dict(part=part, rid=x, t=c, cols=len(S_cols) + dL.size + dK.size + dG.size, diffs=n))
    RESULT["trunc"] = dict(rows=len(rows), diffs=tot, detail=rows)
    print("ИТОГ trunc:", f"строк {len(rows)}, расхождений {tot}", "OK" if tot == 0 else "НАРУШЕНИЕ", flush=True)


# ----------------------------------------------------------------- 2–3. порча меток
def compare(name, ref, alt, expect_same=True):
    tot, cells = 0, 0
    for fam in ("L", "G", "K"):
        x, y = ref[fam], alt[fam]
        assert (x.index.values == y.index.values).all()
        d = ndiff(x.to_numpy(), y.to_numpy())
        cells += x.size
        tot += report(f"{name} {fam}", list(x.columns), d)
    ok = (tot == 0) if expect_same else (tot > 0)
    geo.log(f"{name}: ячеек {cells}, расхождений {tot} -> {'OK' if ok else 'ПРОБЛЕМА'}")
    return dict(cells=cells, diffs=tot, ok=bool(ok))


def check_labels(a, keys):
    D = D_(a)
    gb = feats3.graph_base(D)
    blocks = TRAIN + [TEST]
    ref = {b: families(a, keys, b, gb, tag="ref") for b in blocks}
    t, y = a.t.values, a.y.values

    # 2: метки val инвертированы
    a_v = a.copy()
    m = (a.split.values == 1) & ~np.isnan(y)
    a_v["y"] = np.where(m, 1.0 - y, y).astype("float32")
    geo.log(f"инвертировано меток val: {int(m.sum())}")
    for b in blocks:
        RESULT[f"val_inv {b}"] = compare(f"val-инверсия блок {b}", ref[b], families(a_v, keys, b, gb, tag="vinv"))

    # 3: метки после cut испорчены (инверсия всех известных меток с t' >= cut, это и train, и val)
    b = (2400, 2880, 1440)
    a_c = a.copy()
    m = (t >= b[2]) & ~np.isnan(y)
    a_c["y"] = np.where(m, 1.0 - y, y).astype("float32")
    geo.log(f"инвертировано меток с t' >= {b[2]}: {int(m.sum())}")
    RESULT[f"post_cut {b}"] = compare(f"после cut блок {b}", ref[b], families(a_c, keys, b, gb, tag="pcut"))
    # то же для test: всё, что не раньше 2880 (val), — уже проверено выше; добавим метки train в [cut, b0) обучающих блоков
    for bb in TRAIN[:2]:
        a_c2 = a.copy()
        m = (t >= bb[2]) & ~np.isnan(y)
        a_c2["y"] = np.where(m, 1.0 - y, y).astype("float32")
        RESULT[f"post_cut {bb}"] = compare(f"после cut блок {bb}", ref[bb], families(a_c2, keys, bb, gb, tag="pcut2"))

    # контроль: метки до cut обязаны влиять (иначе проверка ничего не ловит)
    a_k = a.copy()
    m = (t < 480) & ~np.isnan(y)
    a_k["y"] = np.where(m, 1.0 - y, y).astype("float32")
    for bb in (b, TEST):
        RESULT[f"control {bb}"] = compare(f"контроль: метки t'<480, блок {bb}", ref[bb], families(a_k, keys, bb, gb, tag="ctl"),
                                          expect_same=False)
    ok = all(v["ok"] for k, v in RESULT.items() if k.startswith(("val_inv", "post_cut", "control")))
    print("ИТОГ labels:", "OK" if ok else "ЕСТЬ ПРОБЛЕМА",
          {k: (v["cells"], v["diffs"]) for k, v in RESULT.items() if not k.startswith("trunc")}, flush=True)
    return ref


# ----------------------------------------------------------------- 4. матрицы out/mat_<тег>_TEST_*
def check_mats(a, keys, S_full, ref):
    out = HERE / "out"
    tr = pd.read_parquet(out / f"mat_{TAG}_TEST_train.parquet")
    ev = pd.read_parquet(out / f"mat_{TAG}_TEST_eval.parquet")
    t, split, s0 = a.t.values, a.split.values, a.s_start.values
    rid_tr = np.concatenate([np.flatnonzero((t >= b0) & (t < b1) & (s0 >= b0)) for b0, b1, _ in TRAIN])
    y_exp = a.y.values[rid_tr]
    res = dict(n_train=len(tr), n_train_expected=len(rid_tr), ctr_train=float(tr.y.mean()), ctr_expected=float(np.nanmean(y_exp)),
               split_of_expected=np.bincount(split[rid_tr], minlength=3).tolist(),
               y_identical=bool(len(tr) == len(rid_tr) and np.array_equal(tr.y.to_numpy(np.float32), y_exp.astype(np.float32))),
               val_rows_ctr=float(np.nanmean(a.y.values[split == 1])),
               bad_cols=[c for c in tr.columns if c.startswith(("req_", "pr_"))] + [c for c in ev.columns if c.startswith(("req_", "pr_"))],
               eval_rows=len(ev), eval_all_test=bool((split[ev.rid.values] == 2).all()), eval_y_nan=bool(ev.y.isna().all()),
               t_from_b0_train=(float(tr.t_from_b0.min()), float(tr.t_from_b0.max())),
               t_from_b0_eval=(float(ev.t_from_b0.min()), float(ev.t_from_b0.max())))
    for fold in ("V", "V8"):     # обучающие строки всех фолдов одни и те же
        p = out / f"mat_{TAG}_{fold}_train.parquet"
        if p.exists():
            yy = pd.read_parquet(p, columns=["y"]).y.to_numpy(np.float32)
            res[f"same_train_as_{fold}"] = bool(np.array_equal(yy, tr.y.to_numpy(np.float32)))
    geo.log("mats", res)
    # значения в матрицах против свежего пересчёта текущим кодом
    stale = {}
    S_cols = [c for c in S_full.columns if not c.startswith("req_")]
    fam_eval = {"S": S_full.loc[ev.rid.values, S_cols]}
    fam_eval.update({k: v.loc[ev.rid.values] for k, v in ref[TEST].items()})
    fam_tr = {"S": S_full.loc[rid_tr, S_cols]}
    for k in ("L", "G", "K"):
        fam_tr[k] = pd.concat([ref[b][k] for b in TRAIN]).loc[rid_tr] if len(tr) == len(rid_tr) else None
    for side, mat, fam in (("eval", ev, fam_eval), ("train", tr, fam_tr)):
        for k, f in fam.items():
            if f is None:
                continue
            cols = [c for c in f.columns if c in mat.columns and c not in LAB_DROP]
            if k == "G":
                cols = [c for c in cols if c in feats3.ITEM]
            missing = [c for c in f.columns if c not in mat.columns and c not in LAB_DROP and not (k == "G" and c not in feats3.ITEM)]
            d = ndiff(mat[cols].to_numpy(), f[cols].to_numpy())
            stale[f"{side} {k}"] = (len(cols), int(d.sum()), missing[:5])
            report(f"mat {side} {k} против свежего пересчёта", cols, d)
    known = set(a.columns) | set(S_full.columns) | {c for v in ref[TEST].values() for c in v.columns} | {"y", "rid", "row_id"}
    res["cols_not_from_SLGK_or_base"] = sorted(c for c in tr.columns if c not in known and not c.startswith("h_"))
    res["stale"] = stale
    RESULT["mats"] = res
    print("ИТОГ mats:", res, flush=True)


def check_codes(a):
    """Коды *_code из build_cache.py идут в модель числом. Если код зависит от строк test, это показы позже строки (правило 1)."""
    raw = pd.read_parquet(geo.CACHE / "raw.parquet")
    meta = pd.read_json(geo.CACHE / "meta.json", typ="series")
    split, res = a.split.values, {}
    for c in meta["cat_cols"]:
        x = raw[c]
        m = x.notna().values
        r_all = x.map(pd.Series(np.arange(x.nunique()), index=x.value_counts().index)).values
        vc = x[split != 2].value_counts()
        r_nt = x.map(pd.Series(np.arange(len(vc)), index=vc.index)).values
        ch = m & (r_all != r_nt)
        if ch.any():
            res[c] = (int(m.sum()), int(ch.sum()), round(float(ch[split == 0].mean()), 3))
    geo.log("коды, которые сменились бы без строк test (непустых, сменилось, доля в train):", res)
    print("ИТОГ codes:", "OK" if not res else f"НАРУШЕНИЕ правила 1: {len(res)} колонок *_code зависят от строк test", flush=True)


def main():
    if WHAT == "codes":
        return check_codes(geo.load())
    a = geo.load()
    keys = geo.make_keys(a)
    geo.log("строк", len(a), "GEO_OUT", os.environ["GEO_OUT"])
    S_full = None
    if WHAT in ("trunc", "mats", "all"):
        fresh_out("stream_full")
        S_full = geo.stream(a, keys)
        geo.log("полная лента пересчитана", S_full.shape)
    if WHAT in ("trunc", "all"):
        check_trunc(a, keys, S_full)
    ref = None
    if WHAT in ("labels", "mats", "all"):
        ref = check_labels(a, keys)
    if WHAT in ("mats", "all"):
        check_mats(a, keys, S_full, ref)


if __name__ == "__main__":
    main()
