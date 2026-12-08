"""Проверка трёх правил организаторов на матрицах конвейера. Перенесено из scratch/geo/audit2.py.

  trunc  — обрезка ленты: для строк val, test (и пары строк train) оставить только t' < t и саму строку, пересчитать
           geo.stream, geo.label_feats и feats3.one_block для её блока с её cut, сверить с полной лентой (правила 1 и 2).
           s_start и s_end пересчитываются по обрезанной ленте: в момент показа будущее сессии неизвестно;
  labels — метки val инвертированы: признаки L, G обучающих блоков и блока test не должны измениться (правило 3);
           метки после cut испорчены: признаки обучающих блоков не должны измениться (правило 3);
           контроль чувствительности: порча меток до cut обязана менять признаки;
  mats   — матрицы конвейера mat_train и mat_TEST_eval: обучающие строки только из train, нет req_* и pr_*, значения
           S, L, G и C совпадают со свежим пересчётом текущим кодом (кеш признаков не устарел).

Отличия от audit2.py: блоки берутся из конфига (обучающие блоки и окна), а не из геометрии g2; семейства K (кластеры)
в итоге нет, его проверка убрана; в mats добавлено семейство C (прогноз доли кликов объявления), его пересчёт пишется
во временную папку. Проверка codes не перенесена: перекодировка категорий по train сделана в run.row_fields.
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import feats3, feats8, geo, run

LAB_DROP = ["lab_hours", "lab_prior"]


class D_:
    """Минимальный аналог run.Data для feats3 (только строки) и feats8 (ещё поля строки, fields=True)."""
    def __init__(self, a, fields=False):
        self.a = a
        if fields:
            self.A, self.Af = run.row_fields(a)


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


def families(a, keys, block, gb=None):
    """L и G (все колонки) для одного блока, без чтения кеша."""
    b0, b1, cut = block
    L = geo.label_feats(a, keys, b0, b1, "full", None, cut)
    D = D_(a)
    gb = gb if gb is not None else feats3.graph_base(D)
    G = feats3.one_block(D, gb, b0, b1, cut)
    return {"L": L, "G": G}


class Audit:
    def __init__(self, cfg, work):
        self.cfg, self.work = cfg, Path(work)
        self.train = [tuple(b) for b in cfg["train_blocks"]]
        self.windows = {k: tuple(v) for k, v in cfg["windows"].items()}
        self.test = self.windows["TEST"]
        self.a = geo.load()
        self.keys = geo.make_keys(self.a)
        self.gb = feats3.graph_base(D_(self.a))
        self.result = {}

    def block_of(self, c):
        """Блок строки с минутой c: окно (сначала с более поздним началом) или обучающий блок."""
        cands = sorted(self.windows.values(), key=lambda b: -b[0]) + self.train
        return next(b for b in cands if b[0] <= c < b[1])

    # ------------------------------------------------------------- 1. обрезка ленты
    def trunc(self, S_full, n_rows):
        a, keys = self.a, self.keys
        rng = np.random.RandomState(11)
        t = a.t.values
        base = (S_full.u_before.values >= 5) & (S_full.req_n.values >= 2)      # с прошлым и с соседями по запросу
        # соседи в ту же минуту у того же устройства: если бы строки минуты протекали, здесь это было бы видно
        same_min_u = keys["u"].wsum(keys["u"].cs(np.ones(len(a))), t, t + 1) >= 3
        pools = {"test": np.flatnonzero(base & same_min_u & (t >= 3840)),
                 "val": np.flatnonzero(base & same_min_u & (t >= 2880) & (t < 3840)),
                 "train": np.flatnonzero(base & same_min_u & (t >= 2400) & (t < 2880))}
        n_tr = 2 if n_rows >= 8 else 0
        take = {"test": (n_rows - n_tr + 1) // 2, "val": (n_rows - n_tr) // 2, "train": n_tr}
        picked = [(k, int(x)) for k, m in take.items() for x in rng.choice(pools[k], m, replace=False)]
        # по каждому обучающему блоку: per_block строк, из них две с первых 10 минут блока (там будущее сессий ближе всего)
        per_block = self.cfg["audit"].get("trunc_per_block", 0)
        for b0, b1, _ in self.train if per_block else []:
            for lo, hi, m in ((b0, b0 + 10, min(2, per_block)), (b0 + 10, b1, per_block - min(2, per_block))):
                pool = np.flatnonzero(base & same_min_u & (t >= lo) & (t < hi))
                pool = pool if len(pool) >= m else np.flatnonzero((t >= lo) & (t < hi))
                picked += [(f"b{b0}", int(x)) for x in rng.choice(pool, m, replace=False)] if m else []
        S_cols = [c for c in S_full.columns if not c.startswith("req_")]       # колонки, которые идут в модель
        rows, tot, full = [], 0, {}
        for part, x in picked:
            c = int(t[x])
            block = self.block_of(c)
            keep = (t < c) | (a.rid.values == x)
            sub = a[keep].copy()
            old = sub.rid.values
            sub["rid"] = np.arange(len(sub), dtype=np.int32)
            sub.index = sub.rid.values
            g = sub.groupby("s").t                                             # будущее сессии в момент показа неизвестно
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
                full[block] = families(a, keys, block, self.gb)
            fr = full[block]
            tr = families(sub, k2, block)
            dL = ndiff(fr["L"].loc[[x]].to_numpy(), tr["L"].loc[[j]].to_numpy())
            dG = ndiff(fr["G"].loc[[x]].to_numpy(), tr["G"].loc[[j]].to_numpy())
            same = int(((t == c) & (a.u.values == a.u.values[x])).sum() - 1)
            geo.log(f"trunc {part:6s} rid {x} минута {c} блок {block}: убрано строк той же минуты у устройства {same}, "
                    f"всего строк минуты {int((t == c).sum()) - 1}, позже {int((t > c).sum())}")
            n = report("S", S_cols, dS) + report("L", list(fr["L"].columns), dL) + report("G", list(fr["G"].columns), dG)
            tot += n
            rows.append(dict(part=part, rid=x, t=c, cols=len(S_cols) + dL.size + dG.size, diffs=n, req_changed=dR))
        self.result["trunc"] = dict(rows=len(rows), diffs=tot, ok=tot == 0, detail=rows)
        print("ИТОГ trunc:", f"строк {len(rows)}, расхождений {tot}", "OK" if tot == 0 else "НАРУШЕНИЕ", flush=True)

    # ------------------------------------------------------------- 2–3. порча меток
    def compare(self, name, ref, alt, expect_same=True):
        tot, cells = 0, 0
        for fam in ("L", "G"):
            x, y = ref[fam], alt[fam]
            assert (x.index.values == y.index.values).all()
            d = ndiff(x.to_numpy(), y.to_numpy())
            cells += x.size
            tot += report(f"{name} {fam}", list(x.columns), d)
        ok = (tot == 0) if expect_same else (tot > 0)
        geo.log(f"{name}: ячеек {cells}, расхождений {tot} -> {'OK' if ok else 'ПРОБЛЕМА'}")
        return dict(cells=cells, diffs=tot, ok=bool(ok))

    def refs(self):
        if not hasattr(self, "_ref"):
            self._ref = {b: families(self.a, self.keys, b, self.gb) for b in self.train + [self.test]}
        return self._ref

    def labels(self):
        a, keys, gb = self.a, self.keys, self.gb
        ref = self.refs()
        blocks = list(ref)
        t, y = a.t.values, a.y.values
        res = {}
        # 2: метки val инвертированы
        a_v = a.copy()
        m = (a.split.values == 1) & ~np.isnan(y)
        a_v["y"] = np.where(m, 1.0 - y, y).astype("float32")
        geo.log(f"инвертировано меток val: {int(m.sum())}")
        for b in blocks:
            res[f"val_inv {b}"] = self.compare(f"val-инверсия блок {b}", ref[b], families(a_v, keys, b, gb))
        # 3: метки с t' >= cut испорчены (и train, и val): признаки обучающего блока не должны измениться
        for b in self.train:
            a_c = a.copy()
            m = (t >= b[2]) & ~np.isnan(y)
            a_c["y"] = np.where(m, 1.0 - y, y).astype("float32")
            res[f"post_cut {b}"] = self.compare(f"после cut блок {b}", ref[b], families(a_c, keys, b, gb))
        # контроль: метки до 480 обязаны влиять (иначе проверка ничего не ловит)
        a_k = a.copy()
        m = (t < 480) & ~np.isnan(y)
        a_k["y"] = np.where(m, 1.0 - y, y).astype("float32")
        for b in (self.train[-1], self.test):
            res[f"control {b}"] = self.compare(f"контроль: метки t'<480, блок {b}", ref[b], families(a_k, keys, b, gb),
                                               expect_same=False)
        ok = all(v["ok"] for v in res.values())
        self.result["labels"] = dict(ok=ok, detail={k: (v["cells"], v["diffs"], v["ok"]) for k, v in res.items()})
        print("ИТОГ labels:", "OK" if ok else "ЕСТЬ ПРОБЛЕМА", flush=True)

    # ------------------------------------------------------------- 4. матрицы конвейера
    def mats(self, S_full):
        a, work = self.a, self.work
        ref = self.refs()
        tr = pd.read_parquet(work / "mat_train.parquet")
        ev = pd.read_parquet(work / "mat_TEST_eval.parquet")
        t, split, s0 = a.t.values, a.split.values, a.s_start.values
        rid_tr = np.concatenate([np.flatnonzero((t >= b0) & (t < b1) & (s0 >= b0)) for b0, b1, _ in self.train])
        y_exp = a.y.values[rid_tr]
        res = dict(n_train=len(tr), n_train_expected=len(rid_tr), ctr_train=float(tr.y.mean()),
                   ctr_expected=float(np.nanmean(y_exp)),
                   split_of_expected=np.bincount(split[rid_tr], minlength=3).tolist(),
                   train_rows_all_from_train=bool((split[rid_tr] == 0).all()),
                   y_identical=bool(len(tr) == len(rid_tr) and np.array_equal(tr.y.to_numpy(np.float32), y_exp.astype(np.float32))),
                   bad_cols=[c for c in tr.columns if c.startswith(("req_", "pr_"))] + [c for c in ev.columns if c.startswith(("req_", "pr_"))],
                   eval_rows=len(ev), eval_all_test=bool((split[ev.rid.values] == 2).all()), eval_y_nan=bool(ev.y.isna().all()),
                   t_from_b0_train=(float(tr.t_from_b0.min()), float(tr.t_from_b0.max())),
                   t_from_b0_eval=(float(ev.t_from_b0.min()), float(ev.t_from_b0.max())))
        geo.log("mats", res)
        # C пересчитывается заново во временную папку (content_feats пишет кеш в geo.OUT)
        old_out = geo.OUT
        geo.OUT = Path(tempfile.mkdtemp(prefix="strict_audit_"))
        try:
            Dc = D_(a, fields=True)
            C = {b: feats8.content_feats(Dc, [b]) for b in self.train + [self.test]}
        finally:
            geo.OUT = old_out
        stale = {}
        S_cols = [c for c in S_full.columns if not c.startswith("req_")]
        fam_eval = {"S": S_full.loc[ev.rid.values, S_cols], "C": C[self.test].loc[ev.rid.values]}
        fam_eval.update({k: v.loc[ev.rid.values] for k, v in ref[self.test].items()})
        fam_tr = {"S": S_full.loc[rid_tr, S_cols]}
        for k in ("L", "G"):
            fam_tr[k] = pd.concat([ref[b][k] for b in self.train]).loc[rid_tr] if len(tr) == len(rid_tr) else None
        fam_tr["C"] = pd.concat([C[b] for b in self.train]).loc[rid_tr] if len(tr) == len(rid_tr) else None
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
        known = set(a.columns) | set(S_full.columns) | {c for v in ref[self.test].values() for c in v.columns} \
            | set(C[self.test].columns) | {"y", "rid", "row_id"}
        res["cols_not_from_SLGC_or_base"] = sorted(c for c in tr.columns if c not in known and not c.startswith(("h_", "tm_")))
        res["n_cols_h"] = sum(c.startswith("h_") for c in tr.columns)
        res["n_cols_tm"] = sum(c.startswith("tm_") for c in tr.columns)
        res["stale"] = stale
        res["stale_diffs"] = int(sum(v[1] for v in stale.values()))
        res["ok"] = bool(res["stale_diffs"] == 0 and res["y_identical"] and res["train_rows_all_from_train"]
                         and not res["bad_cols"] and res["eval_all_test"] and res["eval_y_nan"])
        self.result["mats"] = res
        print("ИТОГ mats:", "OK" if res["ok"] else "ЕСТЬ ПРОБЛЕМА", res, flush=True)


def run_audit(cfg, work):
    checks = cfg["audit"]["checks"]
    A = Audit(cfg, work)
    geo.log("строк", len(A.a), "проверки", checks)
    S_full = None
    if "trunc" in checks or "mats" in checks:
        S_full = geo.stream(A.a, A.keys)
        geo.log("полная лента пересчитана", S_full.shape)
    if "trunc" in checks:
        A.trunc(S_full, cfg["audit"]["trunc_rows"])
    if "labels" in checks:
        A.labels()
    if "mats" in checks:
        A.mats(S_full)
    return A.result
