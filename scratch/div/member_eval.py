"""Замер нового участника смеси: AUC, корреляция рангов с нынешними моделями, прирост смеси.

Запуск из корня репозитория:  python scratch/div/member_eval.py <папка с pred_V8.parquet и pred_V.parquet> <имя>
В файлах прогноза колонки row_id и p (порядок строк любой). Метки val идут только в подсчёт AUC.
Вес участника выбирается на первых 8 часах val и проверяется на последних 8 часах и на окне с отступом (V8).
База EQ4 — нынешняя смесь четырёх моделей поровну; база NL — сеть + LightGBM поровну (сильнее и честнее).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
ST = ROOT / "data/strict/stages"
S6 = dict(nn="9bb6208b0a88", xgb="d203d0f6e7a8", lgb="25025d1d5341", cat="49a613d0afc1")
RAW = ROOT / "data/raw/val.parquet"          # parquet организаторов, как paths.raw в config/strict.yaml
A_GRID = [0.1, 0.2, 0.3, 0.4, 0.5]


def rk(x):
    return rankdata(x) / len(x)


def auc_w(order, y, W):
    ys = y[order]; Ws = W[:, order]
    wp = Ws * ys; wn = Ws * (1 - ys)
    cn = np.cumsum(wn, axis=1) - wn
    return (wp * cn).sum(1) / (wp.sum(1) * wn.sum(1))


def boot_diff(a, b, y, users, B=1000, seed=0):
    """Парный бутстреп по пользователям: разность AUC(a) - AUC(b)."""
    rng = np.random.default_rng(seed)
    oa, ob = np.argsort(a, kind="stable"), np.argsort(b, kind="stable")
    n_u = int(users.max()) + 1
    d = []
    for _ in range(B // 50):
        W = rng.poisson(1.0, size=(50, n_u)).astype(np.float64)[:, users]
        d.append(auc_w(oa, y, W) - auc_w(ob, y, W))
    d = np.concatenate(d)
    return float(d.std()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def write_base():
    """AUC базовых смесей на окне с отступом и на всём val -> scratch/div/base.json (источник для реестра)."""
    import json
    val = pd.read_parquet(RAW, columns=["row_id", "clicked"]).set_index("row_id").clicked
    out = {}
    for win in ("V8", "V"):
        P = {m: pd.read_parquet(ST / m / k / f"pred_{win}.parquet").set_index("row_id").p for m, k in S6.items()}
        idx = P["lgb"].index
        y = val.reindex(idx).values.astype(np.float64)
        for bname, ms in {"EQ4": ("nn", "xgb", "lgb", "cat"), "NL": ("nn", "lgb")}.items():
            b = rk(np.mean([rk(P[m].reindex(idx).values.astype(np.float64)) for m in ms], axis=0))
            out.setdefault(bname, {})[win] = float(roc_auc_score(y, b))
    (Path(__file__).resolve().parent / "base.json").write_text(json.dumps(out, indent=1))
    print(out)


def main():
    if sys.argv[1] == "--base":
        return write_base()
    mdir, name = Path(sys.argv[1]), sys.argv[2]
    val = pd.read_parquet(RAW, columns=["row_id", "user_id", "day_index", "hour", "minute", "clicked"])
    t = val.day_index.astype("int64") * 1440 + val.hour.astype("int64") * 60 + val.minute.astype("int64")
    val["t"] = t - t.min() + 2880
    val = val.set_index("row_id")
    out = {"name": name}
    data = {}
    for win in ("V8", "V"):
        base = {m: pd.read_parquet(ST / m / k / f"pred_{win}.parquet").set_index("row_id").p for m, k in S6.items()}
        idx = base["lgb"].index
        mem = pd.read_parquet(mdir / f"pred_{win}.parquet").set_index("row_id").p
        assert len(mem) == len(idx) and mem.index.is_unique and set(mem.index) == set(idx), f"{win}: строки не совпали с окном"
        assert mem.notna().all(), f"{win}: в прогнозе есть пропуски"
        P = {m: s.reindex(idx).values.astype(np.float64) for m, s in base.items()}
        P["new"] = mem.reindex(idx).values.astype(np.float64)
        v = val.reindex(idx)
        data[win] = (P, v.clicked.values.astype(np.float64), pd.factorize(v.user_id)[0], v.t.values)
    for win in ("V8", "V"):
        P, y, _, _ = data[win]
        out[f"auc_{win}"] = roc_auc_score(y, P["new"])
    P, y, users, _ = data["V8"]
    R = {m: rk(p) for m, p in P.items()}
    for m in ("lgb", "xgb", "nn", "cat"):
        out[f"corr_{m}"] = float(np.corrcoef(R["new"], R[m])[0, 1])
    print(f"\n=== {name}")
    print(f"AUC участника: окно с отступом {out['auc_V8']:.5f} (n = {len(y)}), весь val {out['auc_V']:.5f}"
          f"   [для сравнения LightGBM 0.65715 / 0.66229, сеть 0.65695 / 0.66203]")
    print("корреляция рангов на окне с отступом: " + ", ".join(f"{m} {out['corr_' + m]:.3f}" for m in ("lgb", "xgb", "nn", "cat")))
    bases = {"EQ4": ("nn", "xgb", "lgb", "cat"), "NL": ("nn", "lgb")}
    for bname, ms in bases.items():
        PV, yV, _, tV = data["V"]
        early, late = tV < 3360, tV >= 3360
        def mix(Pd, mask, a):
            b = rk(np.mean([rk(Pd[m][mask]) for m in ms], axis=0))
            return b if a == 0 else (1 - a) * b + a * rk(Pd["new"][mask])
        e0, l0 = roc_auc_score(yV[early], mix(PV, early, 0)), roc_auc_score(yV[late], mix(PV, late, 0))
        ge = {a: roc_auc_score(yV[early], mix(PV, early, a)) - e0 for a in A_GRID}
        a = max(ge, key=ge.get)
        g_late = roc_auc_score(yV[late], mix(PV, late, a)) - l0
        allm = np.ones(len(y), bool)
        b8, m8 = mix(P, allm, 0), mix(P, allm, a)
        g8 = roc_auc_score(y, m8) - roc_auc_score(y, b8)
        se, lo, hi = boot_diff(m8, b8, y, users)
        best8 = max(roc_auc_score(y, mix(P, allm, x)) for x in A_GRID) - roc_auc_score(y, b8)
        out.update({f"{bname}_a": a, f"{bname}_gain_early": ge[a], f"{bname}_gain_late": g_late, f"{bname}_gain_V8": g8,
                    f"{bname}_lo": lo, f"{bname}_hi": hi, f"{bname}_best_V8": best8})
        print(f"база {bname} ({'+'.join(ms)}): вес участника {a} (выбран на первых 8 ч val, там {ge[a]:+.5f}); "
              f"последние 8 ч val {g_late:+.5f}; окно с отступом {g8:+.5f}, интервал 0,95 [{lo:+.5f}; {hi:+.5f}]; "
              f"потолок по окну {best8:+.5f}")
    ok = out["corr_lgb"] < 0.97 and out["NL_lo"] > 0 and out["NL_gain_V8"] >= 0.0005 and out["NL_gain_late"] > 0
    out["verdict"] = "ПРОХОДИТ" if ok else "не проходит"
    print(f"вердикт: {out['verdict']} (нужно: корреляция с LightGBM < 0,97; прирост к базе NL на окне с отступом >= 0,0005 "
          f"с интервалом выше нуля; плюс на последних 8 ч val)")
    res = Path(__file__).resolve().parent / "results.csv"
    pd.DataFrame([out]).to_csv(res, mode="a", header=not res.exists(), index=False)


if __name__ == "__main__":
    main()
