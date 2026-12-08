"""Подбор настроек XGBoost и сети и веса обучающих строк в строгой постановке (геометрия g2, val не в обучении).

Запуск по шагам (результаты дописываются в out/tune.json):
    python scratch/geo/exp_tune.py mats      # матрицы V8, E16, V через harness.matrices -> кеш в TUNE_CACHE
    python scratch/geo/exp_tune.py xgb       # случайный поиск 28 конфигураций (1 сид, V8 и E16), три лучшие на 2 сидах + V
    python scratch/geo/exp_tune.py weights   # веса строк на лучшей конфигурации
    python scratch/geo/exp_tune.py nn        # варианты сети на mat_s2_{V8,V}, 3 сида
Метки val идут только в замер AUC. Число деревьев и эпох в каждой конфигурации фиксировано, ранней остановки нет.
Всё обучение на карте идёт внутри harness.gpu_slot(), по одному обучению за раз, CPU — 3 потока.
"""
import json
import os
import sys
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(v, "3")

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE / "out"
RES = OUT / "tune.json"
CACHE = Path(os.environ.get("TUNE_CACHE", "/tmp/claude-1000/s/045981335435/scratchpad/tune_cache"))
FOLDS = ("V8", "E16", "V")
BASE = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", device="cuda", eta=0.03, max_depth=7,
            min_child_weight=40, subsample=0.8, colsample_bytree=0.4, reg_lambda=30.0, gamma=0.0, max_bin=256, nthread=3)
BASE_ROUNDS = 300
MAXR = 800
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def save(key, val):
    res = json.loads(RES.read_text()) if RES.exists() else {}
    res[key] = val
    RES.write_text(json.dumps(res, ensure_ascii=False, indent=1))


HELD = False


def gpu_slot():
    """Слот карты на весь шаг: в очереди пять-шесть чужих прогонов, брать слот на каждое обучение слишком долго.
    Вложенный вызов слот повторно не берёт; обучение всё равно идёт по одному за раз."""
    import contextlib
    import harness
    global HELD
    if HELD:
        return contextlib.nullcontext()

    @contextlib.contextmanager
    def cm():
        global HELD
        with harness.gpu_slot():
            HELD = True
            try:
                yield
            finally:
                HELD = False
    return cm()


# ----------------------------------------------------------------- матрицы
def build_mats():
    import pyarrow as pa
    pa.set_cpu_count(3)
    import harness
    CACHE.mkdir(parents=True, exist_ok=True)
    D = harness.data()
    t = D.a.t.values
    for fold in FOLDS:
        Xtr, ytr, rid_tr, Xte, yte, rid_te = harness.matrices(D, fold)
        Xtr.astype("float32").assign(y=ytr, t=t[rid_tr]).to_parquet(CACHE / f"{fold}_train.parquet", index=False)
        Xte.astype("float32").assign(y=yte).to_parquet(CACHE / f"{fold}_eval.parquet", index=False)
        log(fold, "train", Xtr.shape, "eval", Xte.shape, "минуты обучения", int(t[rid_tr].min()), int(t[rid_tr].max()))


def load(fold):
    tr = pd.read_parquet(CACHE / f"{fold}_train.parquet")
    ev = pd.read_parquet(CACHE / f"{fold}_eval.parquet")
    feats = [c for c in tr.columns if c not in ("y", "t")]
    return dict(Xtr=tr[feats], ytr=tr.y.values, ttr=tr.t.values, Xte=ev[feats], yte=ev.y.values)


# ----------------------------------------------------------------- XGBoost
def fit(M, params, rounds, seed, weight=None, every=100):
    """Обучить фиксированное число деревьев; AUC на проверке по числу деревьев (метки только для замера)."""
    import xgboost as xgb
    p = dict(BASE, **params, seed=seed)
    with gpu_slot():
        dtr = xgb.QuantileDMatrix(M["Xtr"], M["ytr"], weight=weight, max_bin=p["max_bin"])
        dte = xgb.QuantileDMatrix(M["Xte"], ref=dtr, max_bin=p["max_bin"])
        m = xgb.train(p, dtr, num_boost_round=rounds)
        curve = {k: float(roc_auc_score(M["yte"], m.predict(dte, iteration_range=(0, k))))
                 for k in range(every, rounds + 1, every)}
        del dtr, dte, m
    return curve


def sample(rng):
    return dict(max_depth=int(rng.integers(4, 10)),
                min_child_weight=float(round(np.exp(rng.uniform(np.log(20), np.log(300))), 1)),
                eta=float(round(np.exp(rng.uniform(np.log(0.02), np.log(0.06))), 4)),
                subsample=float(round(rng.uniform(0.6, 0.9), 2)),
                colsample_bytree=float(round(rng.uniform(0.2, 0.6), 2)),
                reg_lambda=float(round(np.exp(rng.uniform(np.log(5), np.log(100))), 1)),
                gamma=float(round(rng.uniform(0.0, 2.0), 2)),
                max_bin=int(rng.choice([64, 96, 128, 192, 256])))


def run_xgb(n_cfg=int(os.environ.get("TUNE_NCFG", 25))):
    M = {f: load(f) for f in ("V8", "E16")}
    rng = np.random.default_rng(2026)
    cfgs = [dict(BASE_ROUNDS_FIXED=True)] + [sample(rng) for _ in range(n_cfg)]
    search = {}
    for i, c in enumerate(cfgs):
        name = "base" if i == 0 else f"c{i:02d}"
        params = {} if i == 0 else c
        t = time.time()
        curves = {f: fit(M[f], params, MAXR, 0) for f in ("V8", "E16")}
        mean = {k: (curves["V8"][k] + curves["E16"][k]) / 2 for k in curves["V8"]}
        best = BASE_ROUNDS if i == 0 else max(range(200, MAXR + 1, 100), key=lambda k: mean[k])
        search[name] = dict(params=params, rounds=best, mean=round(mean[best], 5), V8=round(curves["V8"][best], 5),
                            E16=round(curves["E16"][best], 5),
                            curve={f: {k: round(v, 5) for k, v in curves[f].items()} for f in curves},
                            sec=round(time.time() - t, 1))
        log(name, params, "деревьев", best, "V8", search[name]["V8"], "E16", search[name]["E16"],
            "среднее", search[name]["mean"], f"{search[name]['sec']}s")
        save("xgb_search", search)
    top = sorted([k for k in search if k != "base"], key=lambda k: -search[k]["mean"])[:3]
    log("три лучшие", top)
    confirm(top, search)     # база на сидах 0 и 1 уже есть в out/harness_g2.json («база»)


def confirm(names, search):
    out = json.loads(RES.read_text()).get("xgb_confirm", {}) if RES.exists() else {}
    for fold in FOLDS:
        M = load(fold)
        for name in names:
            s = search[name]
            curves = [fit(M, s["params"], s["rounds"], seed, every=s["rounds"]) for seed in (0, 1)]
            aucs = [round(c[s["rounds"]], 5) for c in curves]
            out.setdefault(name, dict(params=s["params"], rounds=s["rounds"]))[fold] = dict(
                mean=round(float(np.mean(aucs)), 5), by_seed=aucs)
            log("подтверждение", name, fold, aucs, "среднее", out[name][fold]["mean"])
            save("xgb_confirm", out)
        del M


def run_fast():
    """Сжатый план под бюджет по часам (карту делят 5-6 чужих прогонов): поиск до TUNE_SEARCH_END, затем две лучшие
    конфигурации на сидах 0 и 1 (сид 0 на V8 и E16 берётся из поиска) и V, затем веса последнего блока x2 и x3."""
    search_end, conf_end, w_end = (float(os.environ[k]) for k in ("TUNE_SEARCH_END", "TUNE_CONF_END", "TUNE_W_END"))
    global MAXR
    MAXR = int(os.environ.get("TUNE_MAXR", 600))
    M = {f: load(f) for f in FOLDS}
    rng = np.random.default_rng(2026)
    search = {}
    for i in range(1, 31):
        c = sample(rng)
        if time.time() > search_end:
            break
        t = time.time()
        curves = {f: fit(M[f], c, MAXR, 0) for f in ("V8", "E16")}
        mean = {k: (curves["V8"][k] + curves["E16"][k]) / 2 for k in curves["V8"]}
        best = max(range(200, MAXR + 1, 100), key=lambda k: mean[k])
        name = f"c{i:02d}"
        search[name] = dict(params=c, rounds=best, mean=round(mean[best], 5), V8=round(curves["V8"][best], 5),
                            E16=round(curves["E16"][best], 5),
                            curve={f: {k: round(v, 5) for k, v in curves[f].items()} for f in curves},
                            sec=round(time.time() - t, 1))
        log(name, c, "деревьев", best, "V8", search[name]["V8"], "E16", search[name]["E16"], "среднее",
            search[name]["mean"], f"{search[name]['sec']}s")
        save("xgb_search", search)
    top = sorted(search, key=lambda k: -search[k]["mean"])[:2]
    log("две лучшие", top)
    conf = {}
    for name in top:
        s_ = search[name]
        conf[name] = dict(params=s_["params"], rounds=s_["rounds"])
        for fold in FOLDS:
            if time.time() > conf_end:
                break
            aucs = [s_[fold]] if fold in ("V8", "E16") else []
            for seed in ((1,) if fold in ("V8", "E16") else (0, 1)):
                aucs.append(round(fit(M[fold], s_["params"], s_["rounds"], seed, every=s_["rounds"])[s_["rounds"]], 5))
            conf[name][fold] = dict(mean=round(float(np.mean(aucs)), 5), by_seed=aucs)
            log("подтверждение", name, fold, aucs, "среднее", conf[name][fold]["mean"])
            save("xgb_confirm", conf)
    best = max(conf, key=lambda k: np.mean([conf[k][f]["mean"] for f in ("V8", "E16") if f in conf[k]]))
    params, rounds = conf[best]["params"], conf[best]["rounds"]
    out = dict(config=best, params=params, rounds=rounds,
               note="все обучающие строки g2 из 20.10 (1440-2880); вечер 20.10 = последний блок 2400-2880; "
                    "у E16 обучение до 2400, тяжёлый блок = 1920-2400")
    for mult in (2.0, 3.0):
        for fold in ("V8", "E16"):
            if time.time() > w_end:
                break
            lo = int(M[fold]["ttr"].max()) // 480 * 480
            w = np.where(M[fold]["ttr"] >= lo, mult, 1.0).astype("float32")
            aucs = [round(fit(M[fold], params, rounds, seed, weight=w, every=rounds)[rounds], 5) for seed in (0, 1)]
            out[f"последний блок x{mult:g}/{fold}"] = dict(mean=round(float(np.mean(aucs)), 5), by_seed=aucs,
                                                         heavy_from=lo, n_heavy=int((M[fold]["ttr"] >= lo).sum()),
                                                         no_weight=conf[best].get(fold))
            log("веса", mult, fold, aucs, "среднее", out[f"последний блок x{mult:g}/{fold}"]["mean"],
                "без весов", conf[best].get(fold))
            save("weights", out)


def run_wbase():
    """Веса последнего блока на базовой конфигурации (в сжатом поиске ни одна случайная её не обогнала)."""
    w_end = float(os.environ["TUNE_W_END"])
    ref = json.loads((OUT / "harness_g2.json").read_text())["база"]
    out = dict(config="base", params={}, rounds=BASE_ROUNDS,
               note="все обучающие строки g2 из 20.10 (1440-2880); вечер 20.10 = последний блок 2400-2880; "
                    "у E16 обучение до 2400, тяжёлый блок = 1920-2400; без весов = harness_g2.json «база», сиды 0 и 1")
    for mult in (2.0, 3.0):
        for fold in ("V8", "E16"):
            if time.time() > w_end:
                break
            M = load(fold)
            lo = int(M["ttr"].max()) // 480 * 480
            w = np.where(M["ttr"] >= lo, mult, 1.0).astype("float32")
            aucs = [round(fit(M, {}, BASE_ROUNDS, seed, weight=w, every=BASE_ROUNDS)[BASE_ROUNDS], 5) for seed in (0, 1)]
            nw = ref[fold]["by_seed_300"]
            out[f"последний блок x{mult:g}/{fold}"] = dict(mean=round(float(np.mean(aucs)), 5), by_seed=aucs, heavy_from=lo,
                                                         n_heavy=int((M["ttr"] >= lo).sum()), n_train=int(len(w)),
                                                         no_weight=dict(mean=round(float(np.mean(nw)), 5), by_seed=nw))
            log("веса", mult, fold, aucs, "среднее", out[f"последний блок x{mult:g}/{fold}"]["mean"], "без весов", nw)
            save("weights", out)


# ----------------------------------------------------------------- веса строк
def run_weights():
    res = json.loads(RES.read_text())
    conf = res["xgb_confirm"]
    best = max([k for k in conf if k != "base"], key=lambda k: (conf[k]["V8"]["mean"] + conf[k]["E16"]["mean"]) / 2)
    params, rounds = conf[best]["params"], conf[best]["rounds"]
    log("лучшая конфигурация", best, params, rounds)
    # все обучающие строки g2 лежат в 20.10 (1440–2880); вечер 20.10 (2400–2880) совпадает с последним блоком.
    # У E16 обучение только до 2400: «последний блок» для него — последний обучающий блок фолда (1920–2400).
    schemes = {"нет": None, "последний блок=вечер x1.5": ("last", 1.5), "последний блок=вечер x2": ("last", 2.0),
               "последний блок x3": ("last", 3.0), "весь 20.10 x1.5": ("all", 1.5)}
    out = dict(config=best, params=params, rounds=rounds)
    for fold in FOLDS:
        M = load(fold)
        lo = int(M["ttr"].max()) // 480 * 480
        for name, sc in schemes.items():
            if sc is None:
                w = None
            elif sc[0] == "last":
                w = np.where(M["ttr"] >= lo, sc[1], 1.0).astype("float32")
            else:
                w = np.full(len(M["ytr"]), sc[1], dtype="float32")
            curves = [fit(M, params, rounds, seed, weight=w, every=rounds) for seed in (0, 1)]
            aucs = [round(c[rounds], 5) for c in curves]
            out.setdefault(name, {})[fold] = dict(mean=round(float(np.mean(aucs)), 5), by_seed=aucs,
                                                  heavy_from=lo if sc and sc[0] == "last" else None,
                                                  n_heavy=int((M["ttr"] >= lo).sum()) if sc and sc[0] == "last" else None)
            log("веса", name, fold, aucs, "среднее", out[name][fold]["mean"])
            save("weights", out)
        del M


# ----------------------------------------------------------------- сеть
def run_nn():
    import importlib.util
    import torch
    spec = importlib.util.spec_from_file_location("geo_nn", HERE / "nn.py")
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    torch.set_num_threads(3)
    d4 = G.VARIANTS["d4"]
    V = {"d4": d4, "a4 (без cross)": G.VARIANTS["a4"]}
    V.update({f"d4 w{w}": dict(d4, width=w) for w in (128, 384)})
    V.update({f"d{e}": dict(d4, epochs=e) for e in (2, 3, 5, 6)})
    V.update({f"d4 drop{d}": dict(d4, drop=d) for d in (0.2, 0.3)})
    V.update({f"d4 lr{lr:g}": dict(d4, lr=lr) for lr in (1e-3, 3e-3)})
    extra = os.environ.get("TUNE_NN_EXTRA")        # второй круг: json {имя: правки к d4}
    if extra:
        V = {"d4": d4, **{k: dict(d4, **v) for k, v in json.loads(extra).items()}}
    res = json.loads(RES.read_text()).get("nn", {}) if RES.exists() else {}
    for fold in ("V8", "V"):
        D = G.load("s2", fold)
        for name, cfg in V.items():
            if f"{name}/{fold}" in res:
                continue
            ps, last, sec = [], [], []
            for s in G.SEEDS:
                t = time.time()
                with gpu_slot():
                    p, curve = G.train(D, cfg, s)
                ps.append(p)
                last.append(curve[-1])
                sec.append(round(time.time() - t, 1))
            avg = round(float(roc_auc_score(D["y_ev"], np.mean(ps, 0))), 5)
            res[f"{name}/{fold}"] = dict(cfg={k: v for k, v in cfg.items()}, by_seed=last,
                                         one_seed_mean=round(float(np.mean(last)), 5), seeds_avg=avg, sec=sec)
            log("сеть", name, fold, "по сидам", last, "среднее одного", res[f"{name}/{fold}"]["one_seed_mean"],
                "AUC среднего 3 сидов", avg, sec)
            save("nn", res)
        del D
        torch.cuda.empty_cache()


if __name__ == "__main__":
    step = sys.argv[1]
    fn = {"mats": build_mats, "fast": run_fast, "wbase": run_wbase, "xgb": run_xgb, "weights": run_weights, "nn": run_nn}[step]
    if step == "mats":
        fn()
    else:
        with gpu_slot():
            log("слот карты получен")
            fn()
