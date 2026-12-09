"""Строгий конвейер одной командой: кеш стенда -> [признаки команды] -> матрицы -> четыре модели -> смесь и файл прогноза
-> проверки правил.

Запуск из корня репозитория:
    python -m src.strict.pipeline --config config/strict.yaml                  # всё, готовые этапы переиспользуются
    python -m src.strict.pipeline --config config/strict.yaml --smoke          # малые модели, проход за минуты
    python -m src.strict.pipeline --config config/strict.yaml --stage lgb,blend    # только эти этапы (и недостающее до них)
    python -m src.strict.pipeline --config config/strict.yaml --force lgb      # пересчитать этап, даже если он готов
    python -m src.strict.pipeline --config config/strict.yaml --predict        # без обучения: прогноз из сохранённых моделей
    python -m src.strict.pipeline --config config/strict.yaml --predict --models models/<папка>   # то же по моделям из репозитория
    python -m src.strict.pipeline --config config/experiments/lgb_leaves127.yaml   # эксперимент поверх strict.yaml

Этапы: cache, team, matrices, lgb, xgb, nn, cat (models — все четыре), blend, audit.
Переиспользование: результат этапа лежит в paths.stages/<этап>/<ключ>, ключ — хеш настроек, от которых этап зависит,
и ключа (с моментом расчёта) этапа выше. Поменяли параметры LightGBM — новый ключ только у lgb, остальное берётся
готовым, смесь считается всегда (секунды). Поменяли семейства — новый ключ у матриц и всего ниже. --force <этап>
пересчитывает этап на месте; этапы ниже получают новый ключ и тоже пересчитываются.
Обученные модели лежат в paths.stages/<модель>/<ключ>/models; --predict пересчитывает по ним прогнозы и смесь.
С ключом --models модели берутся из папки репозитория (файлы <модель>_seed<сид>.<расширение>), обучение не нужно.
Модели на карте (xgb, nn) идут отдельным процессом параллельно с lgb и cat на процессоре; lgb и cat — друг за другом.
Каждый завершённый прогон со смесью дописывает строки в results/pipeline_runs.csv и пересобирает results/experiments.csv.
"""
import argparse
import copy
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
STAGES = ["cache", "team", "matrices", "lgb", "xgb", "nn", "cat", "blend", "audit"]
GPU = ("xgb", "nn")
CPU = ("lgb", "cat")
MODELS = GPU + CPU
RUNS = ROOT / "results" / "pipeline_runs.csv"     # строки прогонов конвейера; build_registry.py дописывает их в реестр


# ----------------------------------------------------------------- конфиг
def merge(base, over):
    """Наложить over на base: словари сливаются по ключам, остальное (и списки) заменяется."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def read_yaml(path):
    """YAML с наследованием: ключ base — путь к базовому конфигу относительно этого файла."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    if "base" in cfg:
        cfg = merge(read_yaml(path.parent / cfg.pop("base")), cfg)
    return cfg


def load_config(path, smoke=False, sets=()):
    path = Path(path)
    cfg = read_yaml(path)
    for s in sets:                                   # --set a.b.c=значение (значение читается как YAML)
        key, _, val = s.partition("=")
        d = cfg
        *head, last = key.split(".")
        for k in head:
            d = d.setdefault(k, {})
        d[last] = yaml.safe_load(val)
    if smoke:
        sm = copy.deepcopy(cfg["smoke"])
        keep = sm.pop("train_blocks_last", None)
        cfg = merge(cfg, sm)
        if keep:
            cfg["train_blocks"] = cfg["train_blocks"][-keep:]
    paths = cfg["paths"]
    paths.setdefault("results", f"results/strict_{cfg['tag']}.json")
    paths.setdefault("submission", f"results/submission_strict_{cfg['tag']}.csv")
    for k, v in paths.items():                       # относительные пути — от корня репозитория
        if v is not None and not Path(v).is_absolute():
            paths[k] = str(ROOT / v)
    try:
        cfg["_config"] = str(path.resolve().relative_to(ROOT))
    except ValueError:
        cfg["_config"] = str(path)
    return cfg


def configure(cfg):
    """Выставить пути и потоки в модулях (раньше это делали переменные GEO_*)."""
    from . import feats8, geo, run
    geo.CACHE = Path(cfg["paths"]["cache"])
    geo.OUT = Path(cfg["paths"]["feats"]) / geo.FEATS_VERSION   # кеш признаков отдельный для каждой версии логики
    geo.OUT.mkdir(parents=True, exist_ok=True)
    run.LGB["num_threads"] = cfg["threads"]
    feats8.PARAMS["num_threads"] = cfg["threads"]


def blend_weights(cfg):
    """Состав смеси из конфига: список моделей (веса равные) или словарь {модель: вес}; вес 0 — модель не входит."""
    b = cfg["blend"]
    return {m: float(v) for m, v in b.items() if v} if isinstance(b, dict) else {m: 1.0 for m in b}


# ----------------------------------------------------------------- ключи этапов
def digest(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()[:12]


def file_digest(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def team_dir(cfg):
    """Папка со strict_features.parquet и .json или None, если семейства TM нет."""
    if "TM" not in cfg["families"]:
        return None
    mode = cfg["team"]["mode"]
    if mode == "table":
        return Path(cfg["paths"]["team"])
    if mode == "build":
        return Path(cfg["paths"]["team_ws"]) / "strict_compare"
    raise ValueError(f"team.mode: table или build, а не {mode}")


def matrices_inputs(cfg):
    from . import geo
    src = team_dir(cfg)
    team = None if src is None else {"table": file_digest(src / "strict_features.parquet"),
                                     "inputs": file_digest(ROOT / "src/strict/team/inputs_strict.csv")}
    return {"feats_version": geo.FEATS_VERSION, "families": cfg["families"], "train_blocks": cfg["train_blocks"],
            "windows": cfg["windows"], "drop": cfg["drop"], "team": team,
            "cache": file_digest(Path(cfg["paths"]["cache"]) / "meta.json")}


class Stages:
    """Готовые этапы: paths.stages/<этап>/<ключ>/stage.json пишется последним, после всех файлов этапа."""

    def __init__(self, cfg, force):
        self.root = Path(cfg["paths"]["stages"])
        self.force = set(force)

    def dir(self, kind, key):
        d = self.root / kind / key
        d.mkdir(parents=True, exist_ok=True)
        return d

    def done(self, kind, key):
        p = self.root / kind / key / "stage.json"
        return json.loads(p.read_text()) if p.exists() and kind not in self.force else None

    def finish(self, kind, key, inputs, sec):
        rec = {"stage": kind, "key": key, "run_id": datetime.now().isoformat(timespec="seconds"), "sec": round(sec, 1),
               "inputs": inputs}
        (self.root / kind / key / "stage.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1, default=str))
        return rec


def model_key(cfg, m, mrec):
    inputs = {"matrices": mrec["key"], "matrices_run": mrec["run_id"], "spec": cfg["models"][m],
              "threads": cfg["threads"] if m in CPU else None}
    return digest(inputs), inputs


def audit_key(cfg, mrec):
    inputs = {"matrices": mrec["key"], "matrices_run": mrec["run_id"], "audit": cfg["audit"]}
    return digest(inputs), inputs


# ----------------------------------------------------------------- этапы
def stage_cache(cfg):
    cache = Path(cfg["paths"]["cache"])
    if (cache / "meta.json").exists() and "cache" not in FORCE:
        print("кеш стенда есть:", cache, flush=True)
        return
    subprocess.run([sys.executable, "-m", "src.strict.build_cache", cfg["paths"]["raw"], str(cache)], cwd=ROOT, check=True)


def stage_team(cfg):
    """Режим build: таблица признаков команды их кодом (src/strict/team/team_chain.sh, около 5 минут)."""
    if "TM" not in cfg["families"] or cfg["team"]["mode"] != "build":
        print("этап team не нужен: режим", cfg["team"]["mode"], flush=True)
        return
    out = team_dir(cfg)
    if (out / "strict_features.parquet").exists() and (out / "strict_features.json").exists() and "team" not in FORCE:
        print("таблица признаков команды есть:", out, flush=True)
        return
    ws = Path(cfg["paths"]["team_ws"])
    lock = cfg["team"].get("cpu_lock") or str(ws.parent / "team_logs" / "inner.lock")
    Path(lock).parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CPU_LOCK=lock, TEAM_RESEARCH=str(ROOT), PY=sys.executable)
    subprocess.run(["bash", str(ROOT / "src/strict/team/team_chain.sh"), str(ws), cfg["paths"]["raw"]], env=env, check=True)


def read_runs():
    if not RUNS.exists():
        return []
    return list(csv.DictReader(RUNS.open(encoding="utf-8")))


def register(cfg, res, mrec, model_recs, audit_ok):
    """Строки прогона в results/pipeline_runs.csv (колонки experiments.csv), повтор того же варианта заменяется;
    затем пересборка results/experiments.csv скриптом results/build_registry.py."""
    sys.path.insert(0, str(ROOT / "results"))
    cols = ["id", "epoch", "group", "hypothesis", "variant", "model", "seeds", "seed_agg", "trees", "window", "n",
            "train_rows", "n_cols", "metric", "auc", "base_auc", "delta", "decision", "rules", "script", "source", "note"]
    names = {"nn": "Нейросеть", "xgb": "XGBoost", "lgb": "LightGBM", "cat": "CatBoost", "blend": "Среднее рангов моделей"}
    old = read_runs()
    variant = cfg["tag"]
    base = {(r["variant"], r["model"], r["window"]): r["auc"] for r in old}
    rel = lambda p: str(Path(p).resolve().relative_to(ROOT)) if Path(p).resolve().is_relative_to(ROOT) else str(p)
    sizes = res["matrices"]
    new = []
    for w in [w for w in cfg["windows"] if w != "TEST"]:
        for m in list(blend_weights(cfg)) + ["blend"]:
            spec = cfg["models"].get(m, {})
            auc = res["blend"][w][m]
            b = base.get((cfg.get("compare_to") or "", names[m], w), "")
            new.append({
                "id": "", "epoch": "строгая", "group": cfg.get("group", "Конвейер src/strict"),
                "hypothesis": cfg.get("hypothesis", ""), "variant": variant, "model": names[m],
                "seeds": len(spec["seeds"]) if m != "blend" else "", "seed_agg": "AUC среднего прогноза",
                "trees": (spec.get("params", {}).get("epochs", "") if m == "nn" else spec.get("rounds", "")) if m != "blend" else "",
                "window": w, "n": res["blend"][w]["n"], "train_rows": sizes["train"][0], "n_cols": sizes["train"][1],
                "metric": "AUC клика", "auc": f"{auc:.5f}", "base_auc": b, "delta": f"{round(auc, 5) - float(b):.5f}".replace("-0.00000", "0.00000") if b else "",
                "decision": cfg.get("decision", "справочно"),
                "rules": (f"да (src/strict/audit.py: {', '.join(cfg['audit']['checks'])})" if audit_ok
                          else "не проверено или не пройдено (этап audit)"),
                "script": f"src/strict/pipeline.py --config {cfg['_config']}",
                "source": f"{rel(cfg['paths']['results'])} [blend/{w}/{m}]",
                "note": f"матрицы {mrec['key']}" + (f", {m} {model_recs[m]['key']}" if m in model_recs else "")
                        + (f"; веса {res['blend']['weights']}" if m == "blend" and len(set(res['blend']['weights'].values())) > 1 else "")
                        + (f"; база — вариант {cfg['compare_to']}" if b else "")})
    keep = [r for r in old if r["variant"] != variant]
    with RUNS.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        wr.writeheader()
        wr.writerows(keep + new)
    r = subprocess.run([sys.executable, str(ROOT / "results" / "build_registry.py")], cwd=ROOT, capture_output=True, text=True)
    print("реестр:", (r.stdout or r.stderr).strip().splitlines()[-1:] if (r.stdout or r.stderr) else "", flush=True)
    return len(new)


FORCE = set()


def main():
    global FORCE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", default="all", help="all или этапы через запятую: " + ",".join(STAGES) + ",models")
    ap.add_argument("--force", default="", help="этапы через запятую, которые пересчитать, даже если готовы (all — все)")
    ap.add_argument("--smoke", action="store_true", help="малые модели и один обучающий блок (раздел smoke конфига)")
    ap.add_argument("--set", action="append", default=[], help="переопределить ключ: --set models.lgb.rounds=100")
    ap.add_argument("--predict", action="store_true", help="не обучать: прогнозы из сохранённых моделей готовых этапов")
    ap.add_argument("--models", default=None, help="вместе с --predict: папка с готовыми моделями из репозитория "
                    "(models/final); этапы моделей ставятся из неё без обучения")
    args = ap.parse_args()
    cfg = load_config(args.config, args.smoke, args.set)
    # all и models — только модели, входящие в смесь; модель вне смеси учится, если назвать её в --stage явно
    in_blend = [m for m in MODELS if m in blend_weights(cfg)]
    expand = lambda s: [x for y in s.split(",") if y for x in (
        in_blend if y == "models" else [t for t in STAGES if t not in MODELS or t in in_blend] if y == "all" else [y])]
    stages, FORCE = expand(args.stage), set(expand(args.force))
    bad = [s for s in stages + list(FORCE) if s not in STAGES]
    assert not bad, f"неизвестные этапы {bad}"
    configure(cfg)
    from . import geo
    st = Stages(cfg, FORCE)
    print("конфиг", cfg["_config"], "| тег", cfg["tag"], "| smoke" if args.smoke else "", "| этапы", stages,
          "| пересчитать", sorted(FORCE) or "-", flush=True)
    timing, skipped = {}, []

    def timed(name, fn, *a):
        t0 = time.time()
        r = fn(*a)
        timing[name] = round(time.time() - t0, 1)
        geo.log(f"этап {name}: {timing[name]} с")
        return r

    if "cache" in stages:
        timed("cache", stage_cache, cfg)
    if "team" in stages:
        timed("team", stage_team, cfg)
    downstream = [s for s in stages if s in ("matrices", "blend", "audit") + MODELS]
    if not downstream:
        return
    # матрицы
    minputs = matrices_inputs(cfg)
    mkey = digest(minputs)
    mdir = st.dir("matrices", mkey)
    mrec = st.done("matrices", mkey)
    if mrec is None:
        from . import matrices
        t0 = time.time()
        timed("matrices", matrices.build, cfg, mdir)
        mrec = st.finish("matrices", mkey, minputs, time.time() - t0)
    else:
        skipped.append(f"matrices {mkey}")
    # модели: запрошенные и недостающие для смеси
    bw = blend_weights(cfg)
    need = [m for m in MODELS if m in stages or ("blend" in stages and m in bw)]
    keys = {m: model_key(cfg, m, mrec) for m in need}
    recs = {m: st.done(m, keys[m][0]) for m in need}
    todo = [m for m in need if recs[m] is None]
    skipped += [f"{m} {keys[m][0]}" for m in need if recs[m] is not None]
    assert not (args.models and not args.predict), "--models работает только вместе с --predict"
    if args.predict and args.models:                # готовые модели из репозитория: обучение не нужно
        from . import models as M
        src = Path(args.models) if Path(args.models).is_absolute() else ROOT / args.models
        for m in need:
            t0 = time.time()
            timed(f"models_{m}", M.install_models, m, cfg, mdir, st.dir(m, keys[m][0]), src)
            recs[m] = st.finish(m, keys[m][0], keys[m][1], time.time() - t0)
        todo = []
    elif args.predict:
        assert not todo, f"этапы {todo} не обучены: сначала прогон без --predict или с --models"
        from . import models as M
        for m in need:
            timed(f"predict_{m}", M.repredict, m, cfg, mdir, st.root / m / keys[m][0])
    gpu_proc = None
    gpu_todo = [m for m in GPU if m in todo]
    if gpu_todo and any(m in todo for m in CPU):    # карта параллельно с процессором, отдельным процессом
        log = st.root / "logs" / f"gpu_{cfg['tag']}_{datetime.now():%H%M%S}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "src.strict.pipeline", "--config", args.config, "--stage", ",".join(gpu_todo)]
        cmd += (["--smoke"] if args.smoke else []) + [x for s in args.set for x in ("--set", s)]
        cmd += ["--force", ",".join(m for m in gpu_todo if m in FORCE)] if any(m in FORCE for m in gpu_todo) else []
        print("модели на карте отдельным процессом:", gpu_todo, "лог", log, flush=True)
        gpu_proc = subprocess.Popen(cmd, cwd=ROOT, stdout=open(log, "w"), stderr=subprocess.STDOUT)
        todo = [m for m in todo if m not in GPU]
    if todo:
        from . import models as M
        for m in [m for m in CPU if m in todo] + [m for m in GPU if m in todo]:
            t0 = time.time()
            timed(m, M.run_model, m, cfg, mdir, st.dir(m, keys[m][0]))
            recs[m] = st.finish(m, keys[m][0], keys[m][1], time.time() - t0)
    if gpu_proc is not None:
        t0 = time.time()
        rc = gpu_proc.wait()
        geo.log(f"процесс моделей на карте завершён, код {rc}, ждали {time.time() - t0:.0f} с")
        assert rc == 0, "модели на карте упали, см. лог выше"
        recs.update({m: st.done(m, keys[m][0]) if m not in FORCE else
                     json.loads((st.root / m / keys[m][0] / "stage.json").read_text()) for m in gpu_todo})
    # проверки правил
    audit_res = None
    akey, ainputs = audit_key(cfg, mrec)
    if "audit" in stages:
        arec = st.done("audit", akey)
        if arec is None:
            from . import audit
            t0 = time.time()
            audit_res = timed("audit", audit.run_audit, cfg, mdir)
            (st.dir("audit", akey) / "result.json").write_text(json.dumps(audit_res, ensure_ascii=False, indent=1, default=str))
            st.finish("audit", akey, ainputs, time.time() - t0)
        else:
            skipped.append(f"audit {akey}")
    if audit_res is None and (st.root / "audit" / akey / "stage.json").exists():
        audit_res = json.loads((st.root / "audit" / akey / "result.json").read_text())
    # смесь, итог прогона, реестр
    res_path = Path(cfg["paths"]["results"])
    res = json.loads(res_path.read_text()) if res_path.exists() else {}
    res.update(tag=cfg["tag"], config=cfg["_config"], families=cfg["families"], train_blocks=cfg["train_blocks"],
               windows=cfg["windows"], matrices=json.loads((mdir / "matrices.json").read_text()),
               stages={"matrices": mkey, **{m: keys[m][0] for m in need}, **({"audit": akey} if audit_res else {})},
               models={m: json.loads((st.root / m / keys[m][0] / "auc.json").read_text()) for m in need},
               skipped=skipped, timing=timing)
    if audit_res is not None:
        res["audit"] = audit_res
    if "blend" in stages:
        from . import blend
        dirs = {m: st.root / m / keys[m][0] for m in bw}
        res["blend"] = timed("blend", blend.blend, dirs, list(cfg["windows"]), cfg["paths"]["raw"], cfg["paths"]["submission"],
                              bw if isinstance(cfg["blend"], dict) else None)
        res["timing"] = timing
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    if "blend" in stages and cfg.get("register", True):
        ok = bool(audit_res) and all(v.get("ok", False) for k, v in audit_res.items() if isinstance(v, dict) and "ok" in v)
        n = register(cfg, res, mrec, {m: recs[m] for m in bw}, ok)
        print(f"в results/pipeline_runs.csv строк варианта {cfg['tag']}: {n}", flush=True)
    print("готово:", res_path, "| пропущены готовые этапы:", skipped or "-", "| время", json.dumps(timing), flush=True)


if __name__ == "__main__":
    main()
