"""Строгий конвейер одной командой: кеш стенда -> признаки и матрицы -> четыре модели -> смесь и файл прогноза -> проверки правил.

Запуск из корня репозитория:
    python -m src.strict.pipeline --config config/strict.yaml                  # всё
    python -m src.strict.pipeline --config config/strict.yaml --smoke          # малые модели, проход за минуты
    python -m src.strict.pipeline --config config/strict.yaml --stage matrices # один этап (или список через запятую)
    python -m src.strict.pipeline --config config/strict.yaml --set models.lgb.seeds=[0] --set paths.team=null

Этапы: cache, matrices, lgb, xgb, nn, cat (или models — все четыре), blend, audit. all = все по порядку.
При запуске models модели на карте (xgb, nn) идут отдельным процессом параллельно с lgb и cat на процессоре;
lgb и cat идут друг за другом.
Все настройки — в YAML (config/strict.yaml); маленький YAML может наследовать другой ключом base.
"""
import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
STAGES = ["cache", "matrices", "lgb", "xgb", "nn", "cat", "blend", "audit"]
GPU = ("xgb", "nn")
CPU = ("lgb", "cat")


def merge(base, over):
    """Наложить over на base: словари сливаются по ключам, остальное (и списки) заменяется."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_config(path, smoke=False, sets=()):
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    if "base" in cfg:
        base = load_config(path.parent / cfg.pop("base"))
        base.pop("_smoke_applied", None)
        cfg = merge(base, cfg)
    for s in sets:                                   # --set a.b.c=значение (значение читается как YAML)
        key, _, val = s.partition("=")
        d = cfg
        *head, last = key.split(".")
        for k in head:
            d = d.setdefault(k, {})
        d[last] = yaml.safe_load(val)
    if smoke and not cfg.get("_smoke_applied"):
        sm = copy.deepcopy(cfg["smoke"])
        keep = sm.pop("train_blocks_last", None)
        cfg = merge(cfg, sm)
        if keep:
            cfg["train_blocks"] = cfg["train_blocks"][-keep:]
        cfg["_smoke_applied"] = True
    for k, v in cfg["paths"].items():                # относительные пути — от корня репозитория
        if v is not None and not Path(v).is_absolute():
            cfg["paths"][k] = str(ROOT / v)
    return cfg


def configure(cfg):
    """Выставить пути и потоки в модулях (раньше это делали переменные GEO_*)."""
    from . import feats8, geo, run
    geo.CACHE = Path(cfg["paths"]["cache"])
    geo.OUT = Path(cfg["paths"]["feats"])
    geo.OUT.mkdir(parents=True, exist_ok=True)
    run.LGB["num_threads"] = cfg["threads"]
    feats8.PARAMS["num_threads"] = cfg["threads"]
    work = Path(cfg["paths"]["work"])
    work.mkdir(parents=True, exist_ok=True)
    return work


def stage_cache(cfg):
    cache = Path(cfg["paths"]["cache"])
    if (cache / "meta.json").exists():
        print("кеш стенда есть:", cache, flush=True)
        return
    subprocess.run([sys.executable, "-m", "src.strict.build_cache", cfg["paths"]["raw"], str(cache)], cwd=ROOT, check=True)


def update_results(cfg, **parts):
    path = Path(cfg["paths"]["results"])
    path.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(path.read_text()) if path.exists() else {}
    res.update(parts)
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", default="all", help="all или этапы через запятую: " + ",".join(STAGES) + ",models")
    ap.add_argument("--smoke", action="store_true", help="малые модели и один обучающий блок (раздел smoke конфига)")
    ap.add_argument("--set", action="append", default=[], help="переопределить ключ: --set models.lgb.rounds=100")
    args = ap.parse_args()
    cfg = load_config(args.config, args.smoke, args.set)
    stages = STAGES if args.stage == "all" else [s for x in args.stage.split(",") for s in (list(GPU + CPU) if x == "models" else [x])]
    bad = [s for s in stages if s not in STAGES]
    assert not bad, f"неизвестные этапы {bad}"
    stages = [s for s in STAGES if s in stages]      # порядок этапов фиксирован
    work = configure(cfg)
    from . import geo
    print("конфиг", args.config, "| smoke" if args.smoke else "", "| этапы", stages, "| work", work, flush=True)
    timing = {}

    def timed(name, fn, *a):
        t0 = time.time()
        r = fn(*a)
        timing[name] = round(time.time() - t0, 1)
        geo.log(f"этап {name}: {timing[name]} с")
        return r

    if "cache" in stages:
        timed("cache", stage_cache, cfg)
    if "matrices" in stages:
        from . import matrices
        sizes = timed("matrices", matrices.build, cfg, work)
        update_results(cfg, tag=cfg["tag"], families=cfg["families"], train_blocks=cfg["train_blocks"],
                       windows=cfg["windows"], matrices=sizes)
    models = [m for m in GPU + CPU if m in stages]
    gpu_proc = None
    gpu_here = [m for m in GPU if m in models]
    if gpu_here and any(m in models for m in CPU):    # карта параллельно с процессором, отдельным процессом
        log = Path(cfg["paths"]["work"]) / "gpu_models.log"
        cmd = [sys.executable, "-m", "src.strict.pipeline", "--config", args.config, "--stage", ",".join(gpu_here)]
        cmd += (["--smoke"] if args.smoke else []) + [x for s in args.set for x in ("--set", s)]
        print("модели на карте отдельным процессом:", gpu_here, "лог", log, flush=True)
        gpu_proc = subprocess.Popen(cmd, cwd=ROOT, stdout=open(log, "w"), stderr=subprocess.STDOUT)
        gpu_here = []
    if models:
        from . import models as M
        for m in [m for m in CPU if m in models] + gpu_here:
            timed(m, M.run_model, m, cfg, work)
    if gpu_proc is not None:
        t0 = time.time()
        rc = gpu_proc.wait()
        geo.log(f"процесс моделей на карте завершён, код {rc}, ждали {time.time() - t0:.0f} с")
        assert rc == 0, f"модели на карте упали, см. {Path(cfg['paths']['work']) / 'gpu_models.log'}"
    if models:
        aucs = {}
        for m in GPU + CPU:
            p = work / f"auc_{m}.json"
            if p.exists():
                aucs[m] = json.loads(p.read_text())
        update_results(cfg, models=aucs)
    if "blend" in stages:
        from . import blend
        res = timed("blend", blend.blend, work, cfg["blend"], list(cfg["windows"]), cfg["paths"]["raw"],
                    cfg["paths"]["submission"])
        update_results(cfg, blend=res)
    if "audit" in stages:
        from . import audit
        res = timed("audit", audit.run_audit, cfg, work)
        update_results(cfg, audit=res)
    prev = json.loads(Path(cfg["paths"]["results"]).read_text()).get("timing", {}) if Path(cfg["paths"]["results"]).exists() else {}
    update_results(cfg, timing={**prev, **timing})
    print("готово:", cfg["paths"]["results"], json.dumps(timing), flush=True)


if __name__ == "__main__":
    main()
