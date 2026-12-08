"""Табличная сеть другого устройства: числа через кусочно-линейное (PLE) или периодическое (PLR) представление
по квантилям train, категории — эмбеддинги; ствол — MLP или TabM-mini (k голов с общим стволом).

Режимы:
  tail — учёба на первых 4 блоках train, прогноз на последнем блоке (последние 266 478 строк): AUC хвоста,
         корреляция рангов с нынешней сетью и XGBoost (bench/, ref.py), прирост смеси «сеть + XGBoost» на хвосте;
  full — учёба на всём train, прогноз V8 / V / TEST; прогноз каждого сида в seed<сид>_<окно>.npy,
         pred_<окно>.parquet — среднее по всем сидам в папке. Метки val здесь не читаются.
Все статистики входов (квантили, словари категорий) — только по обучающим строкам; эпохи фиксированы.
Запуск: scratch/div/gpu.sh python scratch/div/tabdl/tabdl.py --mode tail --out scratch/div/tabdl/t_ple --set epochs=3
"""
import argparse
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from torch import nn

torch.set_num_threads(3)
pa.set_cpu_count(3)
ROOT = Path(__file__).resolve().parents[3]
MAT = ROOT / "data/strict/stages/matrices/2a11a62f0764"
BENCH = Path(__file__).resolve().parent / "bench"
TAIL = 266_478
DEV = os.environ.get("TABDL_DEV", "cuda")   # cpu — запасной путь, если очередь на карту занята

CFG = dict(
    emb="ple",        # ple | plr | raw (raw — u и флаг пропуска без эмбеддинга)
    T=24,             # число квантильных корзин PLE
    nf=24,            # число частот PLR
    sigma=0.1,        # разброс начальных частот PLR (вход — нормальный квантиль)
    d=12,             # размер эмбеддинга числа
    cat_emb=8, min_count=20,
    backbone="mlp",   # mlp | tabm | ftt
    k=16,             # число голов TabM
    heads=4,          # головы внимания FT-Transformer (там d — размер токена, depth — число слоёв)
    width=512, depth=3, drop=0.15,
    lr=1e-3, wd=1e-5, epochs=3, batch=4096,
    loss="bce",       # bce | pair (логистическая попарная в пределах батча) | mix (bce + pair)
)


def load(mode):
    """(X_fit, y_fit, {окно: X}); X — DataFrame с теми же колонками, что у нынешних моделей."""
    tr = pd.read_parquet(MAT / "mat_train.parquet")
    feats = [c for c in tr.columns if c != "y"]
    y = tr.y.values.astype(np.float32)
    if mode == "tail":
        n = len(tr) - TAIL
        return tr[feats].iloc[:n], y[:n], {"tail": tr[feats].iloc[n:]}
    ev = {w: pd.read_parquet(MAT / f"mat_{w}_eval.parquet", columns=feats) for w in ("V8", "V", "TEST")}
    return tr[feats], y, ev


@torch.no_grad()
def prepare(Xf, evals, cfg):
    """Числа -> эмпирическая функция распределения u в (0, 1) по обучающим строкам (NaN — пропуск), float16 на карте;
    категории -> коды (0 пропуск, 1 редкое/новое, 2.. частые в обучении)."""
    cats = [c for c in Xf.columns if c.endswith("_code")]
    nums = [c for c in Xf.columns if c not in cats]
    frames = [Xf] + list(evals.values())
    U = [torch.empty((len(f), len(nums)), dtype=torch.float16, device=DEV) for f in frames]
    for j, c in enumerate(nums):
        cols = [torch.from_numpy(f[c].to_numpy(np.float32)).to(DEV) for f in frames]
        known = cols[0][~torch.isnan(cols[0])]
        srt = torch.sort(known).values if known.numel() else None
        for x, out in zip(cols, U):
            miss = torch.isnan(x)
            if srt is None:
                u = torch.full_like(x, 0.5)
            else:
                xs = torch.where(miss, torch.zeros_like(x), x)
                lo, hi = torch.searchsorted(srt, xs), torch.searchsorted(srt, xs, right=True)
                u = ((lo + hi).float() + 1.0) / (2.0 * srt.numel() + 2.0)
            out[:, j] = torch.where(miss, torch.full_like(u, float("nan")), u).half()
    C, cards = [np.zeros((len(f), len(cats)), np.int32) for f in frames], []
    for j, c in enumerate(cats):
        x = Xf[c].to_numpy(np.float64)
        vals, cnt = np.unique(x[~np.isnan(x)], return_counts=True)
        keep = vals[cnt >= cfg["min_count"]]
        cards.append(len(keep) + 2)
        for f, Cf in zip(frames, C):
            z = f[c].to_numpy(np.float64)
            if len(keep):
                i = np.clip(np.searchsorted(keep, z), 0, len(keep) - 1)
                code = np.where(keep[i] == z, i + 2, 1)
            else:
                code = np.ones(len(z), np.int64)
            Cf[:, j] = np.where(np.isnan(z), 0, code)
    pairs = [(u, torch.from_numpy(c).to(DEV)) for u, c in zip(U, C)]
    return pairs[0], dict(zip(evals, pairs[1:])), cards


class NumEmb(nn.Module):
    """Эмбеддинг каждого числа своей линейной картой поверх PLE или PLR, затем ReLU."""

    def __init__(self, F, cfg):
        super().__init__()
        self.kind, self.T = cfg["emb"], cfg["T"]
        if self.kind == "raw":
            self.out = 2 * F
            return
        if self.kind == "ple":
            m = cfg["T"] + 1
        else:
            m = 2 * cfg["nf"] + 1
            self.c = nn.Parameter(torch.randn(F, cfg["nf"]) * cfg["sigma"])
        d = cfg["d"]
        self.W = nn.Parameter(torch.empty(F, m, d).uniform_(-1 / math.sqrt(m), 1 / math.sqrt(m)))
        self.b = nn.Parameter(torch.empty(F, d).uniform_(-1 / math.sqrt(m), 1 / math.sqrt(m)))
        self.out = F * d
        self.register_buffer("t", torch.arange(cfg["T"], dtype=torch.float32))

    def forward(self, u):
        return torch.relu(self.tokens(u)).flatten(1) if self.kind != "raw" else self.tokens(u)

    def tokens(self, u):
        u = u.float()
        miss = torch.isnan(u)
        u0 = torch.where(miss, torch.full_like(u, 0.5), u)
        if self.kind == "raw":
            return torch.cat([torch.where(miss, 0.0, 2 * u0 - 1), miss.float()], 1)
        if self.kind == "ple":
            enc = (u0.unsqueeze(-1) * self.T - self.t).clamp(0, 1)
            enc = torch.where(miss.unsqueeze(-1), 0.0, enc)
        else:
            z = math.sqrt(2) * torch.erfinv(2 * u0.clamp(1e-3, 1 - 1e-3) - 1)   # u в float16 может стать ровно 1
            v = 2 * math.pi * self.c * z.unsqueeze(-1)
            enc = torch.where(miss.unsqueeze(-1), 0.0, torch.cat([torch.cos(v), torch.sin(v)], -1))
        enc = torch.cat([enc, miss.unsqueeze(-1).float()], -1)
        return torch.einsum("bfm,fmd->bfd", enc, self.W) + self.b      # [B, F, d]


class Block(nn.Module):
    """Слой трансформера pre-norm; внимание через scaled_dot_product_attention (flash, без матрицы L x L в памяти)."""

    def __init__(self, d, h, drop):
        super().__init__()
        self.h = h
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))

    def forward(self, x):
        B, L, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = nn.functional.scaled_dot_product_attention(q, k, v)
        x = x + self.o(a.transpose(1, 2).reshape(B, L, d))
        return x + self.ff(self.n2(x))


class FTT(nn.Module):
    """FT-Transformer: токен на каждый признак (PLE + своя линейная карта для чисел, эмбеддинг для категорий)
    и токен CLS; слои трансформера (pre-norm) — внимание между признаками; логит из CLS."""

    def __init__(self, F, cards, cfg):
        super().__init__()
        d = cfg["d"]
        self.num = NumEmb(F, cfg)
        self.embs = nn.ModuleList(nn.Embedding(k, d) for k in cards)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.layers = nn.ModuleList(Block(d, cfg["heads"], cfg["drop"]) for _ in range(cfg["depth"]))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, u, c):
        t = self.num.tokens(u)
        e = torch.stack([emb(c[:, j]) for j, emb in enumerate(self.embs)], 1)
        x = torch.cat([self.cls.expand(len(u), -1, -1).to(t.dtype), t, e.to(t.dtype)], 1)
        for layer in self.layers:
            x = layer(x)
        return self.head(x[:, 0])                         # [B, 1]


class Net(nn.Module):
    def __init__(self, F, cards, cfg):
        super().__init__()
        self.num = NumEmb(F, cfg)
        self.embs = nn.ModuleList(nn.Embedding(k, min(cfg["cat_emb"], k)) for k in cards)
        D = self.num.out + sum(min(cfg["cat_emb"], k) for k in cards)
        self.k = cfg["k"] if cfg["backbone"] == "tabm" else 1
        if self.k > 1:  # TabM-mini: у каждой головы свой множитель входа (случайные знаки), ствол общий
            self.r = nn.Parameter(torch.randint(0, 2, (self.k, D)).float() * 2 - 1)
        layers, h = [], D
        for _ in range(cfg["depth"]):
            layers += [nn.Linear(h, cfg["width"]), nn.ReLU(), nn.Dropout(cfg["drop"])]
            h = cfg["width"]
        self.mlp = nn.Sequential(*layers)
        self.hw = nn.Parameter(torch.empty(self.k, h).uniform_(-1 / math.sqrt(h), 1 / math.sqrt(h)))
        self.hb = nn.Parameter(torch.zeros(self.k))

    def forward(self, u, c):
        x = torch.cat([self.num(u)] + [e(c[:, j]) for j, e in enumerate(self.embs)], 1)
        if torch.is_autocast_enabled():                   # [B, k, D] в bf16, чтобы TabM не держал копию в float32
            x = x.bfloat16()
        x = x.unsqueeze(1) * self.r.to(x.dtype) if self.k > 1 else x.unsqueeze(1)
        h = self.mlp(x)                                   # [B, k, width]
        return (h * self.hw).sum(-1) + self.hb            # [B, k] логиты голов


def pair_loss(z, y):
    """Логистическая попарная потеря по всем парам (клик, не клик) в батче, усреднение по головам."""
    pos, neg = y > 0.5, y < 0.5
    if pos.sum() == 0 or neg.sum() == 0:
        return z.sum() * 0
    d = z[pos].unsqueeze(1) - z[neg].unsqueeze(0)          # [P, N, k]
    return nn.functional.softplus(-d).mean()


def train(tr, y, cards, seed, cfg, evals=None, every_epoch=None):
    u, c = tr
    torch.manual_seed(seed)
    net = (FTT if cfg["backbone"] == "ftt" else Net)(u.shape[1], cards, cfg).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    y = torch.as_tensor(y, device=DEV)
    n, bs = len(y), cfg["batch"]
    steps = math.ceil(n / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps * cfg["epochs"], pct_start=0.1)
    bce = nn.BCEWithLogitsLoss()
    for ep in range(cfg["epochs"]):
        net.train()
        t0 = time.time()
        perm = torch.randperm(n, device=DEV)
        for i in range(steps):
            b = perm[i * bs:(i + 1) * bs]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                z = net(u[b], c[b]).float()
            yb = y[b]
            if cfg["loss"] == "bce":
                loss = bce(z, yb.unsqueeze(1).expand_as(z))
            elif cfg["loss"] == "pair":
                loss = pair_loss(z, yb)
            else:
                loss = bce(z, yb.unsqueeze(1).expand_as(z)) + pair_loss(z, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        msg = f"  сид {seed} эпоха {ep + 1}: {time.time() - t0:.0f} c, память {(torch.cuda.max_memory_allocated() if DEV == 'cuda' else 0) / 2**30:.2f} ГБ"
        if every_epoch is not None:
            msg += " " + every_epoch(net)
        print(msg, flush=True)
    return net


@torch.no_grad()
def predict(net, e, chunk=16384):
    u, c = e
    net.eval()
    if isinstance(net, FTT):                              # у трансформера активации [chunk, 314, d]
        chunk = 2048
    out = []
    for i in range(0, len(u), chunk):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
            z = net(u[i:i + chunk], c[i:i + chunk]).float()
        out.append(torch.sigmoid(z).mean(1))
    return torch.cat(out).cpu().numpy().astype(np.float32)


def tail_report(p, tag=""):
    from scipy.stats import rankdata
    from sklearn.metrics import roc_auc_score
    yt = np.load(BENCH / "tail_y.npy")
    ref = {m: np.load(BENCH / f"tail_{m}.npy") for m in ("nn", "xgb")}
    more = [BENCH / f"tail_nn_s{s}.npy" for s in (1, 2, 3, 4, 5)]  # база — сеть из 6 сидов (как 8 сидов на val)
    if all(f.exists() for f in more):
        ref["nn"] = np.mean([ref["nn"]] + [np.load(f) for f in more], 0)
    rk = lambda x: rankdata(x) / len(x)
    R = {m: rk(v) for m, v in ref.items()}
    r = rk(p)
    # база — лучшая на хвосте смесь nn и xgb (иначе прирост дают просто за перевес в сторону сети)
    bases = [rk((1 - w) * R["nn"] + w * R["xgb"]) for w in (0.2, 0.35, 0.5, 0.65)]
    aucs = [roc_auc_score(yt, b) for b in bases]
    base, a0 = bases[int(np.argmax(aucs))], max(aucs)
    gains = {a: roc_auc_score(yt, (1 - a) * base + a * r) - a0 for a in (0.2, 0.3, 0.5)}
    return (f"{tag}AUC хвоста {roc_auc_score(yt, p):.5f}; корр. nn {np.corrcoef(r, R['nn'])[0, 1]:.4f}, "
            f"xgb {np.corrcoef(r, R['xgb'])[0, 1]:.4f}; прирост к nn+xgb ({a0:.5f}) "
            + ", ".join(f"a={a}: {g:+.5f}" for a, g in gains.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tail", "full"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--set", nargs="*", default=[], help="ключ=значение поверх CFG")
    ap.add_argument("--each", action="store_true", help="в режиме tail печатать хвост после каждой эпохи")
    ap.add_argument("--runs", nargs="*", default=[],
                    help="несколько вариантов в одном процессе: имя:ключ=значение,ключ=значение (папки — внутри --out)")
    a = ap.parse_args()
    if DEV == "cuda":
        torch.cuda.set_per_process_memory_fraction(4.0 / 12.0)
    t0 = time.time()
    Xf, yf, evals = load(a.mode)
    tr, evs, cards = prepare(Xf, evals, CFG)          # от cfg входы зависят только через min_count
    del Xf, evals
    print(f"входы готовы за {time.time() - t0:.0f} c: {tuple(tr[0].shape)}, категорий {len(cards)}", flush=True)
    runs = [(a.out, a.set)] if not a.runs else [(str(Path(a.out) / r.split(":")[0]),
                                                 [kv for kv in r.split(":")[1].split(",") if kv]) for r in a.runs]
    for out, sets in runs:
        cfg, seeds = dict(CFG), a.seeds
        for kv in sets:
            k, v = kv.split("=")
            if k == "seeds":                              # сиды варианта: seeds=0+1+2
                seeds = [int(s) for s in v.split("+")]
            else:
                cfg[k] = type(CFG[k])(v)
        print(f"\n== {out}: {sets}", flush=True)
        run_one(a, Path(out), cfg, seeds, tr, yf, evs, cards, t0)


def run_one(a, out, cfg, seeds, tr, yf, evs, cards, t0):
    out.mkdir(parents=True, exist_ok=True)
    (out / "cfg.json").write_text(json.dumps(dict(cfg, mode=a.mode), ensure_ascii=False))
    for seed in seeds:
        t1 = time.time()
        hook = (lambda net: tail_report(predict(net, evs["tail"]))) if (a.mode == "tail" and a.each) else None
        net = train(tr, yf, cards, seed, cfg, evs, hook)
        for w, e in evs.items():
            np.save(out / f"seed{seed}_{w}.npy", predict(net, e))
        print(f"сид {seed}: {time.time() - t1:.0f} c", flush=True)
        if a.mode == "tail":
            print(tail_report(np.load(out / f"seed{seed}_tail.npy"), f"сид {seed}: "), flush=True)
        del net
    if a.mode == "tail":
        files = sorted(glob.glob(str(out / "seed*_tail.npy")))
        if len(files) > 1:
            print(tail_report(np.mean([np.load(f) for f in files], 0), f"среднее {len(files)} сидов: "), flush=True)
    else:
        for w in ("V8", "V", "TEST"):
            files = sorted(glob.glob(str(out / f"seed*_{w}.npy")))
            p = np.mean([np.load(f) for f in files], 0).astype(np.float32)
            m = pd.read_parquet(MAT / f"mat_{w}_eval.parquet", columns=["rid", "row_id"])
            m.assign(p=p).to_parquet(out / f"pred_{w}.parquet", index=False)
        print(f"pred_*.parquet: среднее {len(files)} сидов", flush=True)
    print(f"всего {time.time() - t0:.0f} c", flush=True)


if __name__ == "__main__":
    main()
