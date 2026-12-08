"""Факторизационные машины на полях из prep.py: lr (только линейная часть), fm, fwfm (вес у каждой пары полей).

Режимы:
  --tail   учить на train без последнего блока (последние 266 478 строк), после каждой эпохи AUC на этом хвосте;
           так выбирается число эпох (метки val не трогаются).
  иначе    учить на всём train фиксированное число эпох по сидам, прогноз V8/V/TEST -> <out>/p_<окно>_s<сид>.npy,
           затем pred_<окно>.parquet = среднее по всем сохранённым сидам папки.
Словари id (u — устройство, i — объявление) строятся по обучающим строкам запуска: id реже --minc раз -> общий код,
id, которого там нет, -> тот же общий код.
Запуск только через scratch/div/gpu.sh, из корня репозитория.
"""
import argparse
import json
import os
import time
os.environ.setdefault("OMP_NUM_THREADS", "3")
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import roc_auc_score

torch.set_num_threads(3)
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
TAIL = 266_478
DEV = os.environ.get("FM_DEV", "cuda")
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


class FM(nn.Module):
    def __init__(self, cards, kind, k, n_pairs_fields):
        super().__init__()
        self.kind = kind
        self.offsets = torch.tensor(np.concatenate([[0], np.cumsum(cards)[:-1]]), dtype=torch.int64, device=DEV)
        V = int(np.sum(cards))
        self.lin = nn.Embedding(V, 1)
        nn.init.zeros_(self.lin.weight)
        self.bias = nn.Parameter(torch.tensor([-2.25]))
        if kind != "lr":
            self.emb = nn.Embedding(V, k)
            nn.init.normal_(self.emb.weight, std=0.01)
        if kind == "fwfm":
            F = len(cards)
            self.r = nn.Parameter(torch.ones(F, F) * 0.5)   # симметризуется, диагональ обнуляется

    def forward(self, x):
        idx = x + self.offsets
        out = self.bias + self.lin(idx).squeeze(-1).sum(1)
        if self.kind == "lr":
            return out, None
        v = self.emb(idx)                                   # B, F, k
        if self.kind == "fm":
            s = v.sum(1)
            inter = 0.5 * (s.pow(2) - v.pow(2).sum(1)).sum(1)
        else:
            R = torch.triu(self.r, 1)
            R = R + R.T
            inter = 0.5 * (torch.einsum("bfk,fg->bgk", v, R) * v).sum((1, 2))
        return out + inter, v


def id_codes(ids_fit, ids_list, minc):
    """Код id: 0 — редкий или новый, иначе 1.. по словарю обучающих строк."""
    u, c = np.unique(ids_fit, return_counts=True)
    keep = u[c >= minc]
    m = pd.Series(np.arange(1, len(keep) + 1), index=keep)
    return [m.reindex(z).fillna(0).values.astype(np.int32) for z in ids_list], len(keep) + 1


def load(ids, minc, fit_rows, drop=""):
    fields = pd.read_csv(DATA / "fields.csv")
    keep = ~fields.field.str.fullmatch(drop) if drop else np.ones(len(fields), bool)
    keep = np.asarray(keep)
    if drop:
        log("убраны поля:", " ".join(fields.field[~keep]))
    X = np.load(DATA / "X_train.npy")[:, keep].astype(np.int32)
    y = np.load(DATA / "y_train.npy")
    cards = fields.card[keep].tolist()
    evals = {w: np.load(DATA / f"X_{w}.npy")[:, keep].astype(np.int32) for w in ("V8", "V", "TEST")}
    if ids:
        I = np.load(DATA / "ids_train.npy")
        Ie = {w: np.load(DATA / f"ids_{w}.npy") for w in evals}
        cols_tr, cols_ev = [], {w: [] for w in evals}
        for j, nm in enumerate("ui"):
            if nm not in ids:
                continue
            codes, card = id_codes(I[fit_rows, j], [I[:, j]] + [Ie[w][:, j] for w in evals], minc)
            cols_tr.append(codes[0])
            for w, z in zip(evals, codes[1:]):
                cols_ev[w].append(z)
            cards.append(card)
            log(f"id {nm}: словарь {card - 1}, доля общего кода в train {np.mean(codes[0] == 0):.3f}, "
                + ", ".join(f"{w} {np.mean(z == 0):.3f}" for w, z in zip(evals, codes[1:])))
        X = np.hstack([X] + [c[:, None] for c in cols_tr])
        evals = {w: np.hstack([e] + [c[:, None] for c in cols_ev[w]]) for w, e in evals.items()}
    return X, y, cards, evals


@torch.no_grad()
def predict(model, X, batch=32768):
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        out.append(torch.sigmoid(model(X[i:i + batch].to(DEV))[0]).float().cpu().numpy())
    model.train()
    return np.concatenate(out)


def train(X, y, n, cards, a, seed, X_eval=None, y_eval=None):
    """Учить на первых n строках X (на карте)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = FM(cards, a.model, a.k, len(cards)).to(DEV)
    dense = [p for n, p in model.named_parameters() if n in ("bias", "r")]
    tables = [p for n, p in model.named_parameters() if n not in ("bias", "r", "emb.weight")]
    groups = [{"params": tables}, {"params": dense}]
    if a.model != "lr":
        groups.append({"params": [model.emb.weight], "lr": a.lr_emb or a.lr})
    if a.opt == "adagrad":
        opt = torch.optim.Adagrad(groups, lr=a.lr)
    else:
        opt = torch.optim.Adam(groups, lr=a.lr)
    lossf = nn.BCEWithLogitsLoss()
    steps = a.epochs * ((n + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1) if a.onecycle else None
    curve = []
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    if a.order != "shuffle":   # время строк: block — блоки по порядку, внутри перемешано; time — по минутам
        t = torch.from_numpy(np.load(DATA / "t_train.npy")[:n].astype(np.float64)).to(DEV)
        key = torch.div(t, 480, rounding_mode="floor") if a.order == "block" else t
    for ep in range(a.epochs):
        perm = torch.randperm(n, device=DEV, generator=g)
        if a.order != "shuffle":
            perm = perm[torch.argsort(key[perm], stable=True)]
        tot = 0.0
        for i in range(0, n, a.batch):
            b = perm[i:i + a.batch]
            logit, v = model(X[b])
            loss = lossf(logit, y[b])
            reg = a.l2lin * model.lin(X[b] + model.offsets).pow(2).sum() / len(b)
            if v is not None:
                reg = reg + a.l2 * v.pow(2).sum() / len(b)
            opt.zero_grad(set_to_none=True)
            (loss + reg).backward()
            opt.step()
            if sched:
                sched.step()
            tot += loss.item() * len(b)
        msg = f"сид {seed} эпоха {ep + 1}: logloss train {tot / n:.5f}"
        if X_eval is not None:
            pe = predict(model, X_eval)
            auc = roc_auc_score(y_eval, pe)
            curve.append(round(float(auc), 5))
            msg += f", AUC хвоста train {auc:.5f}"
            if (DATA / "lgb_tail.npy").exists():          # опорный LightGBM на том же хвосте (lgb_tail.py)
                from scipy.stats import rankdata
                rl, rm = rankdata(np.load(DATA / "lgb_tail.npy")), rankdata(pe)
                a0 = roc_auc_score(y_eval, rl)
                gains = [roc_auc_score(y_eval, (1 - w) * rl + w * rm) - a0 for w in (0.1, 0.2, 0.3, 0.5)]
                msg += f"; корр. с LGB {np.corrcoef(rl, rm)[0, 1]:.3f}, прирост к LGB (0,1/0,2/0,3/0,5) " + \
                       "/".join(f"{x:+.5f}" for x in gains)
        log(msg)
    return model, curve


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="fm", choices=["lr", "fm", "fwfm"])
    p.add_argument("--ids", default="", help="'', 'u', 'i' или 'ui'")
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--l2", type=float, default=1e-5)
    p.add_argument("--l2lin", type=float, default=0.0)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--minc", type=int, default=5)
    p.add_argument("--onecycle", type=int, default=0)
    p.add_argument("--seeds", default="0")
    p.add_argument("--tail", action="store_true")
    p.add_argument("--out", default="")
    p.add_argument("--order", default="shuffle", choices=["shuffle", "block", "time"])
    p.add_argument("--lr_emb", type=float, default=0.0, help="шаг для эмбеддингов (0 — как --lr)")
    p.add_argument("--opt", default="adam", choices=["adam", "adagrad"])
    p.add_argument("--drop", default="", help="регулярное выражение имён полей, которые не брать")
    a = p.parse_args()
    log(vars(a))
    n_all = len(np.load(DATA / "y_train.npy", mmap_mode="r"))
    fit = np.arange(n_all - TAIL) if a.tail else np.arange(n_all)
    X, y, cards, evals = load(a.ids, a.minc, fit, a.drop)
    log("полей", len(cards), "словарь", sum(cards), "строк train", len(X))
    Xg = torch.from_numpy(X).to(DEV)
    yg = torch.from_numpy(y).to(DEV)
    if a.tail:
        res = {}
        for s in [int(z) for z in a.seeds.split(",")]:
            _, curve = train(Xg, yg, len(fit), cards, a, s, Xg[n_all - TAIL:], y[n_all - TAIL:])
            res[s] = curve
        log("кривая по хвосту:", res, "лучшая эпоха:", [int(np.argmax(c)) + 1 for c in res.values()])
        if a.out:
            out = HERE / a.out
            out.mkdir(exist_ok=True)
            with open(out / "tail.jsonl", "a") as f:
                f.write(json.dumps({"args": vars(a), "curve": res}) + "\n")
        return
    out = HERE / a.out
    out.mkdir(exist_ok=True)
    Eg = {w: torch.from_numpy(e) for w, e in evals.items()}
    for s in [int(z) for z in a.seeds.split(",")]:
        t = time.time()
        model, _ = train(Xg, yg, n_all, cards, a, s)
        for w, e in Eg.items():
            np.save(out / f"p_{w}_s{s}.npy", predict(model, e))
        log(f"сид {s}: {time.time() - t:.0f} с")
        del model
    for w in evals:
        ps = sorted(out.glob(f"p_{w}_s*.npy"))
        meta = pd.read_parquet(DATA / f"meta_{w}.parquet")
        meta[["rid", "row_id"]].assign(p=np.mean([np.load(f) for f in ps], 0).astype("float32")).to_parquet(
            out / f"pred_{w}.parquet", index=False)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    log("записано", out, "сидов", len(ps))


if __name__ == "__main__":
    main()
