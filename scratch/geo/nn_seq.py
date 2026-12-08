"""Табличная сеть nn.py (d4) + ветвь внимания DIN к последовательностям устройства.

Запуск: python scratch/geo/nn_seq.py [smoke]
Варианты: база (d4 как в nn.py), +hist (выданная история), +feed (прошлые показы в ленте), +both.
Этап 1: число эпох веток из {2, 3, 4} по сиду 0 на E16 и V (среднее AUC двух фолдов); база — d4, 4 эпохи.
Этап 2: V8, E16, V по 3 сида с выбранным числом эпох; итог на V8. Ранней остановки нет.
Итог -> out/nn_seq.json; если лучшая ветвь выигрывает от +0,001 на V8: out/pred_s2_nnseq_{V8,V}.parquet (rid, p).

Правила:
  кандидат и события — сжатые векторы объявлений (PCA 32 текст + 32 фото, PCA на объявлениях из показов train);
  лента: последние до 20 показов устройства из минут строго раньше текущей (t' < t), своя минута и свой запрос не видны;
  повтор пары за 1..4 минуты — только у событий с t' + 4 < t (окно повтора закрылось до текущей минуты);
  клик события — только если t' < cut блока; метки строк с t >= 2880 в таблицу событий не попадают вовсе.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "3")
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata, spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geo
import harness

torch.set_num_threads(3)
torch.backends.cuda.matmul.allow_tf32 = True
OUT = Path(__file__).resolve().parent / "out"
DEV = "cuda"
T0 = time.time()
SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"

MIN_CNT, BATCH, SEEDS = 20, 4096, (0, 1, 2)
D4 = dict(emb=6, width=256, depth=2, cross=2, rank=16, drop=0.1, wd=1e-5, lr=2e-3, epochs=4)   # nn.VARIANTS["d4"]
VARIANTS = {"база": (), "+hist": ("A",), "+feed": ("B",), "+both": ("A", "B")}
LB, LA, DA = 20, 30, 32        # длина ленты, длина истории, размер пространства внимания
SIDE = {"A": 2, "B": 6}
END_TRAIN = 2880


def log(*args):
    print(f"[{time.time() - T0:6.1f}s]", *args, flush=True)


# ----------------------------------------------------------------- таблица: как nn.load, но из DataFrame
def tab_tensors(tr, ev):
    cats = [c for c in tr.columns if c.endswith("_code")]
    nums = [c for c in tr.columns if c not in cats]
    A = [torch.from_numpy(d[nums].to_numpy(np.float32)).to(DEV) for d in (tr, ev)]
    X = [torch.zeros((a.shape[0], 3 * len(nums)), dtype=torch.float16, device=DEV) for a in A]
    for j in range(len(nums)):
        col = [a[:, j] for a in A]
        v = col[0][~torch.isnan(col[0])]
        if v.numel() == 0:
            mu, sd, srt = 0.0, 1.0, None
        else:
            s = torch.sign(v) * torch.log1p(v.abs())
            mu, sd = s.mean(), s.std().clamp_min(1e-6) if v.numel() > 1 else 1.0
            srt = torch.sort(v).values
        for x, out in zip(col, X):
            m = torch.isnan(x)
            val = ((torch.sign(x) * torch.log1p(x.abs()) - mu) / sd).clamp(-5, 5)
            if srt is None:
                rnk = torch.zeros_like(x)
            else:
                xs = torch.where(m, torch.zeros_like(x), x)
                lo, hi = torch.searchsorted(srt, xs), torch.searchsorted(srt, xs, right=True)
                rnk = (lo + hi).float() / srt.numel() - 1.0
            out[:, 3 * j] = torch.where(m, 0.0, val).half()
            out[:, 3 * j + 1] = torch.where(m, 0.0, rnk).half()
            out[:, 3 * j + 2] = m.half()
    del A
    C, cards = [np.zeros((len(d), len(cats)), np.int64) for d in (tr, ev)], []
    for j, c in enumerate(cats):
        x = tr[c].to_numpy(np.float64)
        vals, cnt = np.unique(x[~np.isnan(x)], return_counts=True)
        keep = vals[cnt >= MIN_CNT]
        cards.append(len(keep) + 2)
        for d, Cd in zip((tr, ev), C):
            z = d[c].to_numpy(np.float64)
            if len(keep):
                i = np.clip(np.searchsorted(keep, z), 0, len(keep) - 1)
                code = np.where(keep[i] == z, i + 2, 1)
            else:
                code = np.ones(len(z), np.int64)
            Cd[:, j] = np.where(np.isnan(z), 0, code)
    return X[0], X[1], torch.from_numpy(C[0]).to(DEV), torch.from_numpy(C[1]).to(DEV), cards, len(nums), cats


# ----------------------------------------------------------------- последовательности (CPU, numpy)
def item_vectors(a):
    """PCA 32 по тексту + 32 по фото, обучена на объявлениях из показов train; компоненты нормированы по ним же."""
    tr_items = np.unique(a.i.values[a.t.values < END_TRAIN])
    parts = []
    for name in ("text", "img"):
        M = np.load(geo.CACHE / f"{name}.npy").astype(np.float32)
        pc = PCA(32, random_state=0).fit(M[tr_items])
        Z = pc.transform(M)
        Z /= Z[tr_items].std(0, keepdims=True)
        parts.append(Z.astype(np.float32))
        log(f"PCA {name}: объявлений в обучении PCA {len(tr_items)}, доля дисперсии {pc.explained_variance_ratio_.sum():.3f}")
    P = np.concatenate(parts, 1)
    return np.concatenate([P, np.zeros((1, P.shape[1]), np.float32)])     # последняя строка — пустое событие


def globals_(D):
    """Таблица событий по всем строкам + выданная история по устройствам."""
    a = D.a
    n_all, n_items = len(a), int(a.i.max()) + 1
    t = a.t.values.astype(np.int64)
    nxt = D.keys["ui"].next_t(t + 1)
    echo = ((nxt - t) <= geo.ECHO).astype(np.int8)                           # NaN -> 0
    yk = np.where((t < END_TRAIN) & a.y.notna().values, a.y.fillna(0).values, -1).astype(np.int8)   # метки val/test: -1
    assert (yk[t >= END_TRAIN] == -1).all()
    pad = lambda x, v: np.concatenate([x, [v]])
    G = dict(item=pad(a.i.values.astype(np.int64), n_items), t=pad(t, 10 ** 6), s=pad(a.s.values.astype(np.int64), -1),
             echo=pad(echo, 0), yk=pad(yk, -1))
    H = pd.read_parquet(geo.CACHE / "hist.parquet", columns=["u", "h_i", "rank", "hours"]).sort_values(["u", "rank"])
    H = H[H["rank"] <= LA]
    us = np.unique(H.u.values)
    hu = np.searchsorted(us, H.u.values)
    pos = H.groupby("u").cumcount().values
    HA_item = np.full((len(us) + 1, LA), n_items, np.int64)
    HA_side = np.zeros((len(us) + 1, LA, 2), np.float32)
    HA_item[hu, pos] = H.h_i.values
    HA_side[hu, pos, 0] = np.log1p(H.hours.values.clip(0)) / np.log1p(max(H.hours.max(), 1))
    HA_side[hu, pos, 1] = H["rank"].values / LA
    hidx = np.full(int(a.u.max()) + 1, len(us), np.int64)
    hidx[us] = np.arange(len(us))
    log("событий", n_all, "устройств с историей", len(us), "доля повторов пары", round(float(echo.mean()), 4))
    return G, HA_item, HA_side, hidx, n_all, n_items


def rows_(D, rid, cut, hidx, n_all):
    """По строкам фолда: объявление, минута, сессия, cut, индекс истории, последние LB показов устройства с t' < t."""
    a, K = D.a, D.keys["u"]
    t = a.t.values[rid].astype(np.int64)
    p = K.pos(t, rid)                                    # первая позиция (u, t) в порядке ключа: всё левее — t' < t
    st = K.pos(np.zeros_like(t), rid)
    j = p[:, None] - 1 - np.arange(LB)[None]
    ok = j >= st[:, None]
    bidx = np.where(ok, K.order[np.maximum(j, 0)], n_all)
    # проверка правила 2 на самих индексах: только то же устройство и строго более ранние минуты
    real = bidx < n_all
    bb = np.where(real, bidx, 0)
    assert (a.u.values[bb][real] == np.repeat(a.u.values[rid], LB).reshape(-1, LB)[real]).all()
    assert (a.t.values[bb][real] < np.repeat(t, LB).reshape(-1, LB)[real]).all()
    return dict(i=a.i.values[rid].astype(np.int64), t=t, s=a.s.values[rid].astype(np.int64),
                cut=np.asarray(cut, np.int64), h=hidx[a.u.values[rid]], b=bidx.astype(np.int64))


def to_dev(d):
    return {k: torch.from_numpy(np.ascontiguousarray(v)).to(DEV) for k, v in d.items()}


def gather(S, R, b, branches):
    """Входы ветви для батча строк b."""
    out = {"q": S["P"][R["i"][b]]}
    if "B" in branches:
        idx = R["b"][b]
        et, tr = S["t"][idx], R["t"][b, None]
        dt = (tr - et).float()
        mask = idx < S["n_all"]
        ek = dt > geo.ECHO                                  # окно повтора закрылось до текущей минуты
        e = S["echo"][idx]
        y = S["yk"][idx]
        ck = et < R["cut"][b, None]                         # клик известен только до cut блока
        side = torch.stack([torch.log1p(dt.clamp(0, 5000)) / math.log(4321.0), (S["s"][idx] == R["s"][b, None]).float(),
                            (ek & (e == 1)).float(), (ek & (e == 0)).float(),
                            (ck & (y == 1)).float(), (ck & (y == 0)).float()], -1) * mask[..., None]
        out["B"] = (S["P"][S["item"][idx]], side, mask)
    if "A" in branches:
        h = R["h"][b]
        it = S["HA_item"][h]
        out["A"] = (S["P"][it], S["HA_side"][h], it < S["n_items"])
    return out


# ----------------------------------------------------------------- сеть
class Net(nn.Module):
    def __init__(self, p, cards, emb, width, depth, cross, drop, rank=0, branches=(), **_):
        super().__init__()
        self.embs = nn.ModuleList(nn.Embedding(k, min(emb, k)) for k in cards)
        self.branches = tuple(branches)
        d = p + sum(min(emb, k) for k in cards) + 2 * DA * len(self.branches)
        if self.branches:
            self.item = nn.Linear(64, DA)
            self.side = nn.ModuleDict({br: nn.Linear(SIDE[br], DA) for br in self.branches})
            self.att = nn.ModuleDict({br: nn.Sequential(nn.Linear(4 * DA, 32), nn.SiLU(), nn.Linear(32, 1))
                                      for br in self.branches})
        lin = lambda: nn.Sequential(nn.Linear(d, rank, bias=False), nn.Linear(rank, d)) if rank else nn.Linear(d, d)
        self.cross = nn.ModuleList(lin() for _ in range(cross))
        for m in self.cross.modules():
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)
        layers, h = [], d
        for i in range(depth):
            w = max(width >> i, 32)
            layers += [nn.Linear(h, w), nn.SiLU(), nn.Dropout(drop)]
            h = w
        self.mlp = nn.Sequential(*layers, nn.Linear(h, 1))

    def forward(self, x, c, sq=None):
        parts = [x] + [e(c[:, j]) for j, e in enumerate(self.embs)]
        if self.branches:
            q = self.item(sq["q"].float())
            for br in self.branches:
                vec, side, mask = sq[br]
                k = self.item(vec.float()) + self.side[br](side.float())
                qq = q.unsqueeze(1).expand_as(k)
                w = self.att[br](torch.cat([qq, k, qq - k, qq * k], -1)).squeeze(-1).float()
                w = torch.softmax(w.masked_fill(~mask, -1e4), 1) * mask            # пустая последовательность -> 0
                v = (w.unsqueeze(-1) * k.float()).sum(1)
                parts += [v, v * q]
        x0 = torch.cat([z.float() for z in parts], 1)
        x = x0
        for cr in self.cross:
            x = x0 * cr(x) + x
        return self.mlp(x).squeeze(1)


@torch.no_grad()
def predict(net, F, br):
    net.eval()
    out = []
    for i in range(0, len(F["y_ev"]), 32768):
        b = torch.arange(i, min(i + 32768, len(F["y_ev"])), device=DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = net(F["x_ev"][b].float(), F["c_ev"][b], gather(F["S"], F["R_ev"], b, br) if br else None)
        out.append(torch.sigmoid(z.float()))
    return torch.cat(out).cpu().numpy().astype(np.float32)


def train(F, br, epochs, seed):
    torch.manual_seed(seed)
    cfg = dict(D4, epochs=epochs)
    net = Net(F["x_tr"].shape[1], F["cards"], branches=br, **cfg).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    n = len(F["y_tr"])
    steps = math.ceil(n / BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps * epochs, pct_start=0.1)
    lossf = nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=DEV)
        for i in range(steps):
            b = perm[i * BATCH:(i + 1) * BATCH]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = net(F["x_tr"][b].float(), F["c_tr"][b], gather(F["S"], F["R_tr"], b, br) if br else None)
            loss = lossf(z.float(), F["y_tr"][b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    return predict(net, F, br)


def fold_cut(fold, t):
    """cut строк: обучающие блоки G16 (b0, b0+480, b0-960); проверка — граница меток фолда."""
    b0 = (t // geo.BLOCK) * geo.BLOCK
    assert set(np.unique(b0)) <= {b[0] for b in harness.TRAIN}
    return b0 - 960


def prepare(D, fold, glob, cpu):
    G, HA_item, HA_side, hidx, n_all, n_items, P = glob
    Xtr, ytr, rid_tr, Xte, yte, rid_te = cpu[fold]
    t_tr = D.a.t.values[rid_tr]
    assert t_tr.max() < END_TRAIN and not np.isnan(ytr).any()
    cut_tr = fold_cut(fold, t_tr)
    cut_te = np.full(len(rid_te), harness.FOLDS[fold][2])
    assert cut_tr.max() <= END_TRAIN and cut_te.max() <= END_TRAIN
    x_tr, x_ev, c_tr, c_ev, cards, n_num, cats = tab_tensors(Xtr, Xte)
    S = to_dev(dict(G, P=P, HA_item=HA_item, HA_side=HA_side))
    S["P"] = S["P"].half()
    S["n_all"], S["n_items"] = n_all, n_items
    F = dict(x_tr=x_tr, x_ev=x_ev, c_tr=c_tr, c_ev=c_ev, cards=cards, S=S,
             y_tr=torch.from_numpy(ytr.astype(np.float32)).to(DEV), y_ev=yte.astype(np.float64), rid_ev=rid_te,
             R_tr=to_dev(rows_(D, rid_tr, cut_tr, hidx, n_all)), R_ev=to_dev(rows_(D, rid_te, cut_te, hidx, n_all)))
    log(fold, "train", tuple(x_tr.shape), "eval", tuple(x_ev.shape), "чисел", n_num, "категорий", cats,
        "строк с историей: train", round(float((F["R_tr"]["h"] < len(HA_item) - 1).float().mean()), 3),
        "строк с лентой: train", round(float((F["R_tr"]["b"][:, 0] < n_all).float().mean()), 3))
    return F


def main():
    torch.cuda.set_per_process_memory_fraction(4 / 12)
    D = harness.data()
    G, HA_item, HA_side, hidx, n_all, n_items = globals_(D)
    glob = (G, HA_item, HA_side, hidx, n_all, n_items, item_vectors(D.a))
    folds = ("E16",) if SMOKE else ("E16", "V", "V8")
    cpu = {f: harness.matrices(D, f) for f in folds}
    log("матрицы готовы", {f: (len(m[0]), len(m[3]), m[0].shape[1]) for f, m in cpu.items()})
    path = OUT / ("nn_seq_smoke.json" if SMOKE else "nn_seq.json")
    res = {"stage1": {}, "stage2": {}}

    if len(sys.argv) > 1 and sys.argv[1] == "ctrl":
        # контроль: база с тем же выбором эпох из {2, 3, 4} по E16 и V, что у веток; итог -> nn_seq.json["ctrl"]
        res = json.loads(path.read_text())
        ctrl = {}
        with harness.gpu_slot():
            Fs = {}
            for fold in ("E16", "V"):
                F = prepare(D, fold, glob, cpu)
                for E in (2, 3, 4):
                    ctrl[f"stage1/{fold}/e{E}"] = round(float(roc_auc_score(F["y_ev"], train(F, (), E, 0))), 5)
                    log("контроль, этап 1", fold, E, ctrl[f"stage1/{fold}/e{E}"])
                del F
                torch.cuda.empty_cache()
            sc = {E: np.mean([ctrl[f"stage1/{f}/e{E}"] for f in ("E16", "V")]) for E in (2, 3, 4)}
            log("контроль, оценки эпох", sc)
            E = int(max(sc, key=sc.get))
            for fold in ("V8", "E16", "V"):
                F = prepare(D, fold, glob, cpu)
                ps = [train(F, (), E, s) for s in SEEDS]
                ctrl[f"база e{E}/{fold}"] = dict(auc_mean_pred=round(float(roc_auc_score(F["y_ev"], np.mean(ps, 0))), 5),
                                                 auc_by_seed=[round(float(roc_auc_score(F["y_ev"], q)), 5) for q in ps])
                log("контроль", E, fold, ctrl[f"база e{E}/{fold}"])
                del F
                torch.cuda.empty_cache()
        res["ctrl"] = ctrl
        path.write_text(json.dumps(res, ensure_ascii=False, indent=1))
        return

    if SMOKE:
        with harness.gpu_slot():
            F = prepare(D, "E16", glob, cpu)
            for name, br in VARIANTS.items():
                t = time.time()
                p = train(F, br, 1, 0)
                log("smoke", name, round(roc_auc_score(F["y_ev"], p), 5), f"{time.time() - t:.1f}s",
                    "пик памяти ГБ", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
        return

    # этап 1: эпохи веток по E16 и V (сид 0); слот карты держим на весь этап
    with harness.gpu_slot():
      for fold in ("E16", "V"):
        if True:
            F = prepare(D, fold, glob, cpu)
            for name, br in VARIANTS.items():
                if not br:
                    continue
                for E in (2, 3, 4):
                    t = time.time()
                    a = round(float(roc_auc_score(F["y_ev"], train(F, br, E, 0))), 5)
                    res["stage1"][f"{name}/{fold}/e{E}"] = a
                    log("этап 1", name, fold, "эпох", E, "AUC", a, f"{time.time() - t:.1f}s")
            del F
            torch.cuda.empty_cache()
    epochs = {"база": D4["epochs"]}
    for name, br in VARIANTS.items():
        if br:
            sc = {E: np.mean([res["stage1"][f"{name}/{f}/e{E}"] for f in ("E16", "V")]) for E in (2, 3, 4)}
            epochs[name] = int(max(sc, key=sc.get))
    res["epochs"] = epochs
    log("эпохи", epochs)
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1))

    # этап 2: 3 сида, итог на V8
    preds = {}
    with harness.gpu_slot():
      for fold in ("V8", "E16", "V"):
        if True:
            F = prepare(D, fold, glob, cpu)
            for name, br in VARIANTS.items():
                ps, secs = [], []
                for s in SEEDS:
                    t = time.time()
                    ps.append(train(F, br, epochs[name], s))
                    secs.append(time.time() - t)
                p = np.mean(ps, 0)
                preds[(fold, name)] = (F["rid_ev"], p, F["y_ev"])
                r = dict(auc_mean_pred=round(float(roc_auc_score(F["y_ev"], p)), 5),
                         auc_by_seed=[round(float(roc_auc_score(F["y_ev"], q)), 5) for q in ps],
                         sec_per_seed=round(float(np.mean(secs)), 1), epochs=epochs[name])
                res["stage2"][f"{name}/{fold}"] = r
                log("этап 2", name, fold, r)
                path.write_text(json.dumps(res, ensure_ascii=False, indent=1))
            del F
            torch.cuda.empty_cache()

    # сравнение на V8
    rid, pb, y = preds[("V8", "база")]
    base = res["stage2"]["база/V8"]["auc_mean_pred"]
    best = max((n for n in VARIANTS if n != "база"), key=lambda n: res["stage2"][f"{n}/V8"]["auc_mean_pred"])
    pv = preds[("V8", best)][1]
    rb, rv = rankdata(pb) / len(pb), rankdata(pv) / len(pv)
    res["v8"] = dict(best=best, gain=round(res["stage2"][f"{best}/V8"]["auc_mean_pred"] - base, 5),
                     spearman_vs_base=round(float(spearmanr(pb, pv)[0]), 4),
                     rank_blend={str(w): round(float(roc_auc_score(y, (1 - w) * rb + w * rv)), 5) for w in (0.3, 0.5, 0.7)})
    log("V8", res["v8"])
    if res["v8"]["gain"] >= 0.001:
        for fold in ("V8", "V"):
            r_, p_, _ = preds[(fold, best)]
            pd.DataFrame({"rid": r_, "p": p_.astype(np.float32)}).to_parquet(OUT / f"pred_s2_nnseq_{fold}.parquet", index=False)
            log("сохранено", OUT / f"pred_s2_nnseq_{fold}.parquet")
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
