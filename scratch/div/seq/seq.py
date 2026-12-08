"""Сеть seq: прогноз клика только по сырью — векторы текста и фото объявления-кандидата, векторы объявлений из выданной
истории устройства и из его прошлых показов в ленте (внимание как в DIN), без счётчиков ленты и без признаков по меткам.
Табличная часть (вариант full) — только поля самой строки, семейство A из готовых матриц.

Запуск из корня репозитория (после prep.py):
  scratch/div/gpu.sh .../python scratch/div/seq/seq.py --variant full --seeds 0          # эпохи на хвосте train + сид 0
  scratch/div/gpu.sh .../python scratch/div/seq/seq.py --variant full --seeds 1 2 --epochs E
Итог: scratch/div/seq/<вариант>/pred_{V8,V,TEST}.parquet (rid, row_id, p) — среднее по всем сидам в <вариант>/seeds.

Правила (что обеспечивает этот файл; ленту и строки собирает prep.py):
  - обучение только на строках mat_train (train, минуты 480–2879); число эпох — по AUC на последнем блоке train
    (минуты 2400–2879, обучение для выбора на 480–2399); метки val и test не читаются вовсе (их нет в prep.npz);
  - нормировки полей A и словари категорий — только по обучающим строкам (tab_tensors);
  - событие ленты: показ того же устройства с t' < t (prep.py); его «повтор пары за 1..4 мин» виден только при
    t - t' > 4 (gather: ek), то есть повтор тоже строго раньше минуты строки; меток в последовательностях нет;
  - векторы объявлений — данные организаторов (разрешено), их сжатие — обучаемый линейный слой, градиенты только
    от потерь на обучающих строках.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "3")
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

torch.set_num_threads(3)
torch.backends.cuda.matmul.allow_tf32 = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = ROOT / "data/strict/cache"
DEV = "cuda"
ECHO, DA, BATCH, MIN_CNT, N_ITEMS = 4, 64, 4096, 20, 140823
A = ['price', 'image_count', 'delivery_available', 'seller_rating', 'seller_reviews', 'seller_is_pro', 'has_image',
     'history_count', 'hour', 'category_code', 'subcategory_code', 'product_kind_code', 'clothing_kind_code',
     'listing_kind_code', 'sale_kind_code', 'condition_clothing_code', 'condition_furniture_code', 'color_code',
     'availability_code', 'shoe_size_code', 'size_code', 'brand_code', 'audience_code', 'shoe_kind_women_code',
     'shoe_kind_men_code', 'bag_kind_code', 'material_code', 'product_type_code', 'materials_code',
     'lighting_kind_code', 'season_code', 'condition_code']
VARIANTS = {
    "full": dict(tab=True, feed=True, hist=True, cos=True, echo=True, q=True),     # + поля строки A
    "pure": dict(tab=False, feed=True, hist=True, cos=True, echo=True, q=True),    # только векторы и последовательности
    "match": dict(tab=True, feed=True, hist=True, cos=True, echo=True, q=False),   # без вектора кандидата в голове
}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def tab_tensors(As):
    """Поля A: числа -> (log-норма, ранг, пропуск) по статистике обучающих строк As[0]; категории -> коды по train."""
    nums = [j for j, c in enumerate(A) if not c.endswith("_code")]
    cats = [j for j, c in enumerate(A) if c.endswith("_code")]
    tr = As[0]
    st = []
    for j in nums:
        v = tr[:, j].astype(np.float64)
        v = v[~np.isnan(v)]
        s = np.sign(v) * np.log1p(np.abs(v))
        st.append((s.mean(), max(s.std(), 1e-6), np.sort(v)))
    X, C, cards = [], [np.zeros((len(Ad), len(cats)), np.int64) for Ad in As], []
    for Ad in As:
        cols = []
        for (mu, sd, srt), j in zip(st, nums):
            x = Ad[:, j].astype(np.float64)
            m = np.isnan(x)
            xs = np.where(m, 0.0, x)
            val = np.clip((np.sign(xs) * np.log1p(np.abs(xs)) - mu) / sd, -5, 5)
            rnk = (np.searchsorted(srt, xs) + np.searchsorted(srt, xs, side="right")) / len(srt) - 1.0
            cols += [np.where(m, 0, val), np.where(m, 0, rnk), m.astype(np.float64)]
        X.append(torch.from_numpy(np.stack(cols, 1).astype(np.float16)).to(DEV))
    for jj, j in enumerate(cats):
        x = tr[:, j].astype(np.float64)
        vals, cnt = np.unique(x[~np.isnan(x)], return_counts=True)
        keep = vals[cnt >= MIN_CNT]
        cards.append(len(keep) + 2)
        for Ad, Cd in zip(As, C):
            z = Ad[:, j].astype(np.float64)
            if len(keep):
                ii = np.clip(np.searchsorted(keep, z), 0, len(keep) - 1)
                code = np.where(keep[ii] == z, ii + 2, 1)
            else:
                code = np.ones(len(z), np.int64)
            Cd[:, jj] = np.where(np.isnan(z), 0, code)
    return X, [torch.from_numpy(c).to(DEV) for c in C], cards


class Data:
    def __init__(self, cfg):
        Z = np.load(HERE / "cache/prep.npz")
        self.n_all = len(Z["ev_item"])
        pad = lambda x, v: torch.from_numpy(np.concatenate([x, np.array([v], x.dtype)])).to(DEV)
        self.EV = dict(item=pad(Z["ev_item"], N_ITEMS), t=pad(Z["ev_t"], 10 ** 6), s=pad(Z["ev_s"], -1),
                       echo=pad(Z["ev_echo"], 0))
        self.HA_item = torch.from_numpy(Z["HA_item"]).to(DEV)
        self.HA_side = torch.from_numpy(Z["HA_side"]).to(DEV)
        Xi = np.concatenate([np.load(CACHE / "text.npy"), np.load(CACHE / "img.npy")], 1)
        self.Xi = torch.from_numpy(np.concatenate([Xi, np.zeros((1, Xi.shape[1]), Xi.dtype)])).to(DEV)   # fp16
        self.echo = cfg["echo"]
        self.keys = ("tr", "V8", "V", "TEST")
        xs, cs, self.cards = tab_tensors([Z[f"A_{k}"] for k in self.keys])
        self.R = {}
        for k, x, c in zip(self.keys, xs, cs):
            rid = Z[f"rid_{k}"]
            R = dict(i=self.EV["item"][torch.from_numpy(rid).to(DEV)], t=self.EV["t"][torch.from_numpy(rid).to(DEV)],
                     s=self.EV["s"][torch.from_numpy(rid).to(DEV)], b=torch.from_numpy(Z[f"b_{k}"]).to(DEV),
                     h=torch.from_numpy(Z[f"h_{k}"]).to(DEV), x=x, c=c, n=len(rid), rid=rid)
            self.R[k] = R
            R["cos"] = self.cos_feats(R)
        self.y = torch.from_numpy(Z["y_tr"]).to(DEV)
        self.t_tr = Z["t_tr"]
        self.n_num = xs[0].shape[1]
        self.n_cos = self.R["tr"]["cos"].shape[1]
        log("данные на карте; память ГБ", round(torch.cuda.memory_allocated() / 2 ** 30, 2),
            "сходства (train, среднее):", np.round(self.R["tr"]["cos"].float().mean(0).cpu().numpy(), 3).tolist())

    def seq(self, R, bi):
        """Входы последовательностей для строк bi набора R."""
        idx = R["b"][bi].long()                                   # события ленты: то же устройство, t' < t (prep.py)
        mask = idx < self.n_all
        et, tr = self.EV["t"][idx], R["t"][bi, None]
        dt = (tr - et).float()
        ek = dt > ECHO                                            # повтор пары виден, только если его окно закрылось
        if not self.echo:
            ek = torch.zeros_like(ek)
        e = self.EV["echo"][idx]
        L = idx.shape[1]
        pos = (torch.arange(L, device=DEV).float() / L).expand_as(dt)
        side = torch.stack([torch.log1p(dt.clamp(0, 5000)) / math.log(5001.0),
                            (self.EV["s"][idx] == R["s"][bi, None]).float(),
                            (ek & (e == 1)).float(), (ek & (e == 0)).float(), pos], -1) * mask[..., None]
        h = R["h"][bi].long()
        hitem = self.HA_item[h].long()
        return dict(feed=(self.EV["item"][idx].long(), side, mask),
                    hist=(hitem, self.HA_side[h], hitem < N_ITEMS))

    @torch.no_grad()
    def cos_feats(self, R):
        """Сходства векторов кандидата с лентой и историей (текст и фото отдельно): максимум и среднее; максимум по
        текстам у событий с видимым повтором пары; флаги «есть лента», «есть история». Меток нет."""
        out = []
        for s0 in range(0, R["n"], 4096):
            bi = torch.arange(s0, min(R["n"], s0 + 4096), device=DEV)
            S = self.seq(R, bi)
            q = self.Xi[R["i"][bi].long()].float()
            f = []
            for br in ("feed", "hist"):
                items, side, m = S[br]
                E = self.Xi[items].float()
                ct = torch.einsum("bd,bld->bl", q[:, :384], E[..., :384])
                ci = torch.einsum("bd,bld->bl", q[:, 384:], E[..., 384:])
                has = m.any(1).float()
                cnt = m.sum(1).clamp_min(1)
                for c in (ct, ci):
                    f += [torch.where(m, c, -2.0).max(1).values.clamp_min(-1) * has, (c * m).sum(1) / cnt]
                if br == "feed":
                    me = m & (side[..., 2] > 0)
                    f += [torch.where(me, ct, -2.0).max(1).values.clamp_min(-1) * me.any(1).float(), me.any(1).float()]
                f.append(has)
            out.append(torch.stack(f, 1))
        return torch.cat(out).half()

    def batch(self, R, bi):
        return dict(q=R["i"][bi].long(), x=R["x"][bi], c=R["c"][bi], cos=R["cos"][bi], seq=self.seq(R, bi))


class Net(nn.Module):
    def __init__(self, cfg, n_num, cards, n_cos):
        super().__init__()
        self.cfg = cfg
        self.proj = nn.Linear(896, DA)
        nn.init.normal_(self.proj.weight, std=20 / math.sqrt(896))      # входы — единичные векторы, компоненты ~0,05
        d = DA if cfg["q"] else 0
        if cfg["tab"]:
            self.embs = nn.ModuleList(nn.Embedding(k, min(6, k)) for k in cards)
            d += n_num + sum(min(6, k) for k in cards)
        if cfg["cos"]:
            d += n_cos
        self.br = [b for b in ("feed", "hist") if cfg[b]]
        self.side = nn.ModuleDict(dict(feed=nn.Linear(5, DA), hist=nn.Linear(2, DA)))
        self.att = nn.ModuleDict({b: nn.Sequential(nn.Linear(4 * DA, 64), nn.SiLU(), nn.Linear(64, 1)) for b in self.br})
        d += 2 * DA * len(self.br)
        self.mlp = nn.Sequential(nn.Linear(d, 256), nn.SiLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.SiLU(),
                                 nn.Dropout(0.1), nn.Linear(128, 1))

    def forward(self, P, B):
        q = P[B["q"]]
        parts = [q] if self.cfg["q"] else []
        if self.cfg["tab"]:
            parts += [B["x"]] + [e(B["c"][:, j]) for j, e in enumerate(self.embs)]
        if self.cfg["cos"]:
            parts.append(B["cos"])
        for br in self.br:
            items, side, mask = B["seq"][br]
            k = P[items] + self.side[br](side)
            qq = q.unsqueeze(1).expand_as(k)
            w = self.att[br](torch.cat([qq, k, qq - k, qq * k], -1)).squeeze(-1).float()
            w = torch.softmax(w.masked_fill(~mask, -1e4), 1) * mask
            v = (w.unsqueeze(-1) * k.float()).sum(1)
            parts += [v, v * q.float()]
        return self.mlp(torch.cat([p.float() for p in parts], 1)).squeeze(1)


@torch.no_grad()
def predict(net, D, R, idx=None):
    net.eval()
    idx = torch.arange(R["n"], device=DEV) if idx is None else idx
    out = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        P = net.proj(D.Xi)
        for s0 in range(0, len(idx), 16384):
            out.append(torch.sigmoid(net(P, D.batch(R, idx[s0:s0 + 16384])).float()))
    return torch.cat(out).cpu().numpy()


def train(cfg, D, tr_idx, epochs, seed, tail=None):
    """Обучение на строках tr_idx; tail — индексы хвоста train для выбора эпох (AUC после каждой эпохи)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = Net(cfg, D.n_num, D.cards, D.n_cos).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100))   # разгон 100 шагов, дальше постоянный
    lossf = nn.BCEWithLogitsLoss()
    R, n = D.R["tr"], len(tr_idx)
    curve = []
    for ep in range(epochs):
        net.train()
        t0 = time.time()
        perm = tr_idx[torch.randperm(n, device=DEV)]
        tot = torch.zeros((), device=DEV)
        for s0 in range(0, n, BATCH):
            bi = perm[s0:s0 + BATCH]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                P = net.proj(D.Xi)
                z = net(P, D.batch(R, bi))
            loss = lossf(z.float(), D.y[bi])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.detach() * len(bi)
        msg = dict(ep=ep + 1, loss=round(float(tot) / n, 5), sec=round(time.time() - t0, 1))
        if tail is not None:
            p = predict(net, D, R, tail)
            msg["tail_auc"] = round(float(roc_auc_score(D.y[tail].cpu().numpy(), p)), 5)
            curve.append(msg["tail_auc"])
        log(f"сид {seed}", msg, "пик памяти ГБ", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
    return net, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="full")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=None, help="без него — выбор на хвосте train из 1..emax")
    ap.add_argument("--emax", type=int, default=6)
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(4 / 12)
    cfg = VARIANTS[args.variant]
    out = HERE / args.variant
    (out / "seeds").mkdir(parents=True, exist_ok=True)
    D = Data(cfg)
    t_tr = torch.from_numpy(D.t_tr).to(DEV)
    info_path = out / "info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {"variant": cfg}
    E = args.epochs
    if E is None:
        fit_idx = torch.nonzero(t_tr < 2400).squeeze(1)
        tail = torch.nonzero(t_tr >= 2400).squeeze(1)
        assert len(tail) == 266478 and int(tail.min()) == len(fit_idx)          # хвост — последние строки mat_train
        _, curve = train(cfg, D, fit_idx, args.emax, 0, tail)
        E = int(np.argmax(curve)) + 1
        info["tail_curve"] = curve
        log("кривая хвоста", curve, "-> эпох", E)
    info["epochs"] = E
    all_idx = torch.arange(D.R["tr"]["n"], device=DEV)
    for seed in args.seeds:
        t0 = time.time()
        net, _ = train(cfg, D, all_idx, E, seed)
        for w in ("V8", "V", "TEST"):
            np.save(out / "seeds" / f"{w}_{seed}.npy", predict(net, D, D.R[w]))
        info.setdefault("sec_per_seed", {})[str(seed)] = round(time.time() - t0, 1)
        log("сид", seed, "готов", info["sec_per_seed"][str(seed)], "с")
        del net
        torch.cuda.empty_cache()
    for w in ("V8", "V", "TEST"):
        fs = sorted((out / "seeds").glob(f"{w}_*.npy"))
        p = np.mean([np.load(f) for f in fs], 0)
        m = pd.read_parquet(ROOT / "data/strict/stages/matrices/2a11a62f0764" / f"mat_{w}_eval.parquet", columns=["rid", "row_id"])
        assert np.array_equal(m.rid.values, D.R[w]["rid"])
        pd.DataFrame({"rid": m.rid.values, "row_id": m.row_id.values, "p": p.astype(np.float32)}).to_parquet(
            out / f"pred_{w}.parquet", index=False)
        info[f"seeds_{w}"] = [f.stem for f in fs]
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=1))
    log("записано", out, info)


if __name__ == "__main__":
    main()
