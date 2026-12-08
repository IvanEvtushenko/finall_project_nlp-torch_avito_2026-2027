"""Табличная нейросеть на PyTorch для прогноза клика по показу.

Вход — таблицы pandas с одинаковыми колонками: обучающая и одна или несколько таблиц, для которых нужен прогноз.
Колонки с окончанием `_code` считаются категориями, остальные — числами (пропуски допустимы).

Как устроена сеть:
  * каждое число подаётся тремя каналами: signed log1p со стандартизацией, эмпирический ранг в [-1, 1]
    и флаг пропуска. Первый канал сохраняет масштаб, второй устойчив к тяжёлым хвостам счётчиков, третий
    отличает «нет данных» от нуля;
  * категории получают эмбеддинги; редкие и новые значения делят один общий код;
  * два cross-слоя (DCN-V2) с матрицей низкого ранга явно строят попарные произведения признаков,
    затем MLP из двух слоёв.

Правила проверки соблюдаются так: все статистики входов (среднее, разброс, ранги, словари категорий)
считаются только по обучающим строкам; число эпох фиксировано, ранней остановки и подбора чего-либо
по проверочным меткам нет.

Пример:
    from src.models import nn as mlp
    preds = mlp.fit_predict(X_train, y_train, [X_v8, X_v], seeds=(0, 1, 2))   # preds[сид][таблица]
"""
import math

import numpy as np
import pandas as pd
import torch
from torch import nn

# Все настройки в одном месте. Конфигурация (d4 в scratch/geo/nn.py) выбрана сравнением готовых вариантов
# по AUC на вечере 20.10 (внутри train) и на val: MLP, MLP + cross-слои полного и низкого ранга, сильная
# регуляризация, 2–8 эпох.
CONFIG = dict(
    min_count=20,     # значение категории реже этого в обучении получает общий код «редкое»
    emb=6,            # размер эмбеддинга категории (не больше числа её значений)
    cross=2,          # число cross-слоёв
    rank=16,          # ранг матрицы cross-слоя
    width=256,        # ширина первого слоя MLP, второй вдвое уже
    depth=2,          # число скрытых слоёв MLP
    drop=0.1,         # dropout в MLP
    lr=2e-3,          # пик скорости обучения в расписании OneCycle
    wd=1e-5,          # weight decay в AdamW
    epochs=4,         # фиксировано: ранней остановки нет
    batch=4096,
    clip=5.0,         # обрезка стандартизованного канала, чтобы выбросы не раскачивали обучение
)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def split_columns(X):
    """Категории — колонки с окончанием `_code`, остальное — числа."""
    cats = [c for c in X.columns if c.endswith("_code")]
    return [c for c in X.columns if c not in cats], cats


@torch.no_grad()
def prepare_inputs(X_train, X_evals, cfg=CONFIG, device=DEVICE):
    """Превратить таблицы в тензоры сети.

    Возвращает (train, evals, cards): train и каждый элемент evals — пара (числа float16 [n, 3p], коды int64 [n, k]),
    cards — размеры словарей категорий. Статистики берутся только из X_train и затем применяются ко всем таблицам.
    """
    nums, cats = split_columns(X_train)
    frames = [X_train] + list(X_evals)

    # Числа: три канала на колонку. Считаем на карте по одной колонке, чтобы не держать лишних копий.
    A = [torch.from_numpy(f[nums].to_numpy(np.float32)).to(device) for f in frames]
    Xs = [torch.zeros((a.shape[0], 3 * len(nums)), dtype=torch.float16, device=device) for a in A]
    for j in range(len(nums)):
        col = [a[:, j] for a in A]
        known = col[0][~torch.isnan(col[0])]
        if known.numel() == 0:                         # в обучении колонка пустая: остаётся только флаг пропуска
            mu, sd, srt = 0.0, 1.0, None
        else:
            s = torch.sign(known) * torch.log1p(known.abs())
            mu, sd = s.mean(), (s.std().clamp_min(1e-6) if known.numel() > 1 else 1.0)
            srt = torch.sort(known).values
        for x, out in zip(col, Xs):
            miss = torch.isnan(x)
            val = ((torch.sign(x) * torch.log1p(x.abs()) - mu) / sd).clamp(-cfg["clip"], cfg["clip"])
            if srt is None:
                rnk = torch.zeros_like(x)
            else:                                      # доля обучающих значений ниже x, ничьи — посередине
                xs = torch.where(miss, torch.zeros_like(x), x)
                lo, hi = torch.searchsorted(srt, xs), torch.searchsorted(srt, xs, right=True)
                rnk = (lo + hi).float() / srt.numel() - 1.0
            out[:, 3 * j] = torch.where(miss, 0.0, val).half()
            out[:, 3 * j + 1] = torch.where(miss, 0.0, rnk).half()
            out[:, 3 * j + 2] = miss.half()
    del A

    # Категории: 0 — пропуск, 1 — редкое или не встречавшееся в обучении, 2.. — частые значения из обучения.
    Cs, cards = [np.zeros((len(f), len(cats)), np.int64) for f in frames], []
    for j, c in enumerate(cats):
        x = X_train[c].to_numpy(np.float64)
        vals, cnt = np.unique(x[~np.isnan(x)], return_counts=True)
        keep = vals[cnt >= cfg["min_count"]]
        cards.append(len(keep) + 2)
        for f, C in zip(frames, Cs):
            z = f[c].to_numpy(np.float64)
            if len(keep):
                i = np.clip(np.searchsorted(keep, z), 0, len(keep) - 1)
                code = np.where(keep[i] == z, i + 2, 1)
            else:
                code = np.ones(len(z), np.int64)
            C[:, j] = np.where(np.isnan(z), 0, code)
    pairs = [(x, torch.from_numpy(C).to(device)) for x, C in zip(Xs, Cs)]
    return pairs[0], pairs[1:], cards


class Net(nn.Module):
    """Эмбеддинги категорий + cross-слои DCN-V2 низкого ранга + MLP; на выходе логит клика."""

    def __init__(self, n_num, cards, cfg=CONFIG):
        super().__init__()
        self.embs = nn.ModuleList(nn.Embedding(k, min(cfg["emb"], k)) for k in cards)
        d = n_num + sum(min(cfg["emb"], k) for k in cards)
        r = cfg["rank"]
        # Cross-слой: x_{l+1} = x0 * (U V^T x_l + b) + x_l, то есть явные попарные взаимодействия с исходным входом.
        self.cross = nn.ModuleList(nn.Sequential(nn.Linear(d, r, bias=False), nn.Linear(r, d))
                                   for _ in range(cfg["cross"]))
        for m in self.cross.modules():                # на старте cross-слои почти не меняют вход
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)
        layers, h = [], d
        for i in range(cfg["depth"]):
            w = max(cfg["width"] >> i, 32)
            layers += [nn.Linear(h, w), nn.SiLU(), nn.Dropout(cfg["drop"])]
            h = w
        self.mlp = nn.Sequential(*layers, nn.Linear(h, 1))

    def forward(self, x, c):
        x0 = torch.cat([x] + [e(c[:, j]) for j, e in enumerate(self.embs)], 1)
        x = x0
        for layer in self.cross:
            x = x0 * layer(x) + x
        return self.mlp(x).squeeze(1)


def train(inputs, y, cards, seed, cfg=CONFIG):
    """Обучить одну сеть на (числа, коды) и метках y; фиксированное число эпох, расписание OneCycle."""
    x, c = inputs
    torch.manual_seed(seed)
    net = Net(x.shape[1], cards, cfg).to(x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    y = torch.as_tensor(np.asarray(y, np.float32), device=x.device)
    n, bs = len(y), cfg["batch"]
    steps = math.ceil(n / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps * cfg["epochs"],
                                                pct_start=0.1)
    lossf = nn.BCEWithLogitsLoss()
    use_bf16 = x.device.type == "cuda"
    for _ in range(cfg["epochs"]):
        net.train()
        perm = torch.randperm(n, device=x.device)
        for i in range(steps):
            b = perm[i * bs:(i + 1) * bs]
            with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                z = net(x[b].float(), c[b])
            loss = lossf(z.float(), y[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    return net


@torch.no_grad()
def predict(net, inputs, chunk=65536):
    """Вероятность клика для (числа, коды), по кускам, чтобы не упираться в память карты."""
    x, c = inputs
    net.eval()
    out = [torch.sigmoid(net(x[i:i + chunk].float(), c[i:i + chunk]).float()) for i in range(0, len(x), chunk)]
    return torch.cat(out).cpu().numpy().astype(np.float32)


def fit_predict(X_train, y_train, X_evals, seeds=(0,), cfg=CONFIG, device=DEVICE):
    """Подготовить входы по X_train один раз, обучить по сети на каждый сид.

    Возвращает список по сидам, в каждом — список прогнозов для таблиц X_evals.
    """
    tr, evs, cards = prepare_inputs(X_train, X_evals, cfg, device)
    out = []
    for seed in seeds:
        net = train(tr, y_train, cards, seed, cfg)
        out.append([predict(net, e) for e in evs])
        del net
    del tr, evs
    if device == "cuda":
        torch.cuda.empty_cache()
    return out
