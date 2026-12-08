"""Предпоследний слой (128 чисел) нынешней сети nn/9bb6208b0a88 для train, V8, V, TEST; плюс кеш матриц в npy.

Входы сети готовятся prepare_inputs по обучающей матрице (как в predict_saved), но на процессоре, чтобы не держать
на карте всю матрицу; на карту идут только куски по 65536 строк. Сеть не обучается, веса только читаются.
Запуск: scratch/div/gpu.sh python scratch/div/local/emb.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.models import nn as mlp  # noqa: E402

torch.set_num_threads(3)
torch.backends.cuda.matmul.allow_tf32 = True
MAT = ROOT / "data/strict/stages/matrices/2a11a62f0764"
NN = ROOT / "data/strict/stages/nn/9bb6208b0a88/models"
OUT = Path(__file__).resolve().parent / "cache"
OUT.mkdir(exist_ok=True)
WINS = ["V8", "V", "TEST"]
# слой: pen — предпоследний (128), h1 — первый скрытый слой MLP (256); сиды через запятую
LAYER = sys.argv[1] if len(sys.argv) > 1 else "pen"
SEEDS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else list(range(8))
PFX = {"pen": "emb", "h1": "h1e"}[LAYER]
t0 = time.time()

if not (OUT / "feats.txt").exists():            # кеш матриц в npy для всех скриптов папки (один раз)
    tr = pd.read_parquet(MAT / "mat_train.parquet")
    feats = [c for c in tr.columns if c != "y"]
    np.save(OUT / "X_train.npy", tr[feats].to_numpy(np.float32))
    np.save(OUT / "y_train.npy", tr.y.to_numpy(np.int8))
    del tr
    for w in WINS:
        e = pd.read_parquet(MAT / f"mat_{w}_eval.parquet")
        np.save(OUT / f"X_{w}.npy", e[feats].to_numpy(np.float32))
        e[["rid", "row_id"]].to_parquet(OUT / f"meta_{w}.parquet", index=False)
        del e
    (OUT / "feats.txt").write_text("\n".join(feats))
# матрицы из кеша (npy, отображение в память, чтобы не держать лишних копий); кеш записан из MAT теми же колонками
feats =(OUT / "feats.txt").read_text().split("\n")
tr = pd.DataFrame(np.load(OUT / "X_train.npy", mmap_mode="r"), columns=feats, copy=False)
evs = {w: pd.DataFrame(np.load(OUT / f"X_{w}.npy", mmap_mode="r"), columns=feats, copy=False) for w in WINS}
print("кеш матриц", round(time.time() - t0), "с", flush=True)

ck0 = torch.load(NN / "seed0.pt", map_location="cpu")
trin, evin, cards = mlp.prepare_inputs(tr, [evs[w] for w in WINS], ck0["cfg"], device="cpu")
del tr, evs
print("входы", tuple(trin[0].shape), round(time.time() - t0), "с", flush=True)
sets = dict(train=trin, **dict(zip(WINS, evin)))


@torch.no_grad()
def penult(net, inp, chunk=65536):
    x, c = inp
    out = []
    for i in range(0, len(x), chunk):
        xb, cb = x[i:i + chunk].to("cuda").float(), c[i:i + chunk].to("cuda")
        x0 = torch.cat([xb] + [e(cb[:, j]) for j, e in enumerate(net.embs)], 1)
        h = x0
        for layer in net.cross:
            h = x0 * layer(h) + h
        out.append((net.mlp[:-1] if LAYER == "pen" else net.mlp[:3])(h).half().cpu())
    return torch.cat(out).numpy()


for s in SEEDS:
    ck = torch.load(NN / f"seed{s}.pt", map_location="cuda")
    assert ck["cards"] == [int(k) for k in cards]
    net = mlp.Net(ck["n_num"], ck["cards"], ck["cfg"]).to("cuda")
    net.load_state_dict(ck["state"])
    net.eval()
    # проверка: последний слой поверх предпоследнего даёт тот же прогноз, что и сохранённый pred_V8 сида не проверить
    # (там среднее), поэтому сверяем с прямым прогнозом сети
    for name, inp in sets.items():
        h = penult(net, inp)
        np.save(OUT / f"{PFX}{s}_{name}.npy", h)
        if name == "V8" and LAYER == "pen":
            with torch.no_grad():
                z = torch.sigmoid(net.mlp[-1](torch.from_numpy(h).cuda().float()).squeeze(1)).cpu().numpy()
            p = mlp.predict(net, (inp[0].cuda(), inp[1].cuda()))
            print(f"сид {s}: расхождение прогноза через предпоследний слой {np.abs(z - p).max():.2e}", flush=True)
    del net
    torch.cuda.empty_cache()
    print("сид", s, round(time.time() - t0), "с", flush=True)
