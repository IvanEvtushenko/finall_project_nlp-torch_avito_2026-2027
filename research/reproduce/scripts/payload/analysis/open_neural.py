"""Chronological tabular MLP, DCN-v2 and candidate-aware neural click experiments.

First run open_neural_prepare.py. This program requires torch, numpy and scikit-learn.
T3 fixes the epoch for V and TEST before the new window is evaluated.
"""
import argparse
import csv
import copy
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/research_cache/open_neural"
INPUTS = CACHE
RESULTS = ROOT / "results"
BATCH = 2048
THREADS = 2


@dataclass(frozen=True)
class Recipe:
    features: str
    cross: bool = False
    attention: bool = False
    width: int = 72
    dropout: float = .12
    rate: float = .0015
    use_item_id: bool = True
    epochs: int = 6
    ema: float = 0.
    match_daypart: float = 1.
    warmup: bool = False
    auxiliary: float = 0.


RECIPES = {
    "mlp": Recipe("base"),
    "mlp_extra": Recipe("extra"),
    "cross": Recipe("extra", cross=True),
    "din_cross": Recipe("extra", cross=True, attention=True, width=80, rate=.0012),
    "ema_no_id": Recipe("extra", cross=True, attention=True, width=96, dropout=.23, rate=.00075, ema=.975, use_item_id=False, epochs=8),
    "daypart_no_id": Recipe("extra", cross=True, attention=True, width=96, dropout=.23, rate=.00075, ema=.975, match_daypart=3., use_item_id=False, epochs=8),
    "cross_no_id": Recipe("extra", cross=True, width=72, dropout=.12, rate=.0015, use_item_id=False, epochs=8),
    "joint_no_id": Recipe("open", cross=True, width=80, dropout=.18, rate=.0011, ema=.97, use_item_id=False, epochs=8),
    "joint_attention": Recipe("open", cross=True, attention=True, width=96, dropout=.20, rate=.0011, ema=.97, use_item_id=False, epochs=8),
    "joint_shifts": Recipe("open", cross=True, attention=True, width=96, dropout=.23, rate=.00075, ema=.975, match_daypart=3., use_item_id=False, epochs=8),
    "joint_control": Recipe("extra", cross=True, attention=True, width=96, dropout=.20, rate=.0011, ema=.97, use_item_id=False, epochs=8),
    "semantic": Recipe("semantic", cross=True, attention=True, width=96, dropout=.20, rate=.0011, ema=.97, use_item_id=False, epochs=7),
    "semantic_warm": Recipe("semantic", cross=True, attention=True, width=96, dropout=.20, rate=.0011, ema=.97, use_item_id=False, epochs=7, warmup=True),
    "semantic_aux": Recipe("semantic", cross=True, attention=True, width=96, dropout=.20, rate=.0011, ema=.97, use_item_id=False, epochs=7, warmup=True, auxiliary=.28),
    "din_no_id": Recipe("extra", cross=True, attention=True, width=80, rate=.0012, use_item_id=False),
}
ALL_EXTRA_START = "hist_price_n"


def tensor(path):
    return torch.from_numpy(np.load(INPUTS / path))


def training_inputs(recipe, train):
    cols = json.loads((INPUTS / "columns.json").read_text())
    raw = np.load(INPUTS / "numeric.npy", mmap_mode="r")
    names = list(cols["numeric"])
    sources = {n:(raw,j) for j,n in enumerate(names)}
    if recipe.features in ("open","semantic"):
        new = np.load(INPUTS / "novel.npy", mmap_mode="r")
        new_names = json.loads((INPUTS / "novel.json").read_text())
        names.extend(new_names)
        sources.update({n:(new,j) for j,n in enumerate(new_names)})
    if recipe.features == "semantic":
        matrix = np.load(INPUTS / "semantic.npy", mmap_mode="r")
        sem_names = json.loads((INPUTS / "semantic.json").read_text())
        names.extend(sem_names)
        sources.update({n:(matrix,j) for j,n in enumerate(sem_names)})
    if recipe.features == "base":
        names = names[:names.index(ALL_EXTRA_START)]
    rng = np.random.default_rng(311)
    sample = rng.choice(train, min(len(train), 60000), replace=False)
    # Right and left empirical ranks are averaged so repeated counts have one stable value.
    compact = recipe.features in ("open","semantic") or recipe == RECIPES["joint_control"]
    x = np.empty((len(raw), 3 * len(names)), dtype=np.float16 if compact else np.float32)
    for j, field in enumerate(names):
        source, column = sources[field]
        values = source[:,column]
        good = np.isfinite(values)
        fit = values[sample]
        fit = np.sort(fit[np.isfinite(fit)])
        if len(fit) == 0:
            x[:, 3*j:3*j + 3] = 0
            continue
        limits = np.quantile(fit, [0.02, .50, .98])
        scale = max(float(limits[2] - limits[0]), 1e-5)
        filled = np.where(good, values, limits[1]).astype(np.float32)
        x[:, 3*j] = np.clip(np.arcsinh((filled - limits[1]) / scale * 4), -6, 6)
        quants = np.quantile(fit, np.linspace(0, 1, 257)).astype(np.float32)
        left = np.searchsorted(quants, filled, side="left")
        right = np.searchsorted(quants, filled, side="right")
        x[:, 3*j+1] = np.where(good, (left + right) / 257 - 1, 0)
        x[:, 3*j+2] = ~good
    raw_cat = np.load(INPUTS / "categories.npy", mmap_mode="r")
    names_cat = cols["categorical"]
    indices = [i for i, n in enumerate(names_cat) if n != "item_id" or recipe.use_item_id]
    cat = np.zeros((len(raw_cat), len(indices)), dtype=np.int32)
    offset = 0
    for pos, index in enumerate(indices):
        v = raw_cat[:, index]
        counts = np.bincount(v[train], minlength=int(v.max()) + 1)
        frequent = counts >= (3 if names_cat[index] == "item_id" else 2)
        mapping = np.zeros(len(counts), dtype=np.int32)
        # Assign vocabulary slots in training-first-occurrence order. This matters
        # when T0 rows are appended after the forensic evaluation projections.
        train_values, first = np.unique(v[train], return_index=True)
        seen = train_values[np.argsort(first)]
        seen = seen[frequent[seen]]
        mapping[seen] = np.arange(1, len(seen) + 1)
        cat[:, pos] = offset + mapping[v]
        offset += frequent.sum() + 1
    return torch.from_numpy(x), torch.from_numpy(cat), int(offset)


class ClickModel(nn.Module):
    def __init__(self, recipe, n_numeric, n_category, vocab):
        super().__init__()
        self.recipe = recipe
        self.embedding = nn.Embedding(vocab, 5)
        nn.init.normal_(self.embedding.weight, std=.12)
        input_width = n_numeric + n_category * 5
        if recipe.attention:
            content_width = np.load(INPUTS / "item_content.npy", mmap_mode="r").shape[1]
            self.item_text_image = nn.Embedding.from_pretrained(tensor("item_content.npy"), freeze=True)
            self.content = nn.Linear(content_width, 16)
            self.attention = nn.Sequential(nn.Linear(16 * 3 + 2, 16), nn.SiLU(), nn.Linear(16, 1))
            self.register_buffer("ranks", torch.linspace(0., 1., 8)[None, :, None])
            input_width += 48
        if recipe.cross:
            # DCN-v2 low-rank cross: x[j+1] = x[j] + x[0] * (U(V(x[j])) + bias).
            self.crosses = nn.ModuleList([
                nn.Sequential(nn.Linear(input_width, 12, bias=False), nn.Linear(12, input_width))
                for _ in range(2)
            ])
            for layer in self.crosses:
                nn.init.zeros_(layer[1].bias)
        self.head = nn.Sequential(nn.Linear(input_width, recipe.width),
                                  nn.LayerNorm(recipe.width), nn.SiLU(), nn.Dropout(recipe.dropout),
                                  nn.Linear(recipe.width, 40), nn.LayerNorm(40),
                                  nn.SiLU(), nn.Dropout(recipe.dropout), nn.Linear(40, 1))
        if recipe.auxiliary:
            self.auxiliary_head = nn.Linear(40, 3)
        self.wide = nn.Linear(input_width, 1)
        nn.init.zeros_(self.wide.weight)
        nn.init.constant_(self.wide.bias, -2.2)

    def forward(self, num, cat, item=None, history=None, age=None):
        pieces = [num, self.embedding(cat).flatten(start_dim=1)]
        if self.recipe.attention:
            cand = torch.tanh(self.content(self.item_text_image(item)))
            past = torch.tanh(self.content(self.item_text_image(history)))
            q = cand.unsqueeze(1).expand_as(past)
            features = torch.cat([past, q * past, q - past, age.unsqueeze(2),
                                  self.ranks.expand(len(item), -1, -1)], dim=2)
            scores = self.attention(features).squeeze(2)
            valid = history.ne(0)
            weights = torch.softmax(scores.masked_fill(~valid, -1e4), dim=1) * valid
            profile = (weights.unsqueeze(2) * past).sum(dim=1)
            pieces += [cand, profile, cand * profile]
        x0 = torch.cat(pieces, dim=1)
        hidden = x0
        if self.recipe.cross:
            for cross in self.crosses:
                hidden = hidden + x0 * cross(hidden)
        if self.recipe.auxiliary and self.training:
            rep = self.head[:-1](hidden)
            return (self.head[-1](rep) + self.wide(x0)).squeeze(1), self.auxiliary_head(rep)
        return (self.head(hidden) + self.wide(x0)).squeeze(1)


def atomic_npz(path, **values):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tmp:
        np.savez(tmp, **values)
    os.replace(tmp.name, path)


def append_csv(path, row):
    existed = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not existed:
            writer.writeheader()
        writer.writerow(row)


def fit(name, fold, seed):
    global INPUTS
    INPUTS = CACHE / "refit" if fold == "TEST" else CACHE
    recipe = RECIPES[name]
    if recipe.features == "semantic":
        INPUTS = CACHE / "warm"
    outputs = CACHE / f"{fold}_{name}_{seed}.npz"
    record_path = outputs.with_suffix(".json")
    if record_path.exists() and outputs.exists():
        print("cached", fold, name, seed, flush=True)
        return
    torch.manual_seed(seed)
    torch.set_num_threads(THREADS)
    rng = np.random.default_rng(seed)
    train_prefix = "warmtrain" if recipe.warmup else "train"
    train = np.load(INPUTS / f"{train_prefix}_{fold}.npy")
    val = np.load(INPUTS / f"held_{fold}.npy")
    y = tensor("labels.npy")
    x, cats, vocab = training_inputs(recipe, train)
    model = ClickModel(recipe, x.shape[1], cats.shape[1], vocab)
    targets = tensor("aux_targets.npy") if recipe.auxiliary else None
    if targets is not None:
        cut = {"T3":2400,"V":2880,"TEST":3840}[fold]
        mature = tensor("time_minute.npy") < cut - 4
        assert np.all(tensor("time_minute.npy")[train].numpy() < cut)
    extra = []
    if recipe.attention:
        extra = [tensor("candidate.npy"), tensor("history.npy"), tensor("history_age.npy").float()]
    def forward(ix, network):
        return network(x[ix].float(), cats[ix], *(a[ix] for a in extra))

    averaged = copy.deepcopy(model).eval() if recipe.ema else None
    if averaged is not None:
        avg_params = [w for w in averaged.parameters() if w.requires_grad]
        student_params = [w for w in model.parameters() if w.requires_grad]
        for param in averaged.parameters():
            param.requires_grad_(False)
        assert len(avg_params) == len(student_params)
    if recipe.match_daypart > 1:
        cols = json.loads((INPUTS / "columns.json").read_text())["numeric"]
        evening = np.load(INPUTS / "numeric.npy", mmap_mode="r")[:, cols.index("hour")] >= 16
        same_daypart = evening == (fold in ["T3", "TEST"])
        weights = torch.from_numpy(np.where(same_daypart, recipe.match_daypart, 1).astype(np.float32))
    else:
        weights = None
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe.rate, weight_decay=.003)
    best = None
    best_auc = -1
    best_epoch = 0
    start = perf_counter()
    if fold == "T3":
        limit = recipe.epochs
    else:
        selected = json.loads((CACHE / f"T3_{name}_{seed}.json").read_text())
        limit = selected["epoch"]
    for epoch in range(1, limit + 1):
        model.train()
        order = rng.permutation(train)
        for group in range(0, len(train), BATCH):
            ix = torch.from_numpy(order[group:group+BATCH].astype(np.int64))
            pred = forward(ix, model)
            if targets is not None:
                pred, auxiliary_pred = pred
            if weights is None:
                loss = F.binary_cross_entropy_with_logits(pred, y[ix])
            else:
                w = weights[ix]
                loss = F.binary_cross_entropy_with_logits(pred, y[ix], weight=w) / w.mean()
            if targets is not None:
                valid = mature[ix]
                if torch.any(valid):
                    loss = loss + recipe.auxiliary * F.binary_cross_entropy_with_logits(
                        auxiliary_pred[valid], targets[ix][valid])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5)
            optimizer.step()
            if averaged is not None:
                with torch.no_grad():
                    torch._foreach_lerp_(avg_params, student_params, 1. - recipe.ema)
        if fold != "T3" and epoch < limit:
            continue
        model.eval()
        network = averaged if averaged is not None else model
        with torch.no_grad():
            scores = np.concatenate([
                torch.sigmoid(forward(torch.from_numpy(val[j:j+BATCH].astype(np.int64)), network)).numpy()
                for j in range(0, len(val), BATCH)
            ])
        if fold == "TEST":
            best = scores
            best_epoch = epoch
            break
        labels = y[val].numpy()
        auc = float(roc_auc_score(labels, scores))
        print(f"{fold} {name} seed {seed} epoch {epoch} AUC {auc:.6f} seconds {perf_counter()-start:.1f}", flush=True)
        append_csv(RESULTS / "open_neural_epochs.csv", {"fold":fold,"case":name,"seed":seed,"epoch":epoch,
                                                       "auc":auc, "logloss":float(log_loss(labels, scores))})
        if auc > best_auc:
            best_auc, best_epoch, best = auc, epoch, scores
        if fold == "T3" and epoch - best_epoch >= 2:
            break
    assert best is not None and np.isfinite(best).all()
    atomic_npz(outputs, prediction=best)
    if fold == "TEST":
        checkpoint = {
            "recipe":asdict(recipe), "seed":seed, "epoch":best_epoch,
            "columns":json.loads((INPUTS / "columns.json").read_text()),
            "state_dict":network.state_dict(), "input_width":x.shape[1], "vocab":vocab,
        }
        with tempfile.NamedTemporaryFile(dir=CACHE, suffix=".pt", delete=False) as tmp:
            torch.save(checkpoint, tmp)
        os.replace(tmp.name, outputs.with_suffix(".pt"))
    record = {"fold":fold, "case":name, "seed":seed, "epoch":best_epoch,
              "auc":None if fold=="TEST" else best_auc,
              "logloss":None if fold=="TEST" else float(log_loss(y[val].numpy(), best)),
              "rows":len(val), "train_rows":len(train),"seconds":round(perf_counter()-start,1),
              "prediction":str(outputs.relative_to(ROOT))}
    append_csv(RESULTS / "open_neural_scores.csv", record)
    record_path.write_text(json.dumps({**record, "recipe":asdict(recipe)}, indent=2))
    print("SAVED", record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=list(RECIPES), default=list(RECIPES))
    parser.add_argument("--folds", nargs="+", choices=["T3","V","TEST"], default=["T3","V"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    args = parser.parse_args()
    for window in args.folds:
        for case in args.cases:
            for s in args.seeds:
                fit(case, window, s)
