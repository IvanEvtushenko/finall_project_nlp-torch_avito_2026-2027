"""Признаки в геометрии test.

Блок [b0, b1): метки известны только у строк с t < b0 (и только у сессий, которые закончились до b0),
показы видны строго до текущей минуты, состав текущего запроса виден целиком.
Так устроен настоящий test: b0 = 16:00 третьего дня, метки train и val известны целиком, меток test нет.

Отличие от src/features.py: там обучающие строки видят только метки, «открытые» следующей сессией устройства
(около 0,29 меток), а строки val и test видят все метки до границы файла. Здесь обучающие строки считаются
так же, как строки test.

Кеш стенда (build_cache.py) должен быть собран: отсюда берутся base.parquet и labels.parquet.
Перенесено из scratch/geo/geo.py; пути CACHE и OUT выставляет pipeline.py из конфига. Отличие от scratch/geo одно:
метка до cut доступна, если сессия закончилась до cut по строкам до начала блока (ended_before), а не по всей ленте.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = None       # кеш стенда (paths.cache), выставляет pipeline.configure
OUT = None         # кеш признаков по блокам (paths.feats/FEATS_VERSION), выставляет pipeline.configure
# Версия логики признаков: входит в путь кеша признаков и в отпечаток этапа matrices.
# v1 — как в scratch/geo (конец сессии по всей ленте); v2 — конец сессии по строкам до начала блока (ended_before).
FEATS_VERSION = "v2"
TB = 8192         # множитель времени в составном ключе: t < 4320 < TB
DAY = 1440
BLOCK = 480        # длина блока в минутах, как у test
ECHO = 4           # повтор пары за 1..ECHO минут считаем суррогатом клика
PRIOR = 0.095      # доля кликов в train: запасная априорная оценка, когда у блока ещё нет ни одной метки
T0 = time.time()


def log(*args):
    print(f"[{time.time() - T0:6.1f}s]", *args, flush=True)


# ----------------------------------------------------------------- ключ с быстрыми суммами по прошлому
class Key:
    """Строки, отсортированные по (ключ, минута): суммы и последние события на любом отрезке времени ключа."""

    def __init__(self, key, t):
        self.key = np.asarray(key, dtype=np.int64)
        comp = self.key * TB + np.asarray(t, dtype=np.int64)
        self.order = np.argsort(comp, kind="stable")
        self.sorted = comp[self.order]
        self.ts = (self.sorted % TB).astype(np.int32)
        self.ks = self.sorted // TB

    def cs(self, values):
        """Накопленная сумма значений в порядке ключа (с ведущим нулём)."""
        v = np.asarray(values, dtype=np.float64)[self.order]
        return np.concatenate([[0.0], np.cumsum(v)])

    def pos(self, tq, rows=None):
        """Сколько строк стоит раньше (ключ строки, минута tq)."""
        k = self.key if rows is None else self.key[rows]
        tq = np.clip(np.asarray(tq, dtype=np.int64), 0, TB - 1)
        return np.searchsorted(self.sorted, k * TB + tq, side="left")

    def wsum(self, cs, lo, hi, rows=None):
        """Сумма по строкам того же ключа с lo <= t' < hi."""
        return cs[self.pos(hi, rows)] - cs[self.pos(lo, rows)]

    def last(self, mask):
        m = np.asarray(mask, dtype=bool)[self.order]
        return np.maximum.accumulate(np.where(m, np.arange(len(m)), -1))

    def last_t(self, last, hi, rows=None):
        """Минута последней отмеченной строки того же ключа с t' < hi (NaN, если такой нет)."""
        k = self.key if rows is None else self.key[rows]
        p = self.pos(hi, rows) - 1
        j = np.where(p >= 0, last[np.maximum(p, 0)], -1)
        jj = np.maximum(j, 0)
        ok = (j >= 0) & (self.ks[jj] == k)
        return np.where(ok, self.ts[jj], np.nan)

    def next_t(self, lo, rows=None):
        """Минута первой строки того же ключа с t' >= lo (NaN, если такой нет)."""
        k = self.key if rows is None else self.key[rows]
        p = self.pos(lo, rows)
        pp = np.minimum(p, len(self.sorted) - 1)
        ok = (p < len(self.sorted)) & (self.ks[pp] == k)
        return np.where(ok, self.ts[pp], np.nan)


def code(*cols):
    """Плотный код набора колонок."""
    if len(cols) == 1:
        return pd.factorize(cols[0])[0].astype(np.int64)
    return pd.MultiIndex.from_arrays(cols).factorize()[0].astype(np.int64)


# ----------------------------------------------------------------- данные
def load():
    """Все строки train+val+test в порядке rid; y = NaN у test."""
    a = pd.read_parquet(CACHE / "base.parquet")
    lab = pd.read_parquet(CACHE / "labels.parquet").set_index("rid").clicked
    a["y"] = lab.reindex(a.rid).to_numpy(dtype="float32")
    assert (a.rid.values == np.arange(len(a))).all()
    for c in ("subcategory_code", "brand_code"):
        a[c] = a[c].fillna(-1)
    a["ui"] = code(a.u.values, a.i.values)
    a["uc"] = code(a.u.values, a.cat.values)
    a["us"] = code(a.u.values, a.subcategory_code.values)
    a["ub"] = code(a.u.values, a.brand_code.values)
    a["sub"] = code(a.subcategory_code.values)
    a["brand"] = code(a.brand_code.values, a.cat.values)
    g = a.groupby("s").t
    a["s_start"] = g.transform("min").astype(np.int32)
    a["s_end"] = g.transform("max").astype(np.int32)
    return a


def make_keys(a, names=("u", "ui", "s", "uc", "us", "ub", "i", "sub", "brand")):
    return {nm: Key(a[nm].values, a.t.values) for nm in names}


# ----------------------------------------------------------------- лента показов (от блока не зависит)
def stream(a, keys):
    """Признаки по показам из строго более ранних минут и по составу текущего запроса. Меток здесь нет."""
    t = a.t.values
    ones = np.ones(len(a))
    F = {}
    c1 = {nm: K.cs(ones) for nm, K in keys.items()}
    last1 = {nm: K.last(ones) for nm, K in keys.items()}
    for nm in ("u", "ui", "s", "uc", "us", "ub", "i"):
        K = keys[nm]
        F[f"{nm}_before"] = K.wsum(c1[nm], 0, t)
        F[f"{nm}_dt_prev"] = t - K.last_t(last1[nm], t)
    for nm, windows in (("u", (5, 60, BLOCK)), ("i", (60, BLOCK, DAY)), ("ui", (5, 60)), ("s", (5,)), ("uc", (60,))):
        for w in windows:
            F[f"{nm}_w{w}"] = keys[nm].wsum(c1[nm], t - w, t)
    F["i_w60_share"] = F["i_w60"] / np.maximum(F["i_wDAY"] if "i_wDAY" in F else F[f"i_w{DAY}"], 1)

    # текущий запрос
    g = a.groupby("r", sort=False)
    F["req_n"] = g.rid.transform("size").values
    F["req_ncat"] = g.cat.transform("nunique").values
    F["req_nsub"] = g["sub"].transform("nunique").values
    lp = np.log1p(a.price.clip(lower=0).fillna(0))
    F["req_price_rel"] = (lp - lp.groupby(a.r).transform("mean")).values
    F["req_price_rank"] = lp.groupby(a.r).rank(pct=True).values
    F["req_same_cat"] = a.groupby(["r", "cat"], sort=False).rid.transform("size").values / F["req_n"]
    F["req_item_dup"] = a.groupby(["r", "i"], sort=False).rid.transform("size").values
    F["req_new_pairs"] = pd.Series(F["ui_before"] == 0).groupby(a.r.values).transform("mean").values
    F["req_i_before_mean"] = pd.Series(np.log1p(F["i_before"])).groupby(a.r.values).transform("mean").values
    F["req_i_before_rel"] = np.log1p(F["i_before"]) - F["req_i_before_mean"]

    # сессия и устройство
    rq = a.drop_duplicates("r")[["r", "s", "t"]]
    Kr = Key(rq.s.values, rq.t.values)
    rq_before = pd.Series(Kr.wsum(Kr.cs(np.ones(len(rq))), 0, rq.t.values), index=rq.r.values)
    F["s_req_before"] = rq_before.reindex(a.r.values).values
    F["s_age"] = t - a.s_start.values
    F["u_age"] = t - a.groupby("u").t.transform("min").values
    ss = a.drop_duplicates("s")[["s", "u", "s_start"]]
    Ks = Key(ss.u.values, ss.s_start.values)
    sess_before = pd.Series(Ks.wsum(Ks.cs(np.ones(len(ss))), 0, ss.s_start.values), index=ss.s.values)
    F["u_sess_before"] = sess_before.reindex(a.s.values).values
    F["u_gap_sess"] = a.s_start.values - keys["u"].last_t(last1["u"], a.s_start.values)
    F["u_rows_per_sess"] = F["u_before"] / np.maximum(F["u_sess_before"] + (F["s_before"] > 0), 1)

    # предыдущая наблюдаемая минута сессии и пары
    for nm in ("s", "ui"):
        m = a.assign(req_n=F["req_n"]).groupby([nm, "t"], sort=True).agg(
            rows=("rid", "size"), reqs=("r", "nunique"), rmin=("req_n", "min"), rmax=("req_n", "max")).reset_index()
        prev = m.groupby(nm, sort=False)[["rows", "reqs", "rmin", "rmax"]].shift()
        prev.columns = [f"{nm}_pm_{c}" for c in prev.columns]
        m = pd.concat([m[[nm, "t"]], prev], axis=1)
        j = a[[nm, "t"]].merge(m, on=[nm, "t"], how="left", sort=False)
        for c in prev.columns:
            F[c] = j[c].values
    prev_s = a[["ui", "t", "s"]].drop_duplicates(["ui", "t"], keep="last").sort_values(["ui", "t"])
    prev_s["ps"] = prev_s.groupby("ui", sort=False).s.shift()
    j = a[["ui", "t", "s"]].merge(prev_s[["ui", "t", "ps"]], on=["ui", "t"], how="left", sort=False)
    F["ui_prev_same_s"] = np.where(j.ps.isna(), np.nan, (j.ps.values == j.s.values).astype(float))

    # суррогаты клика у прошлых строк: повтор пары за 1..ECHO минут и повтор в ту же минуту
    Kui = keys["ui"]
    nxt = Kui.next_t(t + 1)
    echo = ((nxt - t) <= ECHO).astype(float)                      # NaN -> False
    same_min = Kui.wsum(c1["ui"], t, t + 1)
    dup = (same_min > F["req_item_dup"]).astype(float)            # пара в ту же минуту в другом запросе
    single = (F["req_n"] == 1).astype(float)
    for nm in ("u", "s", "i", "uc"):
        K = keys[nm]
        mat = K.wsum(c1[nm], 0, t - ECHO)                         # строки, у которых окно повтора уже закрылось
        e = K.wsum(K.cs(echo), 0, t - ECHO)
        d = K.wsum(K.cs(dup), 0, t)
        F[f"{nm}_echo"] = e
        F[f"{nm}_echo_share"] = np.where(mat > 0, e / np.maximum(mat, 1), np.nan)
        F[f"{nm}_dup"] = d
        F[f"{nm}_dup_share"] = np.where(F[f"{nm}_before"] > 0, d / np.maximum(F[f"{nm}_before"], 1), np.nan)
    for nm, w in (("u", 60), ("i", BLOCK), ("s", 30)):
        K = keys[nm]
        F[f"{nm}_echo_w{w}"] = K.wsum(K.cs(echo), t - w, t - ECHO)
    F["u_single_share"] = np.where(F["u_before"] > 0, keys["u"].wsum(keys["u"].cs(single), 0, t) / np.maximum(F["u_before"], 1), np.nan)
    F["i_single_share"] = np.where(F["i_before"] > 0, keys["i"].wsum(keys["i"].cs(single), 0, t) / np.maximum(F["i_before"], 1), np.nan)
    # когда у устройства и сессии был последний суррогат
    for nm in ("u", "s"):
        K = keys[nm]
        F[f"{nm}_since_echo"] = t - K.last_t(K.last(echo > 0), t - ECHO)
        F[f"{nm}_since_dup"] = t - K.last_t(K.last(dup > 0), t)
    out = pd.DataFrame(F, index=a.rid.values).astype("float32")
    out.index.name = "rid"
    return out


# ----------------------------------------------------------------- метки прошлого для блока
def ended_before(a, cut, b0):
    """Сессия строки закончилась до cut по тому, что видно на начало блока b0: её последняя строка из минут < b0
    стоит раньше cut. Строки с t >= b0 для строк блока — будущее, их не смотрим (в scratch/geo здесь был
    a.s_end по всей ленте: метки сессии, которая продолжится только после минуты строки, выбрасывались).
    Нужна только для строк с t < cut. В окнах V8, V, TEST и в блоках с отставанием 16–24 ч результат тот же,
    что у a.s_end < cut: сессии не переходят через полночь и не прерываются на 16 часов."""
    t, s = a.t.values, a.s.values
    seen = t < b0
    last = np.full(int(s.max()) + 1, -1, dtype=np.int64)
    np.maximum.at(last, s[seen], t[seen])
    return last[s] < cut


LAB = (("i", 20), ("u", 5), ("ui", 2), ("uc", 5), ("us", 5), ("ub", 5), ("brand", 50), ("sub", 200))


def availability(a):
    """Минута, с которой метка строки «открыта» по правилу src/features.py (следующая сессия устройства или граница файла)."""
    ss = a.drop_duplicates("s")[["s", "u", "s_start"]].sort_values(["u", "s_start"])
    ss["nxt"] = ss.groupby("u", sort=False).s_start.shift(-1)
    nxt = ss.set_index("s").nxt.reindex(a.s.values).fillna(3 * DAY).values
    official = np.where(a.split.values == 0, 2 * DAY - 1, 2 * DAY + 960 - 1)
    return np.minimum(nxt, official)


def label_feats(a, keys, b0, b1, rule="full", avail=None, cut=None, pool=None):
    """Признаки по меткам прошлого для строк блока [b0, b1).

    rule: full (как у test: метки до начала блока), release (правило команды). Варианты online, online_i, online_u
    берут метки до текущей минуты строки (для всех ключей, только для ключей объявления, только для ключей устройства):
    в test так посчитать нельзя, это замер потолка — сколько дали бы метки внутри блока."""
    cut = b0 if cut is None else cut                  # метки известны только до cut <= b0
    t_all = a.t.values
    rows = np.flatnonzero((t_all >= b0) & (t_all < b1))
    t = t_all[rows]
    labelled = a.y.notna().values & (t_all < cut)
    if rule == "release":
        base = labelled & (avail < cut)
    else:
        base = labelled & ended_before(a, cut, b0)
    live = a.y.notna().values                        # только для замера потолка: метки до текущей минуты
    y0 = a.y.fillna(0).values
    sets = {False: (base, base.astype(np.float64), np.where(base, y0, 0.0), cut),
            True: (live, live.astype(np.float64), np.where(live, y0, 0.0), t)}
    prior = sets[False][2].sum() / sets[False][1].sum() if sets[False][1].sum() > 0 else PRIOR
    hours = max(cut / 60.0, 1.0)
    itemish = ("i", "brand", "sub")
    if pool is not None:
        # Доли кликов объявления «вне фолда»: по всем меткам train до pool, кроме своего блока и часа вокруг него
        # (для обучающих строк сюда попадают и более поздние метки train; для строк val и test блок лежит после pool,
        # и это обычное прошлое). Ключи устройства остаются строго причинными, с границей cut.
        out_of_fold = a.y.notna().values & (t_all < pool) & ~((t_all >= b0 - 60) & (t_all < b1 + 60))
        sets["oof"] = (out_of_fold, out_of_fold.astype(np.float64), np.where(out_of_fold, y0, 0.0), TB - 1)
        prior_item = sets["oof"][2].sum() / max(sets["oof"][1].sum(), 1)
    F = {}
    for nm, alpha in LAB:
        online = (rule == "online" or (rule == "online_i" and nm in itemish) or (rule == "online_u" and nm not in itemish)
                  or (rule.startswith("online:") and nm in rule[7:].split("+")))
        K = keys[nm]
        if pool is not None and nm in itemish:
            elig, nv, yv, hi = sets["oof"]
            n, c = K.wsum(K.cs(nv), 0, hi, rows), K.wsum(K.cs(yv), 0, hi, rows)
            F[f"{nm}_n"] = n
            F[f"{nm}_clk"] = c
            F[f"{nm}_ctr"] = (c + prior_item * alpha) / (n + alpha)
            F[f"{nm}_lift"] = F[f"{nm}_ctr"] / max(prior_item, 1e-6)
            continue                                   # окна «последние 8 и 24 часа» здесь смысла не имеют
        elig, nv, yv, hi = sets[online]
        cn, cy = K.cs(nv), K.cs(yv)
        n = K.wsum(cn, 0, hi, rows)
        c = K.wsum(cy, 0, hi, rows)
        F[f"{nm}_n"] = n
        F[f"{nm}_clk"] = c
        F[f"{nm}_ctr"] = (c + prior * alpha) / (n + alpha)
        F[f"{nm}_lift"] = F[f"{nm}_ctr"] / max(prior, 1e-6)
        if nm in ("i", "u", "brand", "sub"):
            F[f"{nm}_n_ph"] = n / hours
            n24 = K.wsum(cn, hi - DAY, hi, rows)
            c24 = K.wsum(cy, hi - DAY, hi, rows)
            F[f"{nm}_n24"] = n24
            F[f"{nm}_ctr24"] = (c24 + prior * alpha) / (n24 + alpha)
        if nm in ("i", "u"):
            n8 = K.wsum(cn, hi - BLOCK, hi, rows)
            c8 = K.wsum(cy, hi - BLOCK, hi, rows)
            F[f"{nm}_n8"] = n8
            F[f"{nm}_ctr8"] = (c8 + prior * alpha) / (n8 + alpha)
        if nm in ("u", "ui", "uc", "us", "i"):
            F[f"{nm}_since_clk"] = t - K.last_t(K.last(yv > 0), hi, rows)
            F[f"{nm}_since_lab"] = t - K.last_t(K.last(elig), hi, rows)
    F["ui_noclk"] = F["ui_n"] - F["ui_clk"]
    F["t_from_b0"] = (t - cut).astype(np.float64)       # сколько минут прошло от границы меток
    F["lab_hours"] = np.full(len(rows), hours)
    F["lab_prior"] = np.full(len(rows), prior)
    out = pd.DataFrame(F, index=a.rid.values[rows]).astype("float32")
    out.index.name = "rid"
    return out


# ----------------------------------------------------------------- раскладки блоков
def layout(first, last, step=BLOCK, length=BLOCK):
    """Блоки [b0, b0 + length) с шагом step, b0 от first до last включительно."""
    return [(b0, b0 + length) for b0 in range(first, last + 1, step)]


def norm(blocks):
    """Блок (b0, b1[, cut[, pool]]) -> (b0, b1, cut); cut — граница известных меток, по умолчанию начало блока."""
    return [(b[0], b[1], b[2] if len(b) > 2 and b[2] is not None else b[0]) for b in blocks]


def norm4(blocks):
    """То же с четвёртым элементом pool: конец train-меток для долей «вне фолда» (None — строго причинный расчёт)."""
    return [(b0, b1, cut, b[3] if len(b) > 3 else None) for (b0, b1, cut), b in zip(norm(blocks), blocks)]


def tag(b0, b1, cut, pool=None):
    base = f"{b0}_{b1}" if cut == b0 else f"{b0}_{b1}_c{cut}"
    return base if pool is None else f"{base}_p{pool}"


def build_labels(a, keys, blocks, rule="full"):
    """Собрать (и закешировать) признаки меток для списка блоков."""
    OUT.mkdir(parents=True, exist_ok=True)
    avail = availability(a) if rule == "release" else None
    parts = []
    for b0, b1, cut, pool in norm4(blocks):
        path = OUT / f"lab_{rule}_{tag(b0, b1, cut, pool)}.parquet"
        if path.exists():
            f = pd.read_parquet(path).set_index("rid")
        else:
            f = label_feats(a, keys, b0, b1, rule, avail, cut, pool)
            f.reset_index().to_parquet(path, index=False)
        parts.append(f.assign(b0=np.int32(b0), cut=np.int32(cut)))
    return pd.concat(parts)


def build_stream(a, keys):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "stream.parquet"
    if path.exists():
        return pd.read_parquet(path).set_index("rid")
    f = stream(a, keys)
    f.reset_index().to_parquet(path, index=False)
    return f
