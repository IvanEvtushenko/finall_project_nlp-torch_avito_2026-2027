"""Четвёртая очередь: профиль интереса устройства по векторам объявлений из самой ленты.

Векторы текста (384) и фото (512) нормируются и сжимаются PCA до 32 (PCA по объявлениям, без меток), затем
снова приводятся к единичной длине. Для строки блока [b0, b1) в минуту t (устройство u, кандидат i) три профиля:
  клики  : вес y у строк u с y известной, t' < b0 и сессией, закончившейся до b0 (как в geo.label_feats);
  учитель: вес p учителя у строк u с t' <= t - 6 (hi = t - teacher.W), в том числе в зоне блока без меток;
  показы : вес 1 у строк u с t' < t.
Профиль = сумма векторов прошлых показанных объявлений с этими весами. Суммы по прошлому ключа u идут по каждой
координате через geo.Key.cs; копятся только скалярное произведение с кандидатом и квадрат нормы профиля.
Вклад прошлых показов той же пары (u, i) с теми же весами и окном вычитается через ключ ui: у них тот же вектор,
что у кандидата, поэтому поправка точная и без суммы по координатам.
Последние 5 кликнутых объявлений устройства берутся из тех же меток до b0, сам кандидат среди них не учитывается.
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

import geo
import teacher

DIM = 32
LAST = 5
MODS = (("txt", "text.npy"), ("img", "img.npy"))
G_CLK = ["it_clk_txt", "it_clk_img", "it_clk_w", "it_last5_txt", "it_last5_img"]
G_TP = ["it_tp_txt", "it_tp_img", "it_tp_w"]
G_SEEN = ["it_seen_txt", "it_seen_img", "it_seen_w"]
G_DIFF = ["it_dclk_txt", "it_dclk_img", "it_dtp_txt", "it_dtp_img"]
COLS = G_CLK + G_TP + G_SEEN + G_DIFF


def item_vecs(D):
    """Сжатые единичные векторы объявлений: {txt, img} -> (число объявлений, DIM); нулевой вектор, если исходного нет."""
    if hasattr(D, "_iv"):
        return D._iv
    out = {}
    for name, file in MODS:
        E = np.load(geo.CACHE / file).astype(np.float32)
        n = np.linalg.norm(E, axis=1)
        ok = n > 1e-6
        E /= np.maximum(n, 1e-6)[:, None]
        Z = np.zeros((len(E), DIM), dtype=np.float32)
        pca = PCA(DIM, random_state=0).fit(E[ok])
        Z[ok] = pca.transform(E[ok])
        Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-6)
        geo.log(f"  PCA {name}: {E.shape[1]} -> {DIM}, доля дисперсии {pca.explained_variance_ratio_.sum():.3f}, без вектора {(~ok).sum()}")
        out[name] = Z
        del E
    D._iv = out
    return out


def profile(D, w, lo, hi, rows):
    """Профиль устройства с весами w по строкам u с lo <= t' < hi, без прошлых показов той же пары.

    Возвращает суммарный вес и {модальность: косинус кандидата с профилем}.
    """
    a = D.a
    Ku, Kui = D.keys["u"], D.keys["ui"]
    ph, pl = Ku.pos(hi, rows), Ku.pos(lo, rows)
    cw = Ku.cs(w)
    Q = Kui.wsum(Kui.cs(w), lo, hi, rows)                  # вес прошлых показов той же пары
    wt = (cw[ph] - cw[pl]) - Q
    i_all, ri = a.i.values, a.i.values[rows]
    cos = {}
    for name, Z in item_vecs(D).items():
        dot = np.zeros(len(rows))
        nn = np.zeros(len(rows))
        for d in range(DIM):
            c = Ku.cs(w * Z[i_all, d])
            P = c[ph] - c[pl]
            dot += Z[ri, d] * P
            nn += P * P
        ee = (Z[ri].astype(np.float64) ** 2).sum(1)          # 1 или 0, если у кандидата нет вектора
        dot2 = dot - Q * ee                                  # профиль без пары: P - Q e
        nn2 = nn - 2 * Q * dot + Q * Q * ee
        ok = (nn2 > 1e-6) & (ee > 0.5) & (wt > 1e-6)
        cos[name] = np.where(ok, np.clip(dot2 / np.sqrt(np.maximum(nn2, 1e-12)), -1, 1), np.nan)
    return wt, cos


def last_clicked(D, elig, rows):
    """Максимум косинуса кандидата с последними LAST разными кликнутыми объявлениями устройства (метки до b0)."""
    a = D.a
    clk = elig & (a.y.values == 1)
    C = pd.DataFrame({"u": a.u.values[clk], "i": a.i.values[clk], "t": a.t.values[clk]}).sort_values(["u", "t"])
    C = C.drop_duplicates(["u", "i"], keep="last").groupby("u").tail(LAST)
    C["k"] = C.groupby("u").cumcount()
    idx = np.full((int(a.u.max()) + 1, LAST), -1, dtype=np.int64)
    idx[C.u.values, C.k.values] = C.i.values
    hi = idx[a.u.values[rows]]
    ri = a.i.values[rows]
    mask = (hi >= 0) & (hi != ri[:, None])
    out = {}
    for name, Z in item_vecs(D).items():
        s = np.einsum("nkd,nd->nk", Z[np.maximum(hi, 0)], Z[ri])
        has = mask.any(1) & (np.abs(Z[ri]).sum(1) > 0)
        out[name] = np.where(has, np.where(mask, s, -9).max(1), np.nan)
    return out


def one_block(D, b0, b1, p):
    a = D.a
    t_all = a.t.values
    rows = np.flatnonzero((t_all >= b0) & (t_all < b1))
    t = t_all[rows]
    elig = a.y.notna().values & (t_all < b0) & (a.s_end.values < b0)
    yv = np.where(elig, a.y.fillna(0).values, 0.0)
    F = {}
    F["it_clk_w"], c = profile(D, yv, 0, b0, rows)
    F["it_clk_txt"], F["it_clk_img"] = c["txt"], c["img"]
    F["it_tp_w"], c = profile(D, p, 0, t - teacher.W, rows)
    F["it_tp_txt"], F["it_tp_img"] = c["txt"], c["img"]
    F["it_seen_w"], c = profile(D, np.ones(len(a)), 0, t, rows)
    F["it_seen_txt"], F["it_seen_img"] = c["txt"], c["img"]
    for m in ("txt", "img"):
        F[f"it_dclk_{m}"] = F[f"it_clk_{m}"] - F[f"it_seen_{m}"]
        F[f"it_dtp_{m}"] = F[f"it_tp_{m}"] - F[f"it_seen_{m}"]
    l5 = last_clicked(D, elig, rows)
    F["it_last5_txt"], F["it_last5_img"] = l5["txt"], l5["img"]
    out = pd.DataFrame(F, index=a.rid.values[rows])[COLS].astype("float32")
    out.index.name = "rid"
    geo.log(f"  interest {b0}: строк {len(rows)}, есть профиль клика {np.isfinite(F['it_clk_txt']).mean():.3f}, "
            f"учителя {np.isfinite(F['it_tp_txt']).mean():.3f}, показов {np.isfinite(F['it_seen_txt']).mean():.3f}")
    return out


def interest_feats(D, blocks):
    parts, p = [], None
    for b0, b1 in blocks:
        path = geo.OUT / f"interest_{b0}_{b1}.parquet"
        if path.exists():
            parts.append(pd.read_parquet(path).set_index("rid"))
            continue
        if p is None:
            p = teacher.teacher_scores(D).reindex(D.a.rid.values).values.astype(np.float64)
        f = one_block(D, b0, b1, p)
        f.reset_index().to_parquet(path, index=False)
        parts.append(f)
    return pd.concat(parts)
