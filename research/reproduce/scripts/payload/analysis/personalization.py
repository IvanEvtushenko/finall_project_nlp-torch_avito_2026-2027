"""Profile coverage and an independent two-policy ALS replay on T3 and V."""

import gc
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from implicit.cpu.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix
from sklearn.metrics import roc_auc_score
from events import DATA, SPLITS, save, summary
from discovery import compare, label_release


def inputs():
    rows = pd.concat(
        [
            pd.read_parquet(DATA / f"{s}.parquet", columns=["user_id", "item_id", "category"])
            for s in SPLITS
        ],
        ignore_index=True,
    )
    d = pd.read_parquet(
        DATA / "derived_events.parquet",
        columns=["split", "block", "t", "clicked", "session_id", "new_user", "history_count"],
    )
    rows["t"] = d.t
    users = pd.Index(rows.sort_values("t", kind="stable").user_id.unique())
    emb = pq.read_table(DATA / "item_embeddings.parquet")
    items = pd.Index(emb["item_id"].to_pylist())
    assert items.is_unique
    categories = pd.Index(rows.category.unique())
    d["user_id"] = users.get_indexer(rows.user_id).astype("int32")
    d["i"] = items.get_indexer(rows.item_id).astype("int32")
    d["cat"] = categories.get_indexer(rows.category).astype("int8")
    assert d.i.min() >= 0 and d.user_id.min() >= 0
    d["available"] = label_release(d)
    vec = {}
    for modality in ["text", "image"]:
        col = emb[f"{modality}_embedding"].combine_chunks()
        values = pc.list_flatten(col).to_numpy(zero_copy_only=False).reshape(len(items), -1)
        vec[modality] = values
    seen = np.zeros(len(users), dtype=bool)
    history = []
    for split in SPLITS:
        cols = [
            "user_id",
            "history.list.element.item_id",
            "history.list.element.category",
            "history.list.element.hours_before_training",
        ]
        for batch in pq.ParquetFile(DATA / f"{split}.parquet").iter_batches(
            batch_size=16384, columns=cols
        ):
            ids = users.get_indexer(batch.column("user_id").to_pylist())
            unique, idx = np.unique(ids, return_index=True)
            take = ~seen[unique]
            seen[unique] = True
            hist = pc.take(batch.column("history"), pa.array(idx[take]))
            events = pc.list_flatten(hist)
            history.append(
                pd.DataFrame(
                    {
                        "user_id": np.repeat(
                            unique[take], pc.list_value_length(hist).to_numpy()
                        ).astype("int32"),
                        "h": items.get_indexer(events.field("item_id").to_pylist()).astype("int32"),
                        "hcat": categories.get_indexer(events.field("category").to_pylist()).astype(
                            "int8"
                        ),
                        "age": events.field("hours_before_training").to_numpy().astype("float32"),
                    }
                )
            )
    h = pd.concat(history, ignore_index=True)
    assert h.h.min() >= 0
    u = d.drop_duplicates("user_id").set_index("user_id")
    assert len(h) == int(u.history_count.sum())
    counts = h.groupby("user_id").size().reindex(u.index, fill_value=0)
    assert (counts == u.history_count).all()
    return d, h, vec


def profiles(d, h, vec):
    norms = {}
    info = []
    for name, v in vec.items():
        # Bound peak memory of norm calculation.
        norms[name] = np.concatenate(
            [
                np.linalg.norm(v[start : start + 8192].astype("float32"), axis=1)
                for start in range(0, len(v), 8192)
            ]
        )
        x = norms[name]
        info.append(
            [name, len(v), v.shape[1], int((x == 0).sum()), *np.quantile(x[x > 0], [0, 0.5, 1])]
        )
    save(
        "vector_audit",
        pd.DataFrame(
            info,
            columns=[
                "modality",
                "items",
                "dimensions",
                "zero",
                "min_nonzero",
                "median_nonzero",
                "max_nonzero",
            ],
        ),
    )
    r = d.loc[
        d.block.isin(["T3", "V"]), ["block", "t", "user_id", "i", "cat", "history_count", "clicked"]
    ].reset_index(drop=True)
    results = []
    for start in range(0, len(r), 2048):
        chunk = r.iloc[start : start + 2048]
        links = chunk.reset_index(names="row").merge(h, on="user_id", how="inner", sort=False)
        links = links[links.i.ne(links.h)].copy()
        ix = links.i.to_numpy()
        ih = links.h.to_numpy()
        tab = pd.DataFrame(index=chunk.index)
        for name, v in vec.items():
            n = norms[name][ix] * norms[name][ih]
            dot = np.einsum("ij,ij->i", v[ix].astype("float32"), v[ih].astype("float32"))
            links["cos"] = np.divide(
                dot, n, out=np.full(len(n), np.nan, dtype="float32"), where=n > 0
            )
            tab[name + "_all"] = links.groupby("row").cos.mean()
            # Shift ages by the freshest valid event for numerical stability.
            good = links.dropna(subset=["cos"]).copy()
            # The input ages are measured from the start of training, not the current show.
            tab[name + "_age_hours"] = good.groupby("row").age.min() + chunk.t / 60
            age0 = good.groupby("row").age.transform("min")
            good["weight"] = np.exp2(-(good.age - age0) / 72.0)
            good["weighted_cos"] = good["weight"] * good.cos
            sums = good.groupby("row")[["weight", "weighted_cos"]].sum()
            tab[name + "_recent"] = sums.weighted_cos / sums.weight
            filt = links[links.cat.eq(links.hcat)]
            tab[name + "_category"] = filt.groupby("row").cos.mean()
        results.append(tab)
    r = pd.concat([r, pd.concat(results)], axis=1)
    r["length"] = pd.cut(r.history_count, [-1, 0, 2, 9, 30], labels=["0", "1–2", "3–9", "10–30"])
    cov = []
    curve = []
    for (block, length), g in r.groupby(["block", "length"], observed=True):
        for name in vec:
            for profile in ["all", "category"]:
                k = name + "_" + profile
                cov.append(
                    [block, length, name, profile, len(g), g[k].notna().sum(), g[k].notna().mean()]
                )
    for name in vec:
        shared = r.dropna(subset=[name + "_all", name + "_category"]).copy()
        for profile in ["all", "category"]:
            k = name + "_" + profile
            # Quartiles estimated on T3. Same absolute boundaries on V.
            edges = np.quantile(shared.loc[shared.block.eq("T3"), k], [0.25, 0.5, 0.75])
            shared["quartile"] = np.searchsorted(edges, shared[k], side="right") + 1
            g = summary(shared, ["block", "quartile"])
            g = g.assign(modality=name, profile=profile, q25=edges[0], q50=edges[1], q75=edges[2])
            curve.append(g)
    weighted = []
    for block, part in r.groupby("block"):
        for name in vec:
            both = part.dropna(subset=[name + "_all", name + "_recent"])
            y = both.clicked.to_numpy().astype(int)
            p0 = both[name + "_all"].to_numpy()
            p1 = both[name + "_recent"].to_numpy()
            delta, lo, hi = compare(y, p0, p1, both.user_id.to_numpy())
            weighted.append(
                [block, name, len(both), roc_auc_score(y, p0), roc_auc_score(y, p1), delta, lo, hi]
            )
    save(
        "recency_profiles",
        pd.DataFrame(
            weighted,
            columns=[
                "block",
                "modality",
                "n",
                "plain_auc",
                "decay_auc",
                "delta",
                "ci_low",
                "ci_high",
            ],
        ),
    )
    save(
        "profile_coverage",
        pd.DataFrame(
            cov,
            columns=[
                "block",
                "history_length",
                "modality",
                "profile",
                "rows",
                "covered",
                "coverage",
            ],
        ),
    )
    save("profile_ctr", pd.concat(curve, ignore_index=True))
    by_age = []
    for modality in vec:
        age = r[modality + "_age_hours"]
        cosine = r[modality + "_all"]
        assert age.notna().equals(cosine.notna()) and age.dropna().ge(0).all()
        band = pd.cut(
            age,
            [0, 72, 120, 168, np.inf],
            right=False,
            labels=["<3 дн.", "3–<5 дн.", "5–<7 дн.", "7+ дн."],
        )
        band = band.cat.add_categories("нет профиля").fillna("нет профиля")
        observed = r[["block", "clicked"]].assign(age_band=band, profile_cosine=cosine)
        grouped = observed.groupby(["block", "age_band"], observed=True, as_index=False).agg(
            rows=("clicked", "size"),
            clicks=("clicked", "sum"),
            ctr=("clicked", "mean"),
            mean_cosine=("profile_cosine", "mean"),
        )
        by_age.append(grouped.assign(modality=modality))
    save("profile_age", pd.concat(by_age, ignore_index=True))


def confidence(events, us, it, shape):
    mat = csr_matrix(
        (events.strength.to_numpy(dtype="float32"), (us, it)), shape=shape, dtype="float32"
    )
    mat.data = 1 + 8 * mat.data
    return mat


def als_replay(d, h):
    views = h[["user_id", "h"]].rename(columns={"h": "i"}).assign(available=-1, strength=1.0)
    shows = d[["user_id", "i", "t"]].rename(columns={"t": "available"}).assign(strength=0.12)
    clicks = d.loc[d.clicked.eq(1), ["user_id", "i", "available"]].assign(strength=3.0)
    events = pd.concat([views, shows, clicks], ignore_index=True)
    metrics = []
    cold = []
    for block, cut, end in [("T3", 2400, 2880), ("V", 2880, 3840), ("TEST", 3840, 4320)]:
        before = events[(events.available < cut) & events.user_id.isin(d.loc[d.t < cut, "user_id"])]
        users, us = np.unique(before.user_id, return_inverse=True)
        items, it = np.unique(before.i, return_inverse=True)
        mat = confidence(before, us, it, (len(users), len(items)))
        model = AlternatingLeastSquares(
            factors=16, iterations=8, regularization=0.15, num_threads=3, random_state=42
        )
        model.fit(mat, show_progress=False)
        b = d[d.block.eq(block)].reset_index(drop=True).copy()
        pool = events[
            (events.available < end) & events.user_id.isin(b.user_id) & events.i.isin(items)
        ].copy()
        pool["local_i"] = pd.Index(items).get_indexer(pool.i)
        valid_i = pd.Index(items).get_indexer(b.i)
        for tag in ["snapshot", "runtime"]:
            keys = ["user_id", "t"] if tag == "runtime" else ["user_id"]
            q = b[keys].drop_duplicates(ignore_index=True)
            if tag == "snapshot":
                q["t"] = cut
            q["q_id"] = np.arange(len(q))
            row_q = b[keys].merge(q[keys + ["q_id"]], on=keys, sort=False).q_id.to_numpy()
            vectors = np.zeros((len(q), 16), dtype="float32")
            active = np.zeros(len(q), dtype=bool)
            for start in range(0, len(q), 8192):
                block_q = q.iloc[start : start + 8192]
                links = block_q.merge(pool[pool.user_id.isin(block_q.user_id)], on="user_id")
                links = links[links.available.lt(links.t)]
                csr = confidence(
                    links, links.q_id.to_numpy() - start, links.local_i, (len(block_q), len(items))
                )
                ix = np.flatnonzero(np.diff(csr.indptr) > 0)
                if len(ix):
                    vectors[start + ix] = model.recalculate_user(ix, csr[ix])
                    active[start + ix] = True
            ok = active[row_q] & (valid_i >= 0)
            pred = np.full(len(b), np.nan)
            pred[ok] = np.einsum("ij,ij->i", vectors[row_q[ok]], model.item_factors[valid_i[ok]])
            b[tag] = pred
        both = b.snapshot.notna() & b.runtime.notna()
        for tag in ["snapshot", "runtime"]:
            ok = b[tag].notna()
            for group, mask in [
                ("all_zero", np.ones(len(b), dtype=bool)),
                ("own_covered", ok),
                ("common", both),
                ("runtime_only", b.runtime.notna() & ~b.snapshot.notna()),
            ]:
                y = b.loc[mask, "clicked"]
                p = b.loc[mask, tag].fillna(0)
                a = roc_auc_score(y, p) if y.nunique() == 2 else np.nan
                metrics.append([block, tag, group, len(y), int(ok.sum()), len(b), a])
            c = (
                b.assign(has_history=b.history_count.gt(0), covered=ok)
                .groupby(["new_user", "has_history"])
                .covered.agg(["size", "sum", "mean"])
                .reset_index()
            )
            cold.append(c.assign(block=block, variant=tag))
    save(
        "als_replay",
        pd.DataFrame(
            metrics, columns=["block", "variant", "population", "n", "covered", "all_rows", "auc"]
        ),
    )
    save("als_cold", pd.concat(cold, ignore_index=True))


if __name__ == "__main__":
    d, h, vec = inputs()
    profiles(d, h, vec)
    del vec
    gc.collect()
    als_replay(d, h)
