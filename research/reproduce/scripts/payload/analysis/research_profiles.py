"""Reconstruct nearest distinct views and recency profiles from pre-train histories."""

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

from discovery import compare
from events import DATA, OUT, SPLITS

CACHE = DATA / "research_cache" / "profiles.parquet"
MODALITIES = ("text", "image")


def load_vectors():
    reference = pq.read_table(DATA / "item_embeddings.parquet")
    ids = pd.Index(reference["item_id"].to_pylist())
    assert ids.is_unique
    vectors, norms = {}, {}
    for name in MODALITIES:
        col = reference[name + "_embedding"].combine_chunks()
        values = pc.list_flatten(col).to_numpy().reshape(len(ids), -1)
        vectors[name] = values
        # The source vectors are float16 and almost unit length. Normalize in float32.
        norms[name] = np.concatenate(
            [
                np.linalg.norm(values[j : j + 4096].astype("float32"), axis=1)
                for j in range(0, len(values), 4096)
            ]
        )
    return ids, vectors, norms


def cosines(vectors, norms, candidates, others):
    values = np.full(len(others), np.nan, dtype="float32")
    for start in range(0, len(others), 4096):
        sl = slice(start, start + 4096)
        i, j = candidates[sl], others[sl]
        dot = np.einsum(
            "ij,ij->i", vectors[i].astype("float32"), vectors[j].astype("float32")
        )
        length = norms[i] * norms[j]
        np.divide(dot, length, out=values[sl], where=length > 0)
    return values


def group_mean(group, values, nrows, weights=None):
    counts = np.bincount(group, weights=weights, minlength=nrows)
    total = np.bincount(
        group, weights=values if weights is None else values * weights, minlength=nrows
    )
    return np.divide(
        total, counts, out=np.full(nrows, np.nan), where=counts > 0
    ).astype("float32")


def transform(batch, ids, vectors, norms):
    nrows = len(batch)
    candidates = ids.get_indexer(batch.column("item_id").to_pylist())
    history = batch.column("history")
    flat = pc.list_flatten(history)
    others = ids.get_indexer(flat.field("item_id").to_pylist())
    assert np.all(candidates >= 0) and np.all(others >= 0)
    row = pc.list_parent_indices(history).to_numpy()
    allowed = others != candidates[row]
    row, others = row[allowed], others[allowed]
    hours_before_train = flat.field("hours_before_training").to_numpy()[allowed]
    t_hours = (
        24 * batch.column("day_index").to_numpy().astype("float32")
        + batch.column("hour").to_numpy()
        + batch.column("minute").to_numpy() / 60
    )
    # One cosine for each (impression, distinct historical item). inverse re-expands view frequency.
    pairs, inverse = np.unique(row * len(ids) + others, return_inverse=True)
    unique_row, unique_item = np.divmod(pairs, len(ids))
    output = {"row_id": batch.column("row_id")}
    for name in MODALITIES:
        cos = cosines(vectors[name], norms[name], candidates[unique_row], unique_item)
        valid = np.isfinite(cos)
        unique_rows, values = unique_row[valid], cos[valid]
        counts = np.bincount(unique_rows, minlength=nrows)
        unique_mean = group_mean(unique_rows, values, nrows)
        # Lexicographic order gives nearest distinct items first within each impression.
        order = np.lexsort((-values, unique_rows))
        start_rank = np.repeat(np.cumsum(counts) - counts, counts)
        top = (np.arange(len(order)) - start_rank) < 3
        top3 = group_mean(unique_rows[order[top]], values[order[top]], nrows)
        maximum = np.full(nrows, -np.inf, dtype="float32")
        np.maximum.at(maximum, unique_rows, values)
        maximum[counts == 0] = np.nan

        valid_views = valid[inverse]
        view_rows = row[valid_views]
        view_cos = cos[inverse[valid_views]]
        ages = hours_before_train[valid_views]
        recent = np.full(nrows, np.inf, dtype="float32")
        np.minimum.at(recent, view_rows, ages)
        weights = np.exp2(-(ages - recent[view_rows]) / 72.0)
        age_at_impression = np.where(np.isfinite(recent), recent + t_hours, np.nan)
        features = {
            "unique_n": counts.astype("int8"),
            "unique_mean": unique_mean,
            "unique_top3": top3,
            "unique_max": maximum,
            "view_mean": group_mean(view_rows, view_cos, nrows),
            "view_decay72": group_mean(view_rows, view_cos, nrows, weights),
            "profile_age_hours": age_at_impression.astype("float32"),
        }
        assert np.allclose(unique_mean[counts <= 3], top3[counts <= 3], equal_nan=True)
        assert np.allclose(
            unique_mean[counts <= 1], maximum[counts <= 1], equal_nan=True
        )
        valid_rows = counts > 0
        assert (maximum[valid_rows] + 1e-6 >= top3[valid_rows]).all()
        assert (top3[valid_rows] + 1e-6 >= unique_mean[valid_rows]).all()
        for key, value in features.items():
            output[f"{name}_{key}"] = value
    return pa.table(output)


def build_cache():
    ids, vectors, norms = load_vectors()
    columns = [
        "row_id",
        "item_id",
        "day_index",
        "hour",
        "minute",
        "history.list.element.item_id",
        "history.list.element.hours_before_training",
    ]
    CACHE.parent.mkdir(exist_ok=True, parents=True)
    tmp = CACHE.with_suffix(".writing.parquet")
    writer = None
    try:
        for split in SPLITS:
            source = pq.ParquetFile(DATA / f"{split}.parquet")
            for batch in source.iter_batches(batch_size=8192, columns=columns):
                table = transform(batch, ids, vectors, norms)
                if writer is None:
                    writer = pq.ParquetWriter(tmp, table.schema, compression="zstd")
                writer.write_table(table)
            print("Profiles prepared", split, flush=True)
    finally:
        if writer is not None:
            writer.close()
    tmp.replace(CACHE)


def subgroups(data, mod):
    count = data[mod + "_unique_n"]
    return {
        "at_least_1": count >= 1,
        "at_least_2": count >= 2,
        "at_least_4": count >= 4,
    }


def auc_at_equal_support(target, support, scores):
    """ROC-AUC over positive/negative pairs with exactly equal distinct-history length."""
    totals = np.zeros(len(scores))
    pairs = 0
    for value in np.unique(support):
        selected = support == value
        y = target[selected]
        positive = int(y.sum())
        group_pairs = positive * (len(y) - positive)
        if group_pairs:
            totals += group_pairs * np.array(
                [roc_auc_score(y, score[selected]) for score in scores]
            )
            pairs += group_pairs
    return totals / pairs


def recency_standardized(part, block):
    # Compare tails on common category × hour × number of other valid texts.
    data = part.loc[part.text_profile_age_hours.notna()].copy()
    age = data.text_profile_age_hours
    data = data.loc[age.lt(72) | age.ge(168)].copy()
    data["age"] = np.where(data.text_profile_age_hours < 72, "under_3d", "7d_plus")
    data["support"] = pd.cut(
        data.text_unique_n, [0, 1, 3, 30], labels=["1", "2–3", "4+"]
    )
    keys = ["category", "hour", "support"]
    grouped = (
        data.groupby(keys + ["age"], observed=True)
        .clicked.agg(["sum", "size"])
        .unstack("age")
    )
    valid = grouped["size"].notna().all(axis=1)
    common = grouped.loc[valid]
    weights = common["size"].sum(axis=1)
    out = []
    for tag in ["under_3d", "7d_plus"]:
        n, clicks = common["size", tag], common["sum", tag]
        out.append(
            dict(
                block=block,
                age_band=tag,
                all_band_rows=int((data.age == tag).sum()),
                common_rows=int(n.sum()),
                common_clicks=int(clicks.sum()),
                common_strata=len(common),
                ctr=clicks.sum() / n.sum(),
                adjusted_ctr=np.average(clicks / n, weights=weights),
            )
        )
    return out


def describe():
    keys = []
    for split in SPLITS:
        cols = ["row_id", "user_id", "category", "day_index", "hour"]
        if split != "test":
            cols.append("clicked")
        d = pd.read_parquet(
            DATA / f"{split}.parquet", columns=cols, dtype_backend="pyarrow"
        )
        if split == "train":
            d = d.loc[d.day_index.eq(1) & d.hour.ge(16)].copy()
        d["block"] = {"train": "T3", "val": "V", "test": "TEST"}[split]
        keys.append(d)
    d = pd.concat(keys, ignore_index=True)
    profiles = pd.read_parquet(CACHE, dtype_backend="pyarrow")
    expected_rows = sum(
        pq.ParquetFile(DATA / f"{split}.parquet").metadata.num_rows for split in SPLITS
    )
    assert len(profiles) == expected_rows and profiles.row_id.is_unique
    r = d.merge(profiles, on="row_id", how="inner", validate="1:1")
    assert len(r) == len(d)
    coverage, auc_rows, ctr_rows, age_rows = [], [], [], []
    for mod in MODALITIES:
        count_col, mean_col = f"{mod}_unique_n", f"{mod}_unique_mean"
        max_col, top_col = f"{mod}_unique_max", f"{mod}_unique_top3"
        gap = (r[max_col] - r[mean_col]).astype(float)
        # Freeze quartiles on the evening development set, with four or more distinct items.
        edges = np.quantile(
            gap[r.block.eq("T3") & r[count_col].ge(4)], [0.25, 0.50, 0.75]
        )
        for block, g in r.groupby("block", sort=False):
            masks = subgroups(g, mod)
            m = g[mean_col].astype(float)
            x, t = g[max_col].astype(float), g[top_col].astype(float)
            coverage.append(
                dict(
                    block=block,
                    modality=mod,
                    all_rows=len(g),
                    covered=int(m.notna().sum()),
                    n2=int(masks["at_least_2"].sum()),
                    n4=int(masks["at_least_4"].sum()),
                    nontrivial_max=int((x - m > 1e-6).sum()),
                    nontrivial_top3=int((t - m > 1e-6).sum()),
                )
            )
            if block == "TEST":
                continue
            for support, mask in masks.items():
                target = g.loc[mask, "clicked"].to_numpy(dtype=int)
                base, groups = m[mask].to_numpy(), g.loc[mask, "user_id"].to_numpy()
                row = dict(
                    block=block,
                    modality=mod,
                    support=support,
                    rows=len(base),
                    clicks=int(target.sum()),
                    mean_auc=roc_auc_score(target, base),
                )
                for label, score in [("max", x[mask]), ("top3", t[mask])]:
                    delta, lo, hi = compare(target, base, score.to_numpy(), groups)
                    row.update(
                        {
                            label + "_auc": roc_auc_score(target, score),
                            label + "_delta": delta,
                            label + "_ci_low": lo,
                            label + "_ci_high": hi,
                        }
                    )
                stratified = auc_at_equal_support(
                    target,
                    g.loc[mask, count_col].to_numpy(),
                    [base, x[mask].to_numpy(), t[mask].to_numpy()],
                )
                for label, score in zip(["mean", "max", "top3"], stratified):
                    row[label + "_auc_equal_count"] = score
                auc_rows.append(row)
            target = g.loc[masks["at_least_4"], ["clicked"]].copy()
            target["gap"] = gap.loc[target.index].to_numpy()
            target["quartile"] = np.searchsorted(edges, target.gap, side="right") + 1
            q = (
                target.groupby("quartile")
                .agg(
                    rows=("clicked", "size"),
                    clicks=("clicked", "sum"),
                    ctr=("clicked", "mean"),
                    mean_gap=("gap", "mean"),
                )
                .reset_index()
            )
            ctr_rows.append(
                q.assign(
                    block=block, modality=mod, q25=edges[0], q50=edges[1], q75=edges[2]
                )
            )
    for block, g in r.loc[r.block.ne("TEST")].groupby("block"):
        age_rows.extend(recency_standardized(g, block))
    pd.DataFrame(coverage).to_csv(OUT / "research_profile_coverage.csv", index=False)
    pd.DataFrame(auc_rows).to_csv(OUT / "research_profile_auc.csv", index=False)
    pd.concat(ctr_rows).to_csv(OUT / "research_profile_ctr.csv", index=False)
    pd.DataFrame(age_rows).to_csv(OUT / "research_profile_recency.csv", index=False)


if __name__ == "__main__":
    build_cache()
    describe()
