"""Prepare inputs for MLP / DCN-DIN. Run with the project's pyarrow environment."""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/research_cache"
OUT = CACHE / "open_neural"
HISTORY = 8
LATENT = 12


def embeddings():
    path = ROOT / "data"
    table = pq.read_table(path / "item_embeddings.parquet")
    ids = pd.Index(table["item_id"].to_pandas(types_mapper=pd.ArrowDtype))
    assert ids.is_unique
    t0 = pq.read_table(
        path / "train.parquet", columns=["item_id"],
        filters=[("day_index", "==", 0), ("hour", "<", 16)],
    )["item_id"].unique().to_pandas(types_mapper=pd.ArrowDtype)
    basis_ids = ids.get_indexer(t0)
    assert (basis_ids >= 0).all()
    rng = np.random.default_rng(907)
    basis_ids = rng.choice(basis_ids, min(16000, len(basis_ids)), replace=False)
    compressed = np.zeros((len(ids) + 1, 2 * LATENT), dtype=np.float32)
    for position, field in enumerate(["text_embedding", "image_embedding"]):
        vector = table[field].combine_chunks()
        values = vector.values.to_numpy(zero_copy_only=False).reshape(len(ids), -1)
        fit_data = values[basis_ids].astype(np.float32)
        fit_data = fit_data[np.linalg.norm(fit_data, axis=1) > 0]
        pca = PCA(n_components=LATENT, svd_solver="randomized", random_state=91)
        pca.fit(fit_data)
        scale = np.sqrt(np.maximum(pca.explained_variance_, 1e-8))
        for start in range(0, len(ids), 8192):
            end = min(start + 8192, len(ids))
            chunk = values[start:end].astype(np.float32)
            latent = np.clip(pca.transform(chunk) / scale, -5, 5)
            latent[np.linalg.norm(chunk, axis=1) == 0] = 0
            compressed[start + 1:end + 1, position * LATENT:(position + 1) * LATENT] = latent
    np.save(OUT / "item_content.npy", compressed)
    return ids


def history(order, ids):
    candidate = np.zeros(len(order), dtype=np.int32)
    sequence = np.zeros((len(order), HISTORY), dtype=np.int32)
    age = np.zeros((len(order), HISTORY), dtype=np.float16)
    read = 0
    cols = ["row_id", "item_id", "history.list.element.item_id",
            "history.list.element.recency_rank", "history.list.element.hours_before_training"]
    for split in ["train", "val", "test"]:
        for part in pq.ParquetFile(ROOT / f"data/{split}.parquet").iter_batches(
            batch_size=16000, columns=cols
        ):
            rows = order.get_indexer(part.column("row_id").to_pandas(types_mapper=pd.ArrowDtype))
            keep = rows >= 0
            if not np.any(keep):
                continue
            batch = part.filter(keep)
            rows = rows[keep]
            read += len(rows)
            codes = ids.get_indexer(batch.column("item_id").to_pandas(types_mapper=pd.ArrowDtype)) + 1
            assert np.all(codes > 0)
            candidate[rows] = codes
            h = pc.list_flatten(batch.column("history"))
            parents = pc.list_parent_indices(batch.column("history")).to_numpy()
            hist_code = ids.get_indexer(h.field("item_id").to_pandas(types_mapper=pd.ArrowDtype)) + 1
            ranks = h.field("recency_rank").to_numpy()
            assert np.all(ranks >= 1)
            mask = (ranks <= HISTORY) & (hist_code > 0) & (hist_code != codes[parents])
            ip = parents[mask]
            slots = ranks[mask] - 1
            sequence[rows[ip], slots] = hist_code[mask]
            age[rows[ip], slots] = np.log1p(h.field("hours_before_training").to_numpy()[mask]) / 5
    assert (candidate > 0).all() and read == len(order)
    for name, value in [("candidate", candidate), ("history", sequence), ("history_age", age)]:
        np.save(OUT / f"{name}.npy", value)


def prepare(with_test=False, with_warmup=False):
    global OUT
    if with_test:
        OUT = CACHE / "open_neural" / "refit"
    if with_warmup:
        if not with_test:
            raise ValueError("Warm universe includes TEST and all train blocks")
        OUT = CACHE / "open_neural" / "warm"
    OUT.mkdir(exist_ok=True, parents=True)
    full = pd.read_parquet(CACHE / "full67.parquet", dtype_backend="pyarrow")
    if with_test:
        # Keep the TEST outcome missing throughout the supervised fit.
        extra = pd.read_parquet(CACHE / "open_projection/TEST.parquet", dtype_backend="pyarrow")
        assert set(extra.columns) == set(full.columns) and extra.clicked.isna().all()
        full = pd.concat([full, extra[full.columns]], ignore_index=True)
    if with_warmup:
        first = pd.read_parquet(CACHE / "open_projection/T0.parquet", dtype_backend="pyarrow")
        assert first.block.astype(str).eq("T0").all() and first.clicked.notna().all()
        full = pd.concat([full, first[full.columns]], ignore_index=True)
    order = pd.Index(full.pop("row_id"))
    assert order.is_unique
    full = full.set_axis(order)
    labels = full.pop("clicked").to_numpy(dtype=np.float32, na_value=np.nan)
    block = full.pop("block").astype(str)
    full = full.drop(columns=["time_minute", "user_code"])
    for fold, learn in [("T3", ["T1", "T2"]), ("V", ["T1", "T2", "T3"])]:
        train = np.flatnonzero(block.isin(learn)).astype(np.int32)
        meta = pd.read_parquet(CACHE / f"held_{fold}.parquet", columns=["row_id", "clicked"],
                               dtype_backend="pyarrow")
        ih = order.get_indexer(meta.row_id)
        assert np.all(ih >= 0) and np.all(block.iloc[ih].to_numpy() == fold)
        assert np.array_equal(labels[ih].astype(int), meta.clicked.to_numpy())
        np.save(OUT / f"train_{fold}.npy", train)
        np.save(OUT / f"held_{fold}.npy", ih.astype(np.int32))
    if with_test:
        test_ids = pd.read_csv(ROOT / "data/sample_submission.csv", usecols=["row_id"],
                               dtype_backend="pyarrow").row_id
        ix = order.get_indexer(test_ids)
        assert np.all(ix >= 0) and np.all(block.iloc[ix].to_numpy() == "TEST")
        assert np.isnan(labels[ix]).all()
        np.save(OUT / "held_TEST.npy", ix.astype(np.int32))
        np.save(OUT / "train_TEST.npy", np.flatnonzero(block.isin(["T1", "T2", "T3", "V"])).astype(np.int32))
    if with_warmup:
        t0 = np.flatnonzero(block.eq("T0"))
        for fold in ["T3", "V", "TEST"]:
            original = np.load(OUT / f"train_{fold}.npy")
            np.save(OUT / f"warmtrain_{fold}.npy", np.concatenate([original, t0]).astype(np.int32))
    np.save(OUT / "labels.npy", labels)
    cat_cols = [name for name in full if "string" in str(full[name].dtype)]
    assert "item_id" in cat_cols
    categories = []
    for field in cat_cols:
        codes, _ = pd.factorize(full.pop(field), sort=False)
        categories.append((codes + 1).astype(np.int32))
    np.save(OUT / "categories.npy", np.column_stack(categories))
    cols = list(full.columns)
    parts = [full.to_numpy(dtype=np.float32, na_value=np.nan)]
    del full
    for part in ["context", "profiles", "stand"]:
        features = pd.read_parquet(CACHE / f"{part}.parquet", dtype_backend="pyarrow").set_index("row_id")
        features = features.loc[order]
        assert features.index.equals(order)
        cols.extend(features.columns)
        parts.append(features.to_numpy(dtype=np.float32, na_value=np.nan))
        del features
    np.save(OUT / "numeric.npy", np.column_stack(parts))
    del parts
    (OUT / "columns.json").write_text(json.dumps({"categorical": cat_cols, "numeric": cols}))
    print("prepared scalar data", len(order), len(cols), len(cat_cols), flush=True)
    with threadpool_limits(limits=2):
        history(order, embeddings())
    print("prepared content sequences", flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--with-test", action="store_true")
    args.add_argument("--with-warmup", action="store_true")
    options=args.parse_args()
    prepare(options.with_test, options.with_warmup)
