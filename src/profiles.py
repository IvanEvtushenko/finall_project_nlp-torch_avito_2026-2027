import numpy as np
import pyarrow as pa


def unit_vectors(values):
    norms = np.linalg.norm(values, axis=1)
    np.divide(values, norms[:, None], out=values, where=norms[:, None] > 0)
    return norms > 0


def binary_vectors(values, valid):
    values = np.ascontiguousarray(values)
    bitmap = pa.array(valid).buffers()[1]
    width = values.shape[1] * values.dtype.itemsize
    return pa.Array.from_buffers(pa.binary(width), len(values), [bitmap, pa.py_buffer(values)], null_count=int((~valid).sum()))


def pack_profiles(vectors, valid):
    scales = np.maximum(np.max(np.abs(vectors), axis=1) / 127, 1e-7).astype('<f2')
    codes = np.rint(vectors / scales[:, None]).clip(-127, 127).astype('int8')
    packed = np.empty((len(vectors), vectors.shape[1] + 2), dtype='uint8')
    packed[:, :2] = scales.view('uint8').reshape(-1, 2)
    packed[:, 2:] = codes.view('uint8')
    return binary_vectors(packed, valid)


def decode_embedding(value, profile=False):
    if value is None:
        return None
    if profile:
        scale = np.frombuffer(value, dtype='<f2', count=1)[0]
        return np.frombuffer(value, dtype='int8', offset=2).astype('float32') * scale
    return np.frombuffer(value, dtype='<f2').astype('float32')


def joins(batch, interactions):
    source = interactions.loc[interactions.user_code.isin(batch.user_code) & interactions.item_code.ge(0)]
    source = source[['user_code', 'item_code', 'category_code']].rename(columns={
        'item_code': 'viewed_item', 'category_code': 'viewed_category',
    })
    candidates = batch[['user_code', 'item_code', 'category_code']].copy()
    candidates['position'] = np.arange(len(candidates), dtype='int32')
    linked = candidates.merge(source, on='user_code', how='inner', sort=False)
    return linked.loc[linked.item_code.ne(linked.viewed_item)]


def mean_profile(links, item_vectors, candidate_vectors, candidate_exists, centroid):
    length, dimensions = candidate_vectors.shape
    profiles = np.zeros((length, dimensions), dtype='float32')
    similarities = np.full(length, np.nan, dtype='float32')
    viewed = item_vectors[links.viewed_item.to_numpy()].astype('float32')
    available = unit_vectors(viewed)
    viewed = viewed[available]
    positions = links.position.to_numpy()[available]
    counts = np.bincount(positions, minlength=length)
    if len(positions):
        order = np.argsort(positions, kind='stable')
        grouped, starts = np.unique(positions[order], return_index=True)
        profiles[grouped] = np.add.reduceat(viewed[order], starts, axis=0) / counts[grouped, None]
    valid = counts > 0
    if not centroid:
        scored = valid & candidate_exists
        similarities[scored] = np.einsum('ij,ij->i', profiles[scored], candidate_vectors[scored])
    valid = unit_vectors(profiles)
    if centroid:
        scored = valid & candidate_exists
        similarities[scored] = np.einsum('ij,ij->i', profiles[scored], candidate_vectors[scored])
    return profiles, valid, similarities


def content_features(batch, history, negative, embeddings, save_profiles):
    history_links = joins(batch, history)
    negative_links = joins(batch, negative)
    groups = (
        ('history_all', history_links, False),
        ('history_category', history_links.loc[history_links.category_code.eq(history_links.viewed_category)], False),
        ('no_click_category', negative_links.loc[negative_links.category_code.eq(negative_links.viewed_category)], True),
    )
    item_codes = batch.item_code.to_numpy()
    columns = {}
    for modality, vectors in embeddings.items():
        items = vectors[np.maximum(item_codes, 0)]
        candidate_vectors = items.astype('float32')
        candidate_exists = unit_vectors(candidate_vectors) & (item_codes >= 0)
        columns[f'item_{modality}_embedding'] = binary_vectors(items.astype('<f2', copy=False), item_codes >= 0)
        for prefix, links, centroid in groups:
            profile, valid, similarities = mean_profile(links, vectors, candidate_vectors, candidate_exists, centroid)
            suffix = 'centroid_cos' if centroid else 'mean_cos'
            columns[f'{prefix}_{modality}_{suffix}'] = pa.array(similarities, from_pandas=True)
            if save_profiles:
                columns[f'{prefix}_{modality}_embedding'] = pack_profiles(profile, valid)
    return columns
