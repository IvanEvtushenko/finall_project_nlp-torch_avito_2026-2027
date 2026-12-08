from itertools import product
import json
import logging
from time import perf_counter
import numpy as np
import pandas as pd
from implicit.cpu.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix
from sklearn.metrics import roc_auc_score
from src.data import BLOCK_EDGES
from src.data import BLOCK_NAMES


FACTORS = 16
ITERATIONS = 8
REGULARIZATION = 0.15
CONFIDENCE_SCALE = 8
HISTORY_WEIGHT = 1.0
SHOW_WEIGHT = 0.12
CLICK_WEIGHT = 3.0
HALF_LIFE_MINUTES = 1440
QUERY_BATCH_SIZE = 8192
THREADS = 4
SEED = 42
LOGGER = logging.getLogger(__name__)


def interaction_events(rows, history, labeled):
    keys = ['user_code', 'item_code']
    views = history[keys + ['event_minute']].assign(available_minute=-1, strength=HISTORY_WEIGHT)
    shows = rows[keys + ['time_minute']].rename(columns={'time_minute': 'event_minute'})
    shows = shows.assign(available_minute=shows.event_minute, strength=SHOW_WEIGHT)
    clicks = labeled.loc[labeled.clicked.eq(1), keys + ['time_minute', 'available_minute']]
    clicks = clicks.rename(columns={'time_minute': 'event_minute'}).assign(strength=CLICK_WEIGHT)
    events = pd.concat([views, shows, clicks], ignore_index=True)
    events = events.loc[events.item_code.ge(0)]
    events['strength'] = events.strength.astype('float32')
    return events, views.loc[views.item_code.ge(0)]


def confidence(events, user_indices, item_indices, shape, time, use_decay):
    strengths = events.strength.to_numpy(dtype='float32')
    if use_decay:
        age = np.asarray(time) - events.event_minute.to_numpy()
        strengths = strengths * np.exp2(-age / HALF_LIFE_MINUTES).astype('float32')
    matrix = csr_matrix((strengths, (user_indices, item_indices)), shape=shape, dtype='float32')
    matrix.eliminate_zeros()
    matrix.data = 1 + CONFIDENCE_SCALE * matrix.data
    return matrix


def fit_basis(events, cutoff, use_decay):
    users, user_indices = np.unique(events.user_code.to_numpy(), return_inverse=True)
    items, item_indices = np.unique(events.item_code.to_numpy(), return_inverse=True)
    matrix = confidence(events, user_indices, item_indices, (len(users), len(items)), cutoff, use_decay)
    model = AlternatingLeastSquares(factors=FACTORS, regularization=REGULARIZATION, iterations=ITERATIONS, num_threads=THREADS, random_state=SEED)
    model.fit(matrix, show_progress=False)
    return model, users, items


def score_pairs(user_vectors, user_index, item_vectors, item_index):
    valid = (user_index >= 0) & (item_index >= 0)
    scores = np.full(len(user_index), np.nan, dtype='float32')
    scores[valid] = np.einsum('ij,ij->i', user_vectors[user_index[valid]], item_vectors[item_index[valid]])
    return scores


def score_updated_users(block, events, cutoff, basis, use_decay, runtime, artifact):
    model, _, items = basis
    keys = ['user_code', 'time_minute'] if runtime else ['user_code']
    queries = block[keys].drop_duplicates(ignore_index=True)
    if not runtime:
        queries['time_minute'] = cutoff
    queries['query_id'] = np.arange(len(queries), dtype='int32')
    row_queries = block[keys].merge(queries[keys + ['query_id']], on=keys, how='left', sort=False).query_id.to_numpy()
    event_items = pd.Index(items).get_indexer(events.item_code)
    local_events = events.assign(item_index=event_items)
    local_events = local_events.loc[local_events.item_index.ge(0) & local_events.user_code.isin(queries.user_code)]
    vectors = np.zeros((len(queries), FACTORS), dtype='float32')
    active = np.zeros(len(queries), dtype=bool)
    for start in range(0, len(queries), QUERY_BATCH_SIZE):
        query_batch = queries.iloc[start:start + QUERY_BATCH_SIZE]
        local = local_events.loc[local_events.user_code.isin(query_batch.user_code)]
        interactions = query_batch.merge(local, on='user_code', how='inner', sort=False)
        interactions = interactions.loc[interactions.available_minute.lt(interactions.time_minute)]
        matrix = confidence(interactions, interactions.query_id.to_numpy() - start, interactions.item_index.to_numpy(), (len(query_batch), len(items)), interactions.time_minute.to_numpy(), use_decay)
        nonempty = np.flatnonzero(np.diff(matrix.indptr))
        if len(nonempty):
            vectors[start + nonempty] = model.recalculate_user(nonempty, matrix[nonempty])
            active[start + nonempty] = True
    item_indices = pd.Index(items).get_indexer(block.item_code)
    scores = score_pairs(vectors, np.where(active[row_queries], row_queries, -1), model.item_factors, item_indices)
    np.savez_compressed(
        artifact, user_codes=queries.user_code.to_numpy(dtype='int32')[active],
        minutes=queries.time_minute.to_numpy(dtype='int32')[active], factors=vectors[active].astype('float16'),
    )
    return scores


def evaluate_scores(rows, scores):
    metrics = {}
    for split in ('T3', 'V'):
        mask = rows.block.eq(split).to_numpy()
        target = rows.clicked.to_numpy()[mask]
        metrics[split] = {}
        for variant in scores:
            predictions = scores[variant].to_numpy()[mask]
            valid = np.isfinite(predictions)
            covered_auc = float(roc_auc_score(target[valid], predictions[valid])) if len(np.unique(target[valid])) == 2 else None
            metrics[split][variant.removeprefix('als_')] = {
                'rows': len(target), 'covered': int(valid.sum()), 'auc_covered': covered_auc,
                'auc_all_zero_fallback': float(roc_auc_score(target, np.nan_to_num(predictions, nan=0.0))),
            }
    return metrics


def run_als(rows, history, labeled, indexes, directory, overlaps):
    directory.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame(index=rows.index)
    events, views = interaction_events(rows, history, labeled)
    first_minute = rows.groupby('user_code', sort=False).time_minute.min()
    initial_cutoff = BLOCK_EDGES[1]
    initial_users = first_minute.index[first_minute.lt(initial_cutoff)]
    started = perf_counter()
    np.savez_compressed(directory / 'ids.npz', users=indexes['user'].to_numpy(dtype=str), items=indexes['item'].to_numpy(dtype=str))
    manifest = {}
    variants = list(product(('plain', 'decay'), ('frozen_items', 'updated_items'), ('frozen_users', 'updated_users'), ('snapshot', 'runtime')))
    for config in variants:
        scores['als_' + '_'.join(config)] = np.full(len(rows), np.nan, dtype='float32')
    for weighting in ('plain', 'decay'):
        decay = weighting == 'decay'
        initial = fit_basis(views.loc[views.user_code.isin(initial_users)], initial_cutoff, decay)
        for index, name in enumerate(BLOCK_NAMES[1:], 1):
            cutoff, end = BLOCK_EDGES[index:index + 2]
            block = rows.loc[rows.block_index.eq(index)]
            seen = first_minute.index[first_minute.lt(cutoff)]
            block_events = events.loc[events.available_minute.lt(end)]
            before = block_events.loc[block_events.available_minute.lt(cutoff) & block_events.user_code.isin(seen)]
            refreshed = fit_basis(before, cutoff, decay)
            for item_policy, basis in (('frozen_items', initial), ('updated_items', refreshed)):
                model, users, items = basis
                basis_name = f'{weighting}_{item_policy}'
                root_basis_name = f'{basis_name}_T0' if item_policy == 'frozen_items' else f'{basis_name}_{name}'
                basis_file = directory / f'{root_basis_name}.npz'
                if index == 1 or item_policy == 'updated_items':
                    np.savez_compressed(basis_file, user_codes=users, item_codes=items,
                                        user_factors=model.user_factors.astype('float16'), item_factors=model.item_factors.astype('float16'))
                current = block_events.loc[block_events.user_code.isin(block.user_code)]
                frozen = score_pairs(model.user_factors, pd.Index(users).get_indexer(block.user_code), model.item_factors, pd.Index(items).get_indexer(block.item_code))
                for signal in ('snapshot', 'runtime'):
                    fixed_name = f'{basis_name}_frozen_users_{signal}'
                    scores.loc[block.index, f'als_{fixed_name}'] = frozen
                    manifest[f'{name}/{fixed_name}'] = {'basis': basis_file.name}
                    updated_name = f'{basis_name}_updated_users_{signal}'
                    artifact = directory / f'{updated_name}_{name}.npz'
                    predictions = score_updated_users(block, current, cutoff, basis, decay, signal == 'runtime', artifact)
                    scores.loc[block.index, f'als_{updated_name}'] = predictions
                    manifest[f'{name}/{updated_name}'] = {'basis': basis_file.name, 'updated_users': artifact.name}
            LOGGER.info('ALS %s %s finished at %.0f s', weighting, name, perf_counter() - started)
    report = {
        'parameters': {'factors': FACTORS, 'iterations': ITERATIONS, 'regularization': REGULARIZATION, 'seed': SEED,
                       'history_weight': HISTORY_WEIGHT, 'show_weight': SHOW_WEIGHT, 'click_weight': CLICK_WEIGHT,
                       'confidence_scale': CONFIDENCE_SCALE, 'half_life_minutes': HALF_LIFE_MINUTES},
        'session_interval_overlaps': overlaps,
        'elapsed_seconds': round(perf_counter() - started, 1),
        'artifacts': manifest,
        'metrics': evaluate_scores(rows, scores),
    }
    (directory / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return scores
