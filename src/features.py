import argparse
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from src.data import BLOCK_EDGES
from src.data import BLOCK_NAMES
from src.data import CATEGORICAL_FEATURES
from src.data import DATA_DIR
from src.data import add_codes
from src.data import read_embeddings
from src.data import read_history
from src.data import read_rows
from src.models.als import run_als
from src.profiles import content_features


TIMELINE_KEYS = {
    'user': ['user_code'],
    'item': ['item_code'],
    'user_item': ['user_code', 'item_code'],
    'session': ['session_code'],
    'user_category': ['user_code', 'category_code'],
}
CTR_PRIOR_WEIGHT = {'item': 20, 'user': 5, 'user_item': 2, 'user_category': 5, 'brand_category': 50}
HALF_LIFE_MINUTES = 360
SHORT_REPEAT_MINUTES = 4
OUTPUT_BATCH_SIZE = 32768
CATEGORICAL_MISSING = '__missing__'
HIDDEN_COLUMNS = ('user_code', 'item_code', 'session_code', 'request_code', 'category_code', 'brand_code', 'block_index')
LOGGER = logging.getLogger(__name__)


def timeline_totals(rows, keys, time='time_minute', value=None):
    columns = keys + [time]
    groups = rows.groupby(columns, sort=True, observed=True)
    totals = (groups.size() if value is None else groups[value].nunique()).rename('simultaneous').reset_index()
    by_key = totals.groupby(keys, sort=False, observed=True)
    totals['before'] = by_key.simultaneous.cumsum() - totals.simultaneous
    totals['previous_minute'] = by_key[time].shift()
    return rows[columns].merge(totals, on=columns, how='left', sort=False)


def add_timeline_features(rows):
    for prefix, keys in TIMELINE_KEYS.items():
        totals = timeline_totals(rows, keys)
        rows[f'{prefix}_prior_show_count'] = totals.before.to_numpy(dtype='int32')
        rows[f'{prefix}_minutes_since_last_show'] = (totals.time_minute - totals.previous_minute).to_numpy(dtype='float32')
        if prefix == 'user_item':
            pair_count_end = (totals.before + totals.simultaneous).to_numpy(dtype='int32')
    rows['request_show_count'] = rows.groupby('request_code', sort=False).request_code.transform('size').astype('int16')
    requests = timeline_totals(rows, ['session_code'], value='request_code')
    rows['session_prior_request_count'] = requests.before.to_numpy(dtype='int32')
    session_start = rows.groupby('session_code', sort=False).time_minute.transform('min')
    rows['session_age_minutes'] = (rows.time_minute - session_start).astype('int32')
    repeats = timeline_totals(rows, ['user_code', 'item_code', 'session_code'])
    gap = repeats.time_minute - repeats.previous_minute
    rows['user_item_recent_repeat_same_session'] = gap.between(1, SHORT_REPEAT_MINUTES).to_numpy()
    return pair_count_end


def label_availability(rows, pair_count_end=None):
    sessions = rows.groupby(['user_code', 'session_code'], sort=False).time_minute.agg(['min', 'max']).reset_index()
    sessions = sessions.sort_values(['user_code', 'min', 'max'], kind='stable')
    sessions['next_session'] = sessions.groupby('user_code', sort=False)['min'].shift(-1)
    overlaps = int(sessions.next_session.lt(sessions['max']).sum())
    labeled = rows.loc[rows.clicked.notna(), [
        'user_code', 'item_code', 'session_code', 'category_code', 'brand_code', 'time_minute', 'clicked', 'split',
    ]].copy()
    if pair_count_end is not None:
        labeled['pair_count_end'] = pair_count_end[labeled.index]
    official = labeled.split.map({'train': BLOCK_EDGES[4] - 1, 'val': BLOCK_EDGES[5] - 1}).to_numpy(dtype='int32')
    if overlaps:
        labeled['available_minute'] = official
    else:
        next_session = sessions.set_index('session_code').next_session
        release = labeled.session_code.map(next_session).fillna(BLOCK_EDGES[-1]).to_numpy(dtype='int32')
        labeled['available_minute'] = np.minimum(official, release)
    LOGGER.info('Session interval overlaps: %s. Label visibility: %s', overlaps, 'split boundaries' if overlaps else 'next observed session or split boundary')
    return labeled, overlaps


def lookup(rows, stats, keys, fields):
    result = rows[keys].merge(stats.reset_index(), on=keys, how='left', sort=False)
    return [result[field].to_numpy(dtype='float32', na_value=np.nan) for field in fields]


def history_features(rows, history):
    specifications = (
        (['user_code', 'item_code'], 'history_same_item_count', history),
        (['user_code', 'category_code'], 'history_same_category_count', history),
        (['user_code', 'brand_code', 'category_code'], 'history_same_brand_category_count', history.loc[history.brand_code.ge(0)]),
    )
    for keys, name, source in specifications:
        count = source.groupby(keys, sort=False).size().rename('amount').to_frame()
        rows[name] = np.nan_to_num(lookup(rows, count, keys, ['amount'])[0]).astype('int16')
    category = history.groupby(['user_code', 'category_code'], sort=False).event_minute.max().to_frame()
    return lookup(rows, category, ['user_code', 'category_code'], ['event_minute'])[0]


def historical_ctr(rows, labeled, keys, prior, weight, decay=False, cutoff=0):
    if decay:
        labeled = labeled.assign(exposure=np.exp2((labeled.time_minute - cutoff) / HALF_LIFE_MINUTES).astype('float32'))
        labeled = labeled.assign(positive=labeled.exposure * labeled.clicked)
        stats = labeled.groupby(keys, sort=False).agg(count=('exposure', 'sum'), clicks=('positive', 'sum'))
    else:
        stats = labeled.groupby(keys, sort=False).agg(count=('clicked', 'size'), clicks=('clicked', 'sum'))
    counts, clicks = lookup(rows, stats, keys, ['count', 'clicks'])
    counts, clicks = np.nan_to_num(counts), np.nan_to_num(clicks)
    return (clicks + weight * prior) / (counts + weight), counts, clicks


def most_recent(rows, labeled, keys, fields):
    latest = labeled.drop_duplicates(keys, keep='last').set_index(keys)
    return lookup(rows, latest[fields], keys, fields)


def block_label_features(rows, available, cutoff, history_last):
    result = pd.DataFrame(index=rows.index)
    prior = float(available.clicked.mean()) if len(available) else np.nan
    for prefix in ('item', 'user', 'user_item', 'user_category'):
        rate, counts, clicks = historical_ctr(rows, available, TIMELINE_KEYS[prefix], prior, CTR_PRIOR_WEIGHT[prefix])
        result[f'{prefix}_prior_ctr'] = rate
        result[f'{prefix}_prior_click_count'] = clicks.astype('int32')
        if prefix == 'user_item':
            result['user_item_prior_no_click_count'] = (counts - clicks).astype('int32')
    brands = available.loc[available.brand_code.ge(0)]
    result['item_decay_ctr'] = historical_ctr(rows, available, ['item_code'], prior, CTR_PRIOR_WEIGHT['item'], decay=True, cutoff=cutoff)[0]
    brand_rate = historical_ctr(rows, brands, ['brand_code', 'category_code'], prior, CTR_PRIOR_WEIGHT['brand_category'], decay=True, cutoff=cutoff)[0]
    result['brand_category_decay_ctr'] = np.where(rows.brand_code.ge(0), brand_rate, np.nan)
    positive = available.loc[available.clicked.eq(1)]
    negative = available.loc[available.clicked.eq(0)]
    clicked_time, clicked_count = most_recent(rows, positive, TIMELINE_KEYS['user_item'], ['time_minute', 'pair_count_end'])
    no_click_time = most_recent(rows, negative, TIMELINE_KEYS['user_item'], ['time_minute'])[0]
    user_time = most_recent(rows, positive, TIMELINE_KEYS['user'], ['time_minute'])[0]
    category_time = most_recent(rows, positive, TIMELINE_KEYS['user_category'], ['time_minute'])[0]
    result['user_item_minutes_since_last_click'] = rows.time_minute.to_numpy() - clicked_time
    result['user_item_minutes_since_last_no_click'] = rows.time_minute.to_numpy() - no_click_time
    result['user_minutes_since_last_click'] = rows.time_minute.to_numpy() - user_time
    result['user_category_minutes_since_last_interaction'] = rows.time_minute.to_numpy() - np.fmax(history_last, category_time)
    result['user_item_shows_since_last_known_click'] = rows.user_item_prior_show_count.to_numpy() - clicked_count
    return result


def write_features(rows, embeddings, history, labeled, history_last, scores, target, save_profiles):
    pending = target.with_suffix('.partial.parquet')
    writer = None
    try:
        for index, name in enumerate(BLOCK_NAMES):
            cutoff = BLOCK_EDGES[index]
            block = rows.loc[rows.block_index.eq(index)]
            available = labeled.loc[labeled.available_minute.lt(cutoff)]
            aggregate = block_label_features(block, available, cutoff, history_last[block.index])
            negative = available.loc[available.clicked.eq(0), ['user_code', 'item_code', 'category_code']]
            order = block.sort_values('item_code', kind='stable').index.to_numpy()
            LOGGER.info('Writing %s: %s shows, %s available labels', name, len(block), len(available))
            for start in range(0, len(order), OUTPUT_BATCH_SIZE):
                indices = order[start:start + OUTPUT_BATCH_SIZE]
                batch = block.loc[indices]
                columns = pd.concat([batch.drop(columns=list(HIDDEN_COLUMNS)), aggregate.loc[indices], scores.loc[indices]], axis=1)
                for field in CATEGORICAL_FEATURES:
                    columns[field] = columns[field].fillna(CATEGORICAL_MISSING)
                table = pa.Table.from_pandas(columns, preserve_index=False)
                for field, column in content_features(batch, history, negative, embeddings, save_profiles).items():
                    table = table.append_column(field, column)
                if writer is None:
                    writer = pq.ParquetWriter(pending, table.schema, compression='zstd', compression_level=3, dictionary_pagesize_limit=64 * 1024 ** 2)
                writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()
    pending.replace(target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=DATA_DIR)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--without-profile-vectors', action='store_true')
    arguments = parser.parse_args()
    output = arguments.output or arguments.data_dir / 'features.parquet'
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', datefmt='%H:%M:%S')
    with threadpool_limits(limits=1, user_api='blas'):
        items, embeddings = read_embeddings(arguments.data_dir)
        rows = read_rows(arguments.data_dir)
        indexes = add_codes(rows, items)
        history = read_history(arguments.data_dir, indexes)
        pair_count_end = add_timeline_features(rows)
        labeled, overlaps = label_availability(rows, pair_count_end)
        history_last = history_features(rows, history)
        scores = run_als(rows, history, labeled, indexes, arguments.data_dir / 'als', overlaps)
        write_features(rows, embeddings, history, labeled, history_last, scores, output, not arguments.without_profile_vectors)
        LOGGER.info('Saved %s', output)


if __name__ == '__main__':
    main()
