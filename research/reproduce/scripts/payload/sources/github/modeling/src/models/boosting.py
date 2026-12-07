import json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from catboost import CatBoostClassifier
from catboost import Pool
from sklearn.metrics import roc_auc_score
from src.data import BLOCK_EDGES
from src.data import BLOCK_NAMES
from src.features import label_availability


METADATA = {
    'row_id', 'user_id', 'request_id', 'session_id', 'item_id', 'day_index', 'minute',
    'time_minute', 'split', 'block', 'clicked',
}
BASE_ALS = 'als_plain_updated_items_updated_users_snapshot'
ALS_CANDIDATES = (
    BASE_ALS, 'als_plain_updated_items_updated_users_runtime',
    'als_plain_frozen_items_updated_users_snapshot', 'als_decay_updated_items_updated_users_snapshot',
)
BASE_PARAMETERS = {
    'loss_function': 'Logloss', 'eval_metric': 'AUC', 'depth': 6, 'learning_rate': 0.1,
    'l2_leaf_reg': 3.0, 'random_strength': 1.0, 'thread_count': 6, 'random_seed': 42,
    'has_time': True, 'counter_calc_method': 'SkipTest', 'one_hot_max_size': 2,
    'max_ctr_complexity': 1, 'allow_writing_files': False, 'verbose': False,
}
TARGET_ENCODING_WEIGHT = 30


def scalar_columns(path):
    schema = pq.read_schema(path)
    scalars = [field.name for field in schema if field.name not in METADATA and not pa.types.is_fixed_size_binary(field.type)]
    categorical = [name for name in scalars if pa.types.is_string(schema.field(name).type) or pa.types.is_large_string(schema.field(name).type)]
    return scalars, categorical


def load_rows(path, blocks, columns, categorical):
    selected = list(dict.fromkeys(['row_id', 'time_minute', 'clicked'] + list(columns)))
    rows = pd.read_parquet(path, columns=selected, filters=[('block', 'in', list(blocks))])
    rows = rows.sort_values('time_minute', kind='stable', ignore_index=True)
    for column in categorical:
        if column in rows:
            rows[column] = rows[column].astype('category')
    return rows


def make_pool(rows, columns, categorical, threads, with_target=True):
    target = rows.clicked.to_numpy() if with_target else None
    return Pool(rows[list(columns)], target, cat_features=[name for name in categorical if name in columns], thread_count=threads)


class StopAtTime:
    def __init__(self, deadline):
        self.deadline = deadline
        self.reached = False

    def after_iteration(self, info):
        self.reached = perf_counter() >= self.deadline
        return not self.reached


def fit_on_holdout(train_pool, holdout_pool, parameters, iterations, patience, seconds):
    started = perf_counter()
    timer = StopAtTime(started + seconds)
    model = CatBoostClassifier(**parameters, iterations=iterations, early_stopping_rounds=patience, use_best_model=True)
    model.fit(train_pool, eval_set=holdout_pool, callbacks=[timer])
    duration = perf_counter() - started
    predictions = model.predict_proba(holdout_pool, thread_count=parameters['thread_count'])[:, 1]
    return model, {
        'auc': float(roc_auc_score(holdout_pool.get_label(), predictions)), 'trees': model.tree_count_,
        'iterations_run': len(model.get_evals_result()['validation']['AUC']), 'fit_seconds': round(duration, 2),
        'time_limit': timer.reached,
    }


CONTEXT_GROUPS = {
    'item': ['item_code'], 'user': ['user_code'], 'user_item': ['user_code', 'item_code'],
    'user_category': ['user_code', 'category_code'], 'brand_category': ['brand_code', 'category_code'],
}
TIME_COLUMNS = ('minute_of_day', 'minute_of_block')
CONTEXT_COLUMNS = (*TIME_COLUMNS, *(f'{name}_known_show_count' for name in CONTEXT_GROUPS), 'brand_category_prior_ctr')


def history_rows(path, fields):
    identifiers = {key + '_id': key + '_code' for key in ('user', 'item', 'session')}
    identifiers.update(category='category_code', brand='brand_code')
    columns = list(dict.fromkeys([*identifiers, *fields, 'block', 'split', 'time_minute', 'clicked']))
    rows = pd.read_parquet(path, columns=columns)
    for name, code in identifiers.items():
        rows[code] = pd.factorize(rows[name])[0].astype('int32')
    return rows


def load_context(path, blocks, columns):
    if not columns:
        return None
    needs_labels = any(name not in TIME_COLUMNS for name in columns)
    source = history_rows(path, ['row_id']) if needs_labels else pd.read_parquet(
        path, columns=['row_id', 'block', 'time_minute'], filters=[('block', 'in', list(blocks))],
    )
    if needs_labels:
        labels, _ = label_availability(source)
    parts = []
    for block, cutoff in zip(BLOCK_NAMES, BLOCK_EDGES):
        if block not in blocks:
            continue
        rows = source.loc[source.block.eq(block)]
        part = pd.DataFrame(index=pd.Index(rows.row_id, name='row_id'))
        if 'minute_of_day' in columns:
            part['minute_of_day'] = rows.time_minute.to_numpy() % 1440
        if 'minute_of_block' in columns:
            part['minute_of_block'] = rows.time_minute.to_numpy() - cutoff
        if needs_labels:
            available = labels.loc[labels.available_minute.lt(cutoff)]
            for prefix, keys in CONTEXT_GROUPS.items():
                count_column = f'{prefix}_known_show_count'
                brand_ctr = prefix == 'brand_category' and 'brand_category_prior_ctr' in columns
                if count_column not in columns and not brand_ctr:
                    continue
                totals = available.groupby(keys, sort=False).clicked.agg(['size', 'sum'])
                matched = rows[keys].merge(totals, left_on=keys, right_index=True, how='left', sort=False)
                counts = matched['size'].fillna(0).to_numpy(dtype='int32')
                if count_column in columns:
                    part[count_column] = counts
                if brand_ctr:
                    clicks = matched['sum'].fillna(0).to_numpy(dtype='float32')
                    rates = (clicks + 50 * available.clicked.mean()) / (counts + 50)
                    part['brand_category_prior_ctr'] = np.where(rows.brand_code.ge(0), rates, np.nan).astype('float32')
        parts.append(part)
    return pd.concat(parts)


def fit_target_encoding(path, label_blocks, fields):
    if not fields:
        return {}
    rows = history_rows(path, fields)
    rows.loc[~rows.block.isin(['T0', *label_blocks]), 'clicked'] = np.nan
    labels, _ = label_availability(rows)
    labels = labels.join(rows[list(fields)])
    encodings = {}
    for block, cutoff in zip(BLOCK_NAMES, BLOCK_EDGES):
        past = labels.loc[labels.available_minute.lt(cutoff)]
        prior = float(past.clicked.mean()) if len(past) else None
        encoded = {'prior': prior, 'fields': {}}
        for field in fields:
            grouped = past.groupby(field, sort=False).clicked.agg(['sum', 'count'])
            values = (grouped['sum'] + TARGET_ENCODING_WEIGHT * prior) / (grouped['count'] + TARGET_ENCODING_WEIGHT) if prior is not None else pd.Series(dtype='float32')
            encoded['fields'][field] = values.to_dict()
        encodings[block] = encoded
    return encodings


def apply_target_encoding(rows, fields, encoding):
    output = pd.DataFrame(index=rows.index)
    for field in fields:
        values = np.full(len(rows), np.nan, dtype='float32')
        for block in rows.block.unique():
            mask = rows.block.eq(block).to_numpy()
            statistics = encoding[block]
            mapped = rows.loc[mask, field].map(statistics['fields'][field]).to_numpy(dtype='float32', na_value=np.nan)
            if statistics['prior'] is not None:
                np.nan_to_num(mapped, copy=False, nan=statistics['prior'])
            values[mask] = mapped
        output[f'te_{field}'] = values
    return output


def configured_rows(path, blocks, config, encoding=None):
    disabled = set(config.get('drop_features') or [])
    kept = [name for name in config['scalar_features'] if name not in disabled]
    _, categorical = scalar_columns(path)
    if 'item_id' in kept:
        categorical.append('item_id')
    context_columns = [name for name in kept if name in CONTEXT_COLUMNS]
    encoded = set(config.get('target_encode_fields', []))
    encoded_fields = [name for name in kept if name in encoded and f'te_{name}' not in disabled]
    inputs = [name for name in kept if name not in context_columns] + (['block'] if encoded_fields else [])
    rows = load_rows(path, blocks, inputs, categorical)
    context = load_context(path, blocks, context_columns)
    if context is not None:
        context = context.reindex(rows.row_id).set_axis(rows.index)
        rows = pd.concat([rows, context], axis=1)
    if encoded_fields:
        statistics = apply_target_encoding(rows, encoded_fields, encoding)
        rows = pd.concat([rows, statistics], axis=1)
    kept = [name for name in kept if name not in encoded] + [f'te_{name}' for name in encoded_fields]
    return rows, kept, categorical


def fit_fixed(pool, parameters, iterations, seconds=None):
    model = CatBoostClassifier(**parameters, iterations=iterations, use_best_model=False)
    if seconds is None:
        model.fit(pool)
    else:
        model.fit(pool, callbacks=[StopAtTime(perf_counter() + seconds)])
    return model


def load_config(path):
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))


def save_config(path, config):
    Path(path).write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding='utf-8')


def save_model(model, path, encoding=None):
    path = Path(path)
    model.save_model(str(path))
    if encoding:
        path.with_suffix('.encoding.json').write_text(json.dumps(encoding), encoding='utf-8')


def load_model(path, encoded_fields=()):
    path = Path(path)
    model = CatBoostClassifier().load_model(str(path))
    encoding = json.loads(path.with_suffix('.encoding.json').read_text(encoding='utf-8')) if encoded_fields else {}
    return model, encoding
