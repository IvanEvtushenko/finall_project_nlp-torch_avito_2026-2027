from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


DATA_DIR = Path(__file__).resolve().parents[1] / 'data'
SPLITS = ('train', 'val', 'test')
BLOCK_NAMES = ('T0', 'T1', 'T2', 'T3', 'V', 'TEST')
BLOCK_EDGES = (0, 960, 1440, 2400, 2880, 3840, 4320)
NUMERIC_FEATURES = (
    'price', 'delivery_available', 'image_count', 'has_image', 'seller_rating',
    'seller_reviews', 'seller_is_pro', 'hour', 'history_count',
)
CATEGORICAL_FEATURES = (
    'category', 'subcategory', 'brand', 'color', 'size', 'shoe_size', 'material', 'materials',
    'condition', 'condition_clothing', 'condition_furniture', 'audience', 'availability',
    'season', 'product_type', 'product_kind', 'clothing_kind', 'listing_kind', 'sale_kind',
    'shoe_kind_women', 'shoe_kind_men', 'bag_kind', 'lighting_kind',
)
ROW_KEYS = ('row_id', 'user_id', 'item_id', 'session_id', 'request_id', 'day_index', 'minute')
EMBEDDING_DIMENSIONS = {'text': 384, 'image': 512}


def read_rows(data_dir):
    columns = list(ROW_KEYS + NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    splits = []
    for split in SPLITS:
        split_columns = columns if split == 'test' else columns + ['clicked']
        splits.append(pd.read_parquet(data_dir / f'{split}.parquet', columns=split_columns).assign(split=split))
    rows = pd.concat(splits, ignore_index=True)
    rows['clicked'] = rows.clicked.astype('float32')
    rows['time_minute'] = rows.day_index.astype('int32') * 1440 + rows.hour.astype('int32') * 60 + rows.minute.astype('int32')
    rows['block_index'] = np.searchsorted(BLOCK_EDGES, rows.time_minute, side='right').astype('int8') - 1
    rows['block'] = pd.Categorical.from_codes(rows.block_index, BLOCK_NAMES, ordered=True)
    for field in CATEGORICAL_FEATURES:
        rows[field] = clean_category(rows[field])
    return rows.sort_values('time_minute', kind='stable', ignore_index=True)


def clean_category(values):
    values = values.astype('string').str.strip()
    return values.mask(values.eq(''))


def read_embeddings(data_dir):
    source = pq.read_table(data_dir / 'item_embeddings.parquet')
    items = pd.Index(source['item_id'].to_pylist())
    embeddings = {}
    for modality, dimensions in EMBEDDING_DIMENSIONS.items():
        values = pc.list_flatten(source[f'{modality}_embedding'].combine_chunks()).to_numpy(zero_copy_only=False)
        embeddings[modality] = values.reshape(-1, dimensions)
    return items, embeddings


def add_codes(rows, items):
    indexes = {'item': items}
    rows['item_code'] = items.get_indexer(rows.item_id).astype('int32')
    for key in ('user', 'session', 'request', 'category', 'brand'):
        column = key if key in ('category', 'brand') else f'{key}_id'
        codes, indexes[key] = pd.factorize(rows[column])
        rows[f'{key}_code'] = codes.astype('int32')
    return indexes


def read_history(data_dir, indexes):
    seen = np.zeros(len(indexes['user']), dtype=bool)
    batches = []
    for split in SPLITS:
        file = pq.ParquetFile(data_dir / f'{split}.parquet')
        nested = [file.schema.column(index).path for index in range(len(file.schema.names))]
        fields = {'item_id', 'category', 'brand', 'hours_before_training'}
        columns = ['user_id'] + [col for col in nested if col.startswith('history.') and col.rsplit('.', 1)[-1] in fields]
        for batch in file.iter_batches(batch_size=32768, columns=columns):
            users = indexes['user'].get_indexer(batch.column('user_id').to_pylist())
            unique_users, positions = np.unique(users, return_index=True)
            fresh = ~seen[unique_users]
            users = unique_users[fresh]
            seen[users] = True
            picked = pc.take(batch.column('history'), pa.array(positions[fresh]))
            events = pc.list_flatten(picked)
            batches.append(pd.DataFrame({
                'user_code': np.repeat(users, pc.list_value_length(picked).to_numpy()).astype('int32'),
                'item_code': indexes['item'].get_indexer(events.field('item_id').to_pylist()).astype('int32'),
                'category_code': indexes['category'].get_indexer(clean_category(pd.Series(events.field('category').to_pylist()))).astype('int32'),
                'brand_code': indexes['brand'].get_indexer(clean_category(pd.Series(events.field('brand').to_pylist()))).astype('int32'),
                'event_minute': -60 * events.field('hours_before_training').to_numpy(zero_copy_only=False).astype('float32'),
            }))
    return pd.concat(batches, ignore_index=True)
