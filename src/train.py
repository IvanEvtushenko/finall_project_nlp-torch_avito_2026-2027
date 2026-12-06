import argparse
import logging
from pathlib import Path
from time import perf_counter
from src.data import DATA_DIR
from src.models.boosting import fit_fixed
from src.models.boosting import fit_target_encoding
from src.models.boosting import load_config
from src.models.boosting import make_pool
from src.models.boosting import save_model
from src.models.boosting import configured_rows


CONFIG_PATH = DATA_DIR.parent / 'config' / 'boosting.yaml'
LOGGER = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=CONFIG_PATH)
    parser.add_argument('--features', type=Path, default=DATA_DIR / 'features.parquet')
    parser.add_argument('--output', type=Path, default=DATA_DIR / 'catboost_submission.cbm')
    parser.add_argument('--include-val', action='store_true')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    config = load_config(args.config)
    blocks = config['train_blocks'] + (['V'] if args.include_val else [])
    encoding = fit_target_encoding(args.features, blocks, config.get('target_encode_fields', []))
    rows, columns, categorical = configured_rows(args.features, blocks, config, encoding)
    pool = make_pool(rows, columns, categorical, config['model']['thread_count'])
    del rows
    started = perf_counter()
    model = fit_fixed(pool, config['model'], config['iterations'])
    save_model(model, args.output, encoding)
    LOGGER.info('Saved %s with %s trees (%.1f s)', args.output, model.tree_count_, perf_counter() - started)


if __name__ == '__main__':
    main()
