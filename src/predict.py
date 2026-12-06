import argparse
from pathlib import Path
import pandas as pd
from src.data import DATA_DIR
from src.models.boosting import load_config
from src.models.boosting import load_model
from src.models.boosting import make_pool
from src.models.boosting import configured_rows


CONFIG_PATH = DATA_DIR.parent / 'config' / 'boosting.yaml'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=CONFIG_PATH)
    parser.add_argument('--features', type=Path, default=DATA_DIR / 'features.parquet')
    parser.add_argument('--model', type=Path, default=DATA_DIR / 'catboost_submission.cbm')
    parser.add_argument('--split', choices=('val', 'test'), default='test')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    model, encoding = load_model(args.model, config.get('target_encode_fields', []))
    blocks = ['V'] if args.split == 'val' else ['TEST']
    rows, columns, categorical = configured_rows(args.features, blocks, config, encoding)
    pool = make_pool(rows, columns, categorical, config['model']['thread_count'], with_target=False)
    predictions = model.predict_proba(pool)[:, 1]
    submission = pd.DataFrame({'row_id': rows.row_id, 'click_probability': predictions})
    if args.split == 'test':
        template = pd.read_csv(args.features.with_name('sample_submission.csv'), usecols=['row_id'])
        submission = submission.set_index('row_id').loc[template.row_id].reset_index()
    output = args.output or DATA_DIR / ('submission.csv' if args.split == 'test' else 'catboost_val_predictions.csv')
    submission.to_csv(output, index=False)


if __name__ == '__main__':
    main()
