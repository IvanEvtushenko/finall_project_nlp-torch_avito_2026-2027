import json
from pathlib import Path
import sys
import time

import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT), str(PROJECT / 'scratch')]

import lab
from src.data import DATA_DIR
from src.features import timeline_totals


def main():
    parts = []
    for split in ('train', 'val', 'test'):
        rows = pd.read_parquet(DATA_DIR / f'{split}.parquet', columns=['request_id', 'session_id', 'day_index', 'hour', 'minute'])
        rows['time_minute'] = rows.day_index.astype('int32') * 1440 + rows.hour.astype('int32') * 60 + rows.minute.astype('int32')
        parts.append(rows[['session_id', 'time_minute', 'request_id']])
    rows = pd.concat(parts, ignore_index=True)
    requests = rows.drop_duplicates('request_id')
    strict = timeline_totals(requests, ['session_id'], value='request_id')['before']
    request_count = requests.assign(earlier=strict.to_numpy()).set_index('request_id').earlier
    strict_count = rows.request_id.map(request_count)
    report = {}
    for fold in ('T3', 'V'):
        x_train, y_train, x_check, y_check = lab.load_xy(fold, 'B')
        current_check = x_check.s_req_idx
        earlier_check = strict_count.loc[x_check.index]
        changed = current_check.ne(earlier_check)
        groups = pd.DataFrame({'changed': changed, 'clicked': y_check}).groupby('changed').clicked.agg(['size', 'mean'])
        print(fold, groups.to_dict(), flush=True)
        report[fold] = {
            'same_minute_extra_rows': int(changed.sum()),
            'prior_request_signal_changed_share': float(changed.mean()),
            'affected_ctr': float(groups.loc[True, 'mean']),
            'other_ctr': float(groups.loc[False, 'mean']),
            'cases': {},
        }
        for name in ('original', 'strict_earlier_minutes', 'without_request_order'):
            train = x_train.copy()
            check = x_check.copy()
            if name == 'strict_earlier_minutes':
                train['s_req_idx'] = strict_count.loc[train.index].astype('float32')
                check['s_req_idx'] = strict_count.loc[check.index].astype('float32')
            elif name == 'without_request_order':
                train = train.drop(columns='s_req_idx')
                check = check.drop(columns='s_req_idx')
            started = time.perf_counter()
            predictions, model = lab.fit_predict(train, y_train, check, seed=0)
            value = {
                'auc': lab.auc(y_check, predictions),
                'trees': model.n_iter_,
                'seconds': round(time.perf_counter() - started, 1),
            }
            report[fold]['cases'][name] = value
            print(fold, name, value, flush=True)
        (DATA_DIR / 'boosting_stand_order_audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
