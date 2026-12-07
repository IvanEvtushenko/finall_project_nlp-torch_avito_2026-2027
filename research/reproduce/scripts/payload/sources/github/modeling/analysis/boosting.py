"""Cell-preserving Python export of the original team analysis/boosting.ipynb."""

from IPython.display import display

# %% [markdown]
# # CatBoost для прогноза клика
#
# Все интервалы по московскому времени. В коде подготовки данных сохранены короткие имена блоков
#
# - Утро и день 19 октября, 00:00–16:00 (`T0`). Разогрев исторических признаков.
# - Вечер 19 октября, 16:00–24:00 (`T1`), и утро и день 20 октября, 00:00–16:00 (`T2`). Обучение во время подбора.
# - Вечер 20 октября, 16:00–24:00 (`T3`). Проверка во время подбора. Часы совпадают с официальным тестом.
# - Официальная валидация, 21 октября, 00:00–16:00 (`V`). Оценка модели, переобученной на трех основных блоках
#
# Для истории запроса, показа или клика используем данные, доступные до текущей минуты. Метки для исторических CTR заранее фиксируются на границе блока. Качество сравниваем по ROC-AUC

# %%
import json
from pathlib import Path
import sys
from time import perf_counter

PROJECT = Path.cwd()
if not (PROJECT / 'src').is_dir():
    PROJECT = PROJECT.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from src.models.boosting import ALS_CANDIDATES
from src.models.boosting import BASE_PARAMETERS
from src.models.boosting import CONTEXT_COLUMNS
from src.models.boosting import configured_rows
from src.models.boosting import fit_fixed
from src.models.boosting import fit_on_holdout
from src.models.boosting import load_context
from src.models.boosting import load_rows
from src.models.boosting import make_pool
from src.models.boosting import save_config
from src.models.boosting import save_model
from src.models.boosting import scalar_columns


FEATURES_PATH = PROJECT / 'data' / 'features.parquet'
DEVELOPMENT_TRAIN = ('T1', 'T2')
EVENING_CHECK = ('T3',)
FINAL_TRAIN = (*DEVELOPMENT_TRAIN, *EVENING_CHECK)
OFFICIAL_VALIDATION = ('V',)
SEED = 42
TRIAL_LIMIT = 270
EARLY_STOPPING = 50
RUN_LIMIT = 250
SCORE_COLUMNS = ['auc', 'trees', 'features', 'fit_seconds']
started = perf_counter()
scalars, categories = scalar_columns(FEATURES_PATH)
tabular = [name for name in scalars if not name.startswith('als_') and not name.endswith('_cos')]
cosines = [name for name in scalars if name.endswith('_cos')]
columns = tabular + cosines + list(ALS_CANDIDATES)
development = load_rows(FEATURES_PATH, DEVELOPMENT_TRAIN, [*columns, 'item_id'], categories)
evening = load_rows(FEATURES_PATH, EVENING_CHECK, [*columns, 'item_id'], categories)
context = load_context(FEATURES_PATH, (*DEVELOPMENT_TRAIN, *EVENING_CHECK), CONTEXT_COLUMNS)
for rows in (development, evening):
    rows['item_id'] = rows.item_id.astype('category')
    for column in CONTEXT_COLUMNS:
        rows[column] = context[column].reindex(rows.row_id).to_numpy()
del context
categories = [*categories, 'item_id']
results = []


def evaluate(phase, name, columns, parameters, iterations=TRIAL_LIMIT, patience=EARLY_STOPPING):
    train_pool = make_pool(development, columns, categories, parameters['thread_count'])
    evening_pool = make_pool(evening, columns, categories, parameters['thread_count'])
    model, metrics = fit_on_holdout(train_pool, evening_pool, parameters, iterations, patience, RUN_LIMIT)
    result = {'phase': phase, 'name': name, 'features': len(columns), **metrics}
    results.append(result)
    return model, result


def compare(phase):
    matching = (result for result in results if result['phase'] == phase)
    return pd.DataFrame(matching).set_index('name').sort_values('auc', ascending=False)[SCORE_COLUMNS].round(6)

# %% [markdown]
# ## Почему стенд B давал больше
#
# В B входил порядковый номер запроса в сессии. Стенд сортировал запросы по минуте и считал позицию через `cumcount`. Если запросов несколько в одной минуте, позиция зависит от порядка строк, который датасет не определяет как хронологию. Сравнение ниже оставляет остальные признаки B прежними и заменяет эту позицию числом запросов в строго более ранних минутах. См. [стенд](../scratch/build_cache.py) и [расчет текущего признака](../src/features.py)

# %%
audit_path = PROJECT / 'data' / 'boosting_stand_order_audit.json'
results_path = PROJECT / 'results' / 'boosting_experiments.json'
stand_audit = json.loads(audit_path.read_text(encoding='utf-8')) if audit_path.is_file() else {}
if not stand_audit and results_path.is_file():
    stand_audit = json.loads(results_path.read_text(encoding='utf-8')).get('stand_audit', {})
split_names = {'T3': 'Evening of Oct 20', 'V': 'Official validation'}
method_names = {'original': 'original_order', 'strict_earlier_minutes': 'strictly_earlier_requests', 'without_request_order': 'without_order'}
stand_comparison = [
    {'split': split_names[split], 'request_order': method_names[name], **values}
    for split, result in stand_audit.items()
    for name, values in result['cases'].items()
]
pd.DataFrame(stand_comparison).round(6)

# %% [markdown]
# На официальной валидации строгий счет уменьшил AUC с 0.67957 до 0.66329. На вечернем блоке - с 0.67261 до 0.66107. Счетчик изменился у 3 519 строк в валидации. Их CTR составил 41.5% при 9.0% у остальных строк. В этом сравнении изменен только один признак. В B также считались доступными все метки показов до начала блока. К вечеру 20 октября таких строк 803 056, из них по принятому в CatBoost правилу доступности меток известны 231 764. [Код повторной проверки](../scratch/checks/request_order.py)

# %% [markdown]
# ## Табличная модель и проверка сложности
#
# Сравниваем обычные признаки с контекстом времени, числом известных показов и нативной категорией объявления. `minute_of_day` описывает время суток, `minute_of_block` - время относительно известной границы блока. По отдельности сравниваем нативные категории и более высокий порог one-hot. Для выбранного набора строим кривые качества при разной глубине и числе деревьев

# %%
known_shows = [name for name in CONTEXT_COLUMNS if name not in ('minute_of_day', 'minute_of_block')]
settings = BASE_PARAMETERS | {'depth': 7, 'learning_rate': 0.085, 'l2_leaf_reg': 1.91, 'random_strength': 0.054}
tabular_cases = {
    'base': (tabular, settings),
    'base_one_hot': (tabular, settings | {'one_hot_max_size': 255}),
    'base_and_minute': (tabular + ['minute_of_day'], settings),
    'base_and_block_minute': (tabular + ['minute_of_block'], settings),
    'base_and_known_shows': (tabular + known_shows, settings),
    'base_and_time_and_known_shows': (tabular + known_shows + ['minute_of_day'], settings),
    'base_and_block_minute_and_known_shows': (tabular + known_shows + ['minute_of_block'], settings),
    'base_and_item_id': (tabular + ['item_id'], settings),
    'base_leafwise': (tabular, settings | {'grow_policy': 'Lossguide', 'depth': 8, 'max_leaves': 63, 'min_data_in_leaf': 100}),
}
for name, (feature_names, parameters) in tabular_cases.items():
    _, result = evaluate('tabular', name, feature_names, parameters)

tabular_name = compare('tabular').index[0]
selected_tabular, base_parameters = tabular_cases[tabular_name]
compare('tabular')

# %% [markdown]
# При одинаковых параметрах базовый набор дал 0.64926, порог one-hot 255 - 0.65219, а добавление `item_id` как категории - 0.65243. Дополнительные признаки времени и объема известных показов в этой серии оказались слабее. Из-за небольшого разрыва между первыми двумя вариантами сравнение стоит повторить на другом временном отрезке

# %%
import matplotlib.pyplot as plt

CURVE_DEPTHS = (4, 7, 9)
CURVE_TREES = 240
CURVE_STEP = 10
CURVE_THREADS = 5
excluded = ('grow_policy', 'min_data_in_leaf', 'max_leaves')
curve_parameters = {key: value for key, value in base_parameters.items() if key not in excluded}
curve_parameters |= {'eval_metric': 'AUC:hints=skip_train~false', 'thread_count': CURVE_THREADS}
curve_train = make_pool(development, selected_tabular, categories, CURVE_THREADS)
curve_check = make_pool(evening, selected_tabular, categories, CURVE_THREADS)
trees = [*range(1, CURVE_TREES + 1, CURVE_STEP), CURVE_TREES]
curves = {}
fig, axes = plt.subplots(1, len(CURVE_DEPTHS), figsize=(12, 3.6), sharex=True, sharey=True)
for ax, depth in zip(axes, CURVE_DEPTHS):
    model = CatBoostClassifier(**(curve_parameters | {'depth': depth}), iterations=CURVE_TREES, metric_period=CURVE_STEP, use_best_model=False)
    model.fit(curve_train, eval_set=curve_check)
    scores = model.get_evals_result()
    learn = scores['learn']['AUC']
    check = scores['validation']['AUC']
    curves[str(depth)] = {'trees': trees, 'train': learn, 'evening_check': check}
    ax.plot(trees, learn, label='Обучение')
    ax.plot(trees, check, label='Вечер 20 октября')
    ax.set(title=f'Глубина {depth}', xlabel='Число деревьев')
axes[0].set_ylabel('ROC-AUC')
axes[-1].legend()
fig.tight_layout()
del curve_train, curve_check
fig

# %% [markdown]
# При глубине 7 одно дерево дало 0.62848. ROC-AUC вечернего блока достиг 0.65166 на 51 деревьях и снизился до 0.63796 на 240. Для глубины 9 пик пришелся на 21 деревьев, дальше ROC-AUC снизился с 0.64837 до 0.63379. На обучении метрика продолжала расти, это признак переобучения

# %% [markdown]
# ## Подбор параметров
#
# Optuna меняет глубину, шаг, L2-регуляризацию и случайность выбора разбиений на фиксированном табличном наборе. Останавливаем деревья по вечернему блоку. Смотрим на полный диапазон результатов и проверяем, как меняется AUC выбранной конфигурации при других seed

# %%
TUNING_TRIALS = 9
tuning_keys = ('depth', 'learning_rate', 'l2_leaf_reg', 'random_strength')
trial_columns = [*tuning_keys, 'auc', 'trees', 'fit_seconds']
optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=4))
study.enqueue_trial({name: base_parameters[name] for name in tuning_keys})


def objective(trial):
    selected = {
        'depth': trial.suggest_int('depth', 4, 9),
        'learning_rate': trial.suggest_float('learning_rate', 0.025, 0.19, log=True),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1, 50, log=True),
        'random_strength': trial.suggest_float('random_strength', 0.02, 5, log=True),
    }
    parameters = base_parameters | selected
    _, result = evaluate('tuning', str(trial.number), selected_tabular, parameters)
    trial.set_user_attr('metrics', result)
    return result['auc']


study.optimize(objective, n_trials=TUNING_TRIALS)
tuned = base_parameters | study.best_params
search_table = pd.DataFrame([{'trial': trial.number, **trial.params, **trial.user_attrs['metrics']} for trial in study.trials])
for seed in (17, 91):
    _, result = evaluate('seed', str(seed), selected_tabular, tuned | {'random_seed': seed})
search_table.set_index('trial')[trial_columns].sort_values('auc', ascending=False).round(6)

# %% [markdown]
# ROC-AUC девяти конфигураций на одних и тех же строках лежит в диапазоне 0.65229–0.65408. При смене seed у лучшей конфигурации размах составил 0.00182. Малые разницы при подборе стоит проверять на втором временном отрезке

# %% [markdown]
# ## Проверка эмбеддингов и ALS
#
# CatBoost получает только готовые скалярные сходства или ALS-score. Для текста и фото сходство уже посчитано по полным исходным векторам. Сравниваем табличную модель с косинусами по всей истории, по категории и по показам без клика, а затем проверяем ALS отдельно и вместе с лучшим набором косинусов

# %%
similarity_cases = {
    'tabular': selected_tabular,
    'history_all': selected_tabular + [name for name in cosines if name.startswith('history_all_')],
    'history_category': selected_tabular + [name for name in cosines if name.startswith('history_category_')],
    'no_click_category': selected_tabular + [name for name in cosines if name.startswith('no_click_category_')],
    'all_cosines': selected_tabular + cosines,
}
for name, feature_names in similarity_cases.items():
    _, result = evaluate('similarity', name, feature_names, tuned)

best_similarity = compare('similarity').index[0]
for als in ALS_CANDIDATES:
    _, result = evaluate('als', als, selected_tabular + [als], tuned)
best_als = compare('als').index[0]
if best_similarity != 'tabular':
    combined = similarity_cases[best_similarity] + [best_als]
    _, result = evaluate('similarity', 'best_cosines_and_als', combined, tuned)
else:
    combined = selected_tabular + [best_als]

feature_options = similarity_cases | {als: selected_tabular + [als] for als in ALS_CANDIDATES} | {'best_cosines_and_als': combined}
chosen = max((row for row in results if row['phase'] in ('similarity', 'als')), key=lambda row: row['auc'])
chosen_columns = feature_options[chosen['name']]
pd.concat([compare('similarity'), compare('als')])

# %% [markdown]
# Табличная модель дала 0.65408. Лучший вариант среди наборов косинусов дал 0.65432, лучший ALS-score на той же табличной модели - 0.65453. Набор, выбранный по вечернему блоку - `als_plain_updated_items_updated_users_snapshot`

# %% [markdown]
# ## Важность и итоговая проверка
#
# Используем готовые методы CatBoost и scikit-learn. `PredictionValuesChange` показывает, насколько признак влияет на прогнозы модели. `permutation_importance` измеряет падение ROC-AUC при перемешивании. Группу признаков с низкой важностью проверяем переобучением

# %%
IMPORTANCE_ROWS = 24000
PERMUTATION_REPEATS = 3
IMPORTANCE_THRESHOLD = 0.15
selection_pool = make_pool(development, chosen_columns, categories, tuned['thread_count'])
selected_model = fit_fixed(selection_pool, tuned, chosen['trees'])
del selection_pool
sample = evening.sample(IMPORTANCE_ROWS, random_state=SEED)
permutation = permutation_importance(
    selected_model, sample[chosen_columns], sample.clicked.to_numpy(),
    scoring='roc_auc', n_repeats=PERMUTATION_REPEATS, random_state=SEED,
)
importance = pd.DataFrame({
    'feature': chosen_columns,
    'prediction_values_change': selected_model.get_feature_importance(type='PredictionValuesChange'),
    'permutation_auc_drop': permutation.importances_mean,
    'max_permutation_auc_drop': permutation.importances.max(axis=1),
}).sort_values('permutation_auc_drop', ascending=False)
tabular_importance = importance.loc[importance.feature.isin(selected_tabular)].copy()
removal = tabular_importance.loc[
    tabular_importance.prediction_values_change.le(IMPORTANCE_THRESHOLD) & tabular_importance.max_permutation_auc_drop.le(0), 'feature',
].tolist()
dropped = []
if removal:
    reduced = [name for name in chosen_columns if name not in removal]
    _, pruned = evaluate('pruning', 'without_low_importance', reduced, tuned)
    if pruned['auc'] >= chosen['auc']:
        dropped = removal
        selected_result = pruned
    else:
        selected_result = chosen
else:
    selected_result = chosen
tabular_importance['removed'] = tabular_importance.feature.isin(dropped)
tabular_importance.round(6)

# %%
configuration = {
    'model': tuned,
    'iterations': selected_result['trees'],
    'train_blocks': list(FINAL_TRAIN),
    'scalar_features': chosen_columns,
    'target_encode_fields': [],
    'drop_features': dropped,
}
del development, evening, sample, selected_model
final_train, final_columns, final_categories = configured_rows(FEATURES_PATH, FINAL_TRAIN, configuration)
train_count = len(final_train)
final_train_pool = make_pool(final_train, final_columns, final_categories, tuned['thread_count'])
del final_train
fit_started = perf_counter()
final_model = fit_fixed(final_train_pool, tuned, configuration['iterations'])
fit_seconds = perf_counter() - fit_started
del final_train_pool
validation, _, _ = configured_rows(FEATURES_PATH, OFFICIAL_VALIDATION, configuration)
validation_pool = make_pool(validation, final_columns, final_categories, tuned['thread_count'], with_target=False)
predictions = final_model.predict_proba(validation_pool, thread_count=tuned['thread_count'])[:, 1]
validation_auc = roc_auc_score(validation.clicked, predictions)
save_config(PROJECT / 'config' / 'boosting.yaml', configuration)
save_model(final_model, PROJECT / 'data' / 'catboost_final.cbm')
pd.DataFrame({'row_id': validation.row_id, 'click_probability': predictions}).to_csv(PROJECT / 'data' / 'catboost_val_predictions.csv', index=False)
final_result = {
    'selected_features': chosen['name'], 'tabular_base': tabular_name, 'auc_evening_check': selected_result['auc'],
    'auc_val': validation_auc, 'trees': final_model.tree_count_, 'features': len(final_columns),
    'train_rows': train_count, 'validation_rows': len(validation), 'fit_seconds': round(fit_seconds, 2),
    'elapsed_seconds': round(perf_counter() - started, 2), 'removal_candidates': removal, 'removed': dropped,
}
report = {
    'stand_audit': stand_audit, 'comparisons': results, 'capacity_curves': curves,
    'tuning': {'parameters': tuned, 'trials': search_table.to_dict(orient='records'), 'best_trial': study.best_trial.number},
    'importance': importance.to_dict(orient='records'), 'final': final_result,
}
(PROJECT / 'results' / 'boosting_experiments.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
pd.Series({key: value for key, value in final_result.items() if key not in ('removal_candidates', 'removed')}, dtype=object)

# %% [markdown]
# На официальной валидации ROC-AUC 0.65905. У B с исправленным счетчиком 0.66329, разница CatBoost относительно B составляет -0.00424. Число деревьев и состав признаков выбраны на вечере 20 октября

# %% [markdown]
# ## Что может улучшить качество
#
# Сравнить варианты на двух временных срезах и отдельно на знакомых и новых объявлениях. Для CTR проверить более частое обновление по уже закрытым сессиям с доступными метками. Информация о точном порядке запросов пригодилась бы для оценки коротких повторов, если ее добавит источник. Для эмбеддингов следующий короткий эксперимент - сравнить затухание по давности просмотров с текущими косинусами на строках с историей
