# Финальный прогноз и его проверка

> **Важно.** Файлы прогнозов этого ансамбля (`submission.csv`, `submission_v_leader.csv`, `validation_predictions.parquet`) из репозитория убраны: во всех шести компонентах есть размер запроса, а строки той же минуты по уточнению правил 07.12 использовать нельзя. Итоговый прогноз команды — `results/submission_strict_s6.csv`.

Для конкурсной отправки подготовлен **[submission.csv](submission.csv)**. В нём 200 000 строк в порядке шаблона организаторов, два столбца — `row_id` и `click_probability`. Диапазон прогнозов от 0,00320655 до 0,85054280. Правило выбрано по внутреннему вечеру T3. На официальной размеченной V оно дало 0,669591. Скрытый AUC вычисляют организаторы.

| Файл | Для чего нужен |
|---|---|
| [recipe.json](recipe.json) | Результат выбора моделей, весов и поправок. Рабочие поля — `selected = greedy_auc`, `postprocess = raw`, список `chosen` и массив `weights.greedy_auc.default` в том же порядке. В файле сохранены также опробованные правила и исходные имена путей к полному кешу. |
| [submission.csv](submission.csv) | Основной прогноз. SHA-256 `ed707df208f819cfd1ed53cd1d0476fe23f24afd095cb506fd725995d28a3b17`. |
| [submission_v_leader.csv](submission_v_leader.csv) | Диагностический вариант с поправкой на прошлую популярность товара. T3 0,665841, V 0,669748. На V выигрыш к основному +0,000157, парный интервал от −0,000042 до +0,000356. На T3 поправка ухудшила качество. SHA-256 `23eab54b68193d23925bbeef6d96a23f91c9f89495255fd297f0b154f5bdb314`. |
| [replay_inputs.parquet](replay_inputs.parquet) | Ключ показа, шесть вероятностей компонентов и контекст TEST для воспроизведения основного и альтернативного CSV. Техническая колонка `clicked` пуста на всех 200 000 строках. |
| [validation_predictions.parquet](validation_predictions.parquet) | По одной строке на показ T3 и V, поля `row_id`, `fold`, `early_ensemble`, `final_ensemble`. Метки берутся отдельно из файлов организаторов. Позволяет заново посчитать выигрыш и сравнить модели на своих срезах. |
| [verification.json](verification.json) | Размеры, совпадение ключей, AUC, контрольная сумма основного CSV и максимальная погрешность восстановления вероятностей по компонентам. |

## Какие вероятности складываем

Для каждого показа берём взвешенную сумму шести вероятностей. Веса подобраны по всему T3 после выбора правила на поздних часах T3. Нулевые веса других участников отбора сохранены в рецепте. Приведённые AUC рассчитаны для компонентов по отдельности. AUC суммы вычисляется по итоговому ранжированию. [Журнал кандидатов](../evidence/expanded_models/open_leaderboard.csv) · [Проверка правил смешивания](../experiments/ensembles.md)

| Имя в рецепте | Что это за прогноз | Вес | AUC T3 | AUC V |
|---|---|---:|---:|---:|
| `fusion_cat_wide` | Широкий CatBoost на 222 полях, 295 деревьев, среднее по двум seed | 6/18 | 0,663606 | 0,667051 |
| `neural_semantic_aux_s42_91` | Нейросеть с взаимодействиями полей и вниманием к личной истории, два seed | 6/18 | 0,663421 | 0,666463 |
| `cat_wide_native` | CatBoost с нативными категориями, 101 поле | 2/18 | 0,660183 | 0,664489 |
| `release_C_mix60` | LightGBM со смешанным режимом задержки меток при построении признаков обучающих примеров | 2/18 | 0,653323 | 0,658723 |
| `xgb_reg12_smooth_seedmean` | XGBoost, сглаживание, усреднение по seed | 1/18 | 0,660587 | 0,665491 |
| `purged_extra_two` | LightGBM со случайными порогами, два seed, из обучения исключили сессии, пересекающие границу | 1/18 | 0,663503 | 0,666883 |

Вариант `fusion_cat_wide_extended` на 400 деревьях показал 0,663604 / 0,667500. Правило отбора по всему T3 выбрало для итоговой смеси `fusion_cat_wide`. Буква C в имени `release_C_mix60` обозначает эксперимент с задержкой обратной связи. Ретроспективный стенд C Ивана, использовавший будущие показы, описан отдельно. [Сравнение длин CatBoost](../evidence/expanded_models/open_fusion_cat_final.csv) · [Описание A/B/C](../experiments/team_baselines.md)

## Как проверить

**Прогноз TEST.** Быстрая команда `replay` берёт упакованные шесть столбцов, применяет сохранённый рецепт, пересобирает оба CSV и сравнивает их с эталонами. Для проверки только самих опубликованных здесь байтов из этой папки можно выполнить `shasum -a 256 submission.csv submission_v_leader.csv`. [Команды сборки и проверок](../reproduce/README.md)

**AUC на двух окнах.** Пример запускается из каталога, где рядом лежат `research/` и `data/`, с pandas, pyarrow и scikit-learn. Объединение по ключу учитывает перестановки строк и проверяет полноту и уникальность. Оно позволяет пересчитать ранний и основной AUC непосредственно по исходной разметке.

```python
import pandas as pd
from sklearn.metrics import roc_auc_score

predictions = pd.read_parquet("research/final/validation_predictions.parquet")
train = pd.read_parquet("data/train.parquet", columns=["row_id", "day_index", "hour", "clicked"])
targets = {
    "T3": train.loc[(train.day_index == 1) & (train.hour >= 16), ["row_id", "clicked"]],
    "V": pd.read_parquet("data/val.parquet", columns=["row_id", "clicked"]),
}
for fold, labels in targets.items():
    scores = predictions.loc[predictions.fold == fold]
    paired = labels.merge(scores, on="row_id", how="outer", validate="one_to_one", indicator=True)
    assert (paired["_merge"] == "both").all()
    early = roc_auc_score(paired.clicked, paired.early_ensemble)
    final = roc_auc_score(paired.clicked, paired.final_ensemble)
    print(f"{fold}  n={len(paired)}  early={early:.6f}  final={final:.6f}  delta={final-early:+.6f}")
```

| Окно | Показы | Клики | Ранняя смесь | Финальная смесь | Δ AUC |
|---|---:|---:|---:|---:|---:|
| T3 | 269 481 | 25 798 | 0,655214 | 0,666153 | +0,010939 |
| V | 200 000 | 19 229 | 0,660088 | 0,669591 | +0,009503 |
