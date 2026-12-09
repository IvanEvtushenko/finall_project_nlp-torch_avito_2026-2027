# Итоговый проект: прогноз клика по объявлению Авито

Курсы «Практический ML» и «Инструменты ML и DL», команда из трёх человек. Сроки: EDA и GitHub до 08.12 23:59, защита 10.12 в 19:00.

Каждый работает в своей ветке от `develop`. Готовые изменения объединяем в `develop`.

## Итоговый прогноз

Итоговый файл считает конвейер [`src/strict/`](src/strict/): одна команда строит признаки, обучает четыре модели (нейросеть на PyTorch, XGBoost, LightGBM, CatBoost), усредняет их ранги и пишет прогноз для `test`. Признаки берутся из текущей строки, истории, эмбеддингов и строк строго более ранних минут, метки `val` и `test` в признаки не идут; это проверяет этап `audit`.

Запуск из корня репозитория, Python 3.12. Файлы организаторов (`train.parquet`, `val.parquet`, `test.parquet`, `item_embeddings.parquet`, `sample_submission.csv`) лежат в `data/raw/`.

```bash
pip install -r research/reproduce/requirements/main.txt
pip install -r src/strict/requirements.txt
python -m src.strict.pipeline --config config/strict_team_build.yaml --smoke   # проба на малых моделях, несколько минут
python -m src.strict.pipeline --config config/strict_team_build.yaml           # всё от сырых данных, около 30 минут
python -m src.strict.pipeline --config config/strict_team_build.yaml --predict # прогноз из сохранённых моделей без обучения
```

| Что | Где |
| --- | --- |
| Настройки: пути, признаки, блоки обучения, параметры и сиды моделей | [config/strict.yaml](config/strict.yaml), эксперименты в [config/experiments/](config/experiments/) |
| Файл прогноза, 200 000 строк `row_id,click_probability` | [results/submission_strict_s6.csv](results/submission_strict_s6.csv) |
| AUC моделей и смеси, проверки правил | [results/strict_s6.json](results/strict_s6.json) |
| Обученные модели | `data/strict/stages/<модель>/<ключ>/models/`, в git не попадают |
| Реестр экспериментов | [results/experiments.csv](results/experiments.csv), описание в [results/README.md](results/README.md) |
| Этапы, переиспользование, проверка с чистого клона | [src/strict/README.md](src/strict/README.md) |

Конфиг `strict_team_build.yaml` строит признаки команды их кодом из `research/reproduce` и пишет `results/submission_strict_s6_team_build.csv`. При проверке с чистого клона он совпал с файлом из таблицы: AUC до пятого знака, ранговая корреляция прогнозов 1,0. `config/strict.yaml` делает то же, но берёт готовую таблицу признаков команды из `data/strict/`.

ROC-AUC смеси на `val`: 0,6627 на всех 200 000 строках и 0,6576 на второй половине (140 438 строк), где метки для признаков отстают на 16-24 часа, как у `test`.

## Облегчённый вариант для прода

Ветка `prod` добавляет конфиг [config/prod.yaml](config/prod.yaml): одна нейросеть и один LightGBM на тех же 313 признаках, смесь по рангам поровну. Это решение мы предлагаем нести в прод: качество то же, что у итоговой смеси, а моделей две вместо шестнадцати.

```bash
python -m src.strict.pipeline --config config/prod.yaml
```

| | Итоговая смесь, 16 моделей | Облегчённый вариант, 2 модели |
| --- | --- | --- |
| ROC-AUC, весь `val` (200 000 строк) | 0,6627 | 0,6630 |
| ROC-AUC, вторая половина `val` (140 438 строк) | 0,6576 | 0,6578 |
| Время прогноза, мс на 1000 строк на одном потоке | 331 | 71 |
| Одно переобучение, ядро-минут | 198 | 17 |

Разница в качестве меньше шума замера (около 0,0005). Файл прогноза: `results/submission_strict_prod.csv`. Обученные модели этого варианта лежат в [models/prod/](models/prod/); прогноз из них без обучения: `python -m src.strict.pipeline --config config/prod.yaml --predict --models models/prod`. Замеры времени, перевод в клики и вклад каждого источника признаков лежат в [scratch/prod/](scratch/prod/): `cost.py`, `points.py`, `clicks.py`, `lofo.py`.

## Структура проекта

- [data/](data/) - сюда кладем выданные файлы Parquet и CSV. Правила исключения заданы в корневом [`.gitignore`](.gitignore).
- [analysis/](analysis/) - ноутбуки для исследования и экспериментов.
  - [eda.ipynb](analysis/eda.ipynb) - исследование данных и графики для сдачи.
  - [boosting.ipynb](analysis/boosting.ipynb) - эксперименты с CatBoost, проверка признаков и подбор параметров.
  - [mlp.ipynb](analysis/mlp.ipynb) - эксперименты с MLP на PyTorch и сравнение с бустингом.
- [config/](config/) - параметры запусков. В [boosting.yaml](config/boosting.yaml) зафиксированы настройки CatBoost и набор признаков. Отдельные признаки можно отключить через `drop_features`.
- [results/](results/) - [оценка ALS](results/als.md) и [результаты экспериментов CatBoost](results/boosting_experiments.json).
- [requirements.txt](requirements.txt) - зависимости для оценки и текущего стенда. Зависимости итогового конвейера - в [src/strict/requirements.txt](src/strict/requirements.txt).
- [docs/](docs/) - задание, критерии, [описание данных](docs/README.md) и [список признаков](docs/features.md).
- [scratch/](scratch/) - временная папка для чернового анализа, разовых проверок и рабочих скриптов. Здесь лежат [первые находки](scratch/findings.md) и стенд для проверки признаков. Папку планируем убрать перед сдачей.

## Код в `src/`

```text
src/
  data.py                       чтение Parquet и эмбеддингов
  features.py                   расчет признаков для обеих групп моделей
  profiles.py                   векторы истории и косинусы
  models/
    als.py                      обучение и оценка implicit ALS
    boosting.py                 CatBoost с категориальными признаками
    nn.py                       MLP на PyTorch
  strict/                       итоговый конвейер: признаки, четыре модели, смесь, проверки правил
  train.py                      обучение, оценка и сохранение модели
  predict.py                    прогноз для test и запись submission.csv
  evaluate.py                   ROC-AUC по готовым прогнозам для val
```

В ноутбуках запускаем эксперименты и сравниваем результаты. Общая подготовка признаков и временных блоков находится в `src/`. Для CatBoost те же настройки из YAML используются при обучении и прогнозе. При подготовке прогноза для `test` к обучающим блокам можно добавить `val`.
