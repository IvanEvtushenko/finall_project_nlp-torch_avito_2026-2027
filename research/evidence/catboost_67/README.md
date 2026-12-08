# Эксперименты с базой из 67 признаков

На T3 оцениваются 269 481 показ 20 октября с 16:00 до конца суток, на V — 200 000 показов 21 октября до 16:00. В основной серии CatBoost число входов базы равно 67, число деревьев — 157. Разность AUC относится к определённым окну, seed и контрольной модели. В таблицах внутри запроса знаменатель ограничен положительно-отрицательными парами одного запроса.

[Общий указатель](../README.md) · [SHA-256 файлов](../SHA256SUMS)

## Журнал команды и ранние локальные проверки

| Файлы | Что измерено и на какой выборке |
|---|---|
| [boosting_experiments.json](boosting_experiments.json) (JSON) | Исходный JSON команды, включая выбор признаков, настройку, важности и финальные показатели. Число сравнений внутри файла зависит от раздела. |
| [team_auc.csv](team_auc.csv) (14 стр.)<br>[catboost_history.csv](catboost_history.csv) (67 стр.) | Извлечение показателей для графиков EDA и расширенный реестр 67 опубликованных оценок. Один вариант может фигурировать в нескольких сериях. Поля fold, evaluation и source_locator задают происхождение значения. |
| [ablation.csv](ablation.csv) (16 стр.)<br>[ablation_slices.csv](ablation_slices.csv) (32 стр.)<br>[within_request_auc.csv](within_request_auc.csv) (8 стр.) | Сокращённая база первого исследования. 16 обучений на двух окнах и двух seed. Отдельно даны срезы и AUC по положительно-отрицательным парам внутри смешанного запроса. |
| [catboost_als_comparison.csv](catboost_als_comparison.csv) (4 стр.) | Сравнение полного CatBoost с ALS и без ALS. Строка задаёт окно и протокол числа деревьев; AUC рассчитан на одном наборе показов для обеих моделей. |

## Полная модель и проверка новых признаков

| Файлы | Что измерено и на какой выборке |
|---|---|
| [catboost_research.csv](catboost_research.csv) (100 стр.)<br>[catboost_research_summary.csv](catboost_research_summary.csv) (25 стр.) | Окно, seed и пара моделей или сводка четырёх сочетаний окна и seed. Разницы считаются относительно reference на тех же показах. |
| [catboost_research_slices.csv](catboost_research_slices.csv) (800 стр.)<br>[catboost_time_slices.csv](catboost_time_slices.csv) (126 стр.)<br>[catboost_within_request.csv](catboost_within_request.csv) (42 стр.) | AUC в подвыборках и четырёхчасовых окнах; отдельная метрика внутри запросов использует pairs положительно-отрицательных пар. |
| [catboost_research_selection.csv](catboost_research_selection.csv) (14 стр.) | Выбор двух разных семейств по T3. Для каждого варианта — разницы с полной моделью и собственным контролем при двух seed. |
| [catboost_research_tree_curves.csv](catboost_research_tree_curves.csv) (32 стр.)<br>[catboost_depth.csv](catboost_depth.csv) (20 стр.) | Оценки префиксов деревьев, моделей другой глубины и их смесей. Точки одной кривой могут относиться к одному обучению. |
| [catboost_brand_swap.csv](catboost_brand_swap.csv) (8 стр.) | Обычный и затухающий CTR пары «бренд × категория». Разницы с базой либо моделью без этого столбца, в том числе на показах с заполненным брендом. |
| [catboost_stand_bridge.csv](catboost_stand_bridge.csv) (8 стр.)<br>[catboost_stand_bridge_blend.csv](catboost_stand_bridge_blend.csv) (12 стр.) | Перенос полей A/B на CatBoost при общем правиле открытия кликов. AUC и интервалы для моделей либо для смесей вероятностей на каждой строке. |
| [catboost_seed_control.csv](catboost_seed_control.csv) (18 стр.)<br>[catboost_blends.csv](catboost_blends.csv) (49 стр.)<br>[catboost_group_offsets.csv](catboost_group_offsets.csv) (11 стр.) | Сравнения смеси с контролем при равном числе моделей, ансамблей и поправок к логарифму шансов. Поправки оценены на T3, объём каждой группы приведён отдельно. |
