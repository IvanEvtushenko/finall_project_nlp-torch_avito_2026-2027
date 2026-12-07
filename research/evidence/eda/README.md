# Данные и результаты EDA

В таблицах строки исходного лога считаются показами. CTR равен clicks / labelled. Для подсчёта истории на устройство, пар показов или числа уникальных объявлений знаменатель указан отдельно. У test только показы и покрытие. Пустое значение CTR на test связано с отсутствием разметки.

[Общий указатель](../README.md) · [SHA-256 файлов](../SHA256SUMS)

## Состав и качество исходных таблиц

| Файлы | Что измерено и на какой выборке |
|---|---|
| [input_checks.json](input_checks.json) (JSON) | Байты и SHA-256 исходных файлов, число строк Parquet и результат проверки инвариантности к перестановке внутри минуты. |
| [inventory.csv](inventory.csv) (3 стр.) | Показы, размеченные показы, клики и уникальные устройства, объявления, сессии и запросы по файлу. |
| [raw_profile_files.csv](raw_profile_files.csv) (4 стр.) | Одна строка на исходный Parquet. Размер в байтах, число строк и столбцов, наличие метки. |
| [raw_profile_fields.csv](raw_profile_fields.csv) (125 стр.)<br>[column_quality.csv](column_quality.csv) (119 стр.) | Одна строка на поле и файл. Тип, число строк, заполненность, число различных значений. В детальном профиле есть частоты и характеристики строк. |
| [raw_profile_numeric.csv](raw_profile_numeric.csv) (24 стр.)<br>[numeric_quantiles.csv](numeric_quantiles.csv) (15 стр.) | Распределение каждого числового поля по заполненным конечным значениям внутри файла. |
| [raw_profile_time.csv](raw_profile_time.csv) (3 стр.) | Время первого и последнего показа, число наблюдаемых и пустых минут внутри официального периода. |
| [hourly.csv](hourly.csv) (72 стр.)<br>[categories.csv](categories.csv) (12 стр.)<br>[raw_profile_category.csv](raw_profile_category.csv) (12 стр.) | Число показов, кликов и CTR по часам или категориям. Для категории отдельно приведены цены и заполненность полей. |
| [request_session.csv](request_session.csv) (3 стр.)<br>[overlap.csv](overlap.csv) (12 стр.) | Число запросов и сессий; доли строк и уникальных ключей целевой выборки, встретившихся в исходной. |
| [brand.csv](brand.csv) (4 стр.)<br>[brand_support.csv](brand_support.csv) (2 стр.) | Заполненность бренда по категории и число разных объявлений в расчёте на бренд. |
| [raw_profile_history.csv](raw_profile_history.csv) (3 стр.)<br>[history_units.csv](history_units.csv) (3 стр.) | Целостность списка просмотров и его ключей, число событий при подсчёте по показам или один раз по устройству, охват истории и сессий. |
| [raw_profile_history_match.csv](raw_profile_history_match.csv) (24 стр.) | Число кликов и показов в группах по доле совпадающей категории в истории и наличию точного совпадения объявления. |

## Повторы, запросы и доступность прошлого

| Файлы | Что измерено и на какой выборке |
|---|---|
| [repeats.csv](repeats.csv) (4 стр.)<br>[cold.csv](cold.csv) (42 стр.) | CTR по наличию показа пары в более раннюю минуту; CTR и объёмы по новизне устройства, объявления и наличию выданной истории. |
| [legacy_first.csv](legacy_first.csv) (3 стр.)<br>[pair_roles.csv](pair_roles.csv) (4 стр.) | Ретроспективный отбор первых и последующих появлений пары. Знаменатель — показы выбранной роли или способа отбора. |
| [gap_bins.csv](gap_bins.csv) (37 стр.) | Клики и размеченные показы по дню, интервалу до повторного показа и совпадению сессии. |
| [repeat_threshold.csv](repeat_threshold.csv) (6 стр.)<br>[threshold_sensitivity.csv](threshold_sensitivity.csv) (24 стр.)<br>[repeat_cutoff.csv](repeat_cutoff.csv) (60 стр.) | CTR для быстрых и более поздних повторов. В отдельной таблице — log loss при порогах 1–30 минут и при неизменных вероятностях первого дня. |
| [matched_pairs.csv](matched_pairs.csv) (2 стр.)<br>[matched_request_sizes.csv](matched_request_sizes.csv) (6 стр.) | Единица — пара из двух показов устройства и объявления в одну минуту. Часть показателей условна на одном клике и различии размеров двух запросов. |
| [ties_pairs_train.csv](ties_pairs_train.csv) (6 стр.)<br>[ties_pairs_val.csv](ties_pairs_val.csv) (5 стр.) | Пары и показы по числу одновременных строк и исходам клика. Train и V вынесены в разные файлы. |
| [tied_mass.csv](tied_mass.csv) (12 стр.)<br>[tie_audit.csv](tie_audit.csv) (6 стр.) | Доля показов и всех кликов блока, приходящаяся на несколько запросов одной сессии в минуту; строки, у которых сменилось значение порядкового признака. |
| [request_strata.csv](request_strata.csv) (480 стр.)<br>[request_standardized.csv](request_standardized.csv) (6 стр.) | CTR на один размеченный показ внутри размера запроса, категории и часа; среднее при общем составе страт и объём общего покрытия. |
| [prior_context.csv](prior_context.csv) (36 стр.)<br>[peer_context.csv](peer_context.csv) (20 стр.)<br>[peer_standardized.csv](peer_standardized.csv) (4 стр.) | CTR при разных свойствах предыдущей минуты сессии и соседей видимого запроса. Для стандартизации отдельно указаны исходная и общая выборки. |
| [label_coverage.csv](label_coverage.csv) (8 стр.) | Предыдущие размеченные показы по тому, доступны ли их исходы к границе блока. Доля и CTR внутри соответствующей группы. |
| [idea_coverage.csv](idea_coverage.csv) (33 стр.) | Одна строка на условие, блок и популяцию. Числитель covered — показы, на которых возможен расчёт. Знаменатель rows — показы соответствующей популяции. |

## Профили просмотров и ALS

| Файлы | Что измерено и на какой выборке |
|---|---|
| [vector_audit.csv](vector_audit.csv) (2 стр.) | Единица — объявление в справочнике. По тексту и фото даны размерность, нулевые векторы и нормы. |
| [profile_coverage.csv](profile_coverage.csv) (32 стр.)<br>[profile_ctr.csv](profile_ctr.csv) (32 стр.) | Доля показов с доступным профилем при заданной длине истории и CTR по квартилям сходства среди показов с обоими профилями данной модальности. |
| [profile_age.csv](profile_age.csv) (20 стр.)<br>[recency_profiles.csv](recency_profiles.csv) (4 стр.) | CTR и среднее сходство по давности подходящего просмотра; парный AUC обычного и взвешенного сходства на общих покрытых показах. |
| [brand_recency.csv](brand_recency.csv) (6 стр.) | Парное сравнение обычного и взвешенного по давности CTR бренда в категории на одинаковых показах с заполненным брендом. |
| [als_cold.csv](als_cold.csv) (24 стр.)<br>[als_replay.csv](als_replay.csv) (24 стр.) | Охват вариантов ALS по новизне устройства и наличию истории; для AUC указано, взяты ли все показы, общее покрытие или только новые покрытые строки. |

## Новые проверки из второго EDA

| Файлы | Что измерено и на какой выборке |
|---|---|
| [research_context_price.csv](research_context_price.csv) (96 стр.)<br>[research_context_price_matched.csv](research_context_price_matched.csv) (4 стр.) | Показы и клики по отношению цены кандидата к медиане истории или соседей. Сопоставленная таблица сравнивает цены по истории при ≥3 просмотрах, на общих стратах подкатегории, квартиля цены и четырёхчасового окна. |
| [research_context_ctr.csv](research_context_ctr.csv) (18 стр.)<br>[research_context_audit.csv](research_context_audit.csv) (6 стр.) | Покрытие и самостоятельный AUC сглаженных CTR по подкатегории, диапазону цены и доставке. Аудит показывает число уже открытых меток и максимальную использованную минуту. |
| [research_stand_labels.csv](research_stand_labels.csv) (25 стр.) | Для каждого блока и ключа — число прошлых и открытых меток, число показов, где ключ известен, и объём доступной истории. |
| [research_context_popularity.csv](research_context_popularity.csv) (15 стр.)<br>[research_stand_popularity_adjusted.csv](research_stand_popularity_adjusted.csv) (6 стр.) | Число показов, доля и CTR по изменению популярности товара. Сопоставление групп по подкатегории и часу использует общую область наблюдений. |
| [research_profile_coverage.csv](research_profile_coverage.csv) (6 стр.)<br>[research_profile_auc.csv](research_profile_auc.csv) (12 стр.) | Число показов с валидными векторами других товаров и парный AUC среднего, максимума и среднего трёх ближайших. В полях auc_equal_count пары имеют ровно одинаковое число валидных разных товаров. |
| [research_profile_ctr.csv](research_profile_ctr.csv) (16 стр.)<br>[research_profile_recency.csv](research_profile_recency.csv) (4 стр.) | CTR по квартилям разности максимального и среднего косинуса при ≥4 товарах; свежесть текстового профиля при одинаковом составе категорий, часов и длин истории. |
