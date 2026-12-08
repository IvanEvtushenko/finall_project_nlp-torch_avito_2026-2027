# Расширенные модели и ансамбли

Для общего ROC-AUC участвуют все пары «клик — отсутствие клика» оцениваемого периода; равные предсказания дают половину балла. T3 содержит 269 481 показ, V — 200 000, TEST — 200 000 без меток. Внутренние части T3 и сегменты используют собственное число строк. Пустые AUC и log loss на TEST ожидаемы. Строки журналов могут представлять этап подбора, эпоху, префикс деревьев или повторную оценку прогноза. Суммировать их как независимые обучения нельзя.

[Общий указатель](../README.md) · [SHA-256 файлов](../SHA256SUMS)

## Общий выбор и смеси

| Файлы | Что измерено и на какой выборке |
|---|---|
| [open_leaderboard.csv](open_leaderboard.csv) (50 стр.)<br>[open_leaderboard_slices.csv](open_leaderboard_slices.csv) (700 стр.) | Таблица моделей на T3 и V и качество на сегментах. В общей таблице delta дана относительно прежней смеси шести CatBoost, а в срезах reference_auc рассчитан на тех же показах сегмента. |
| [open_final_comparisons.csv](open_final_comparisons.csv) (8 стр.)<br>[open_final_segments.csv](open_final_segments.csv) (39 стр.) | Парные сравнения выбранной схемы и альтернатив. Сегменты включают долю всех показов окна и средний прогноз, на размеченных окнах также CTR и AUC. |
| [open_blend_selection.csv](open_blend_selection.csv) (8 стр.)<br>[open_blend_adjustments.csv](open_blend_adjustments.csv) (4 стр.)<br>[open_blend_leave_one_out.csv](open_blend_leave_one_out.csv) (12 стр.) | Способы смешивания, выбор поправки на части T3 и вклад участника при его исключении. Оценки зависят от того, какие модели уже включены в смесь. |

## Бустинг на расширенных входах

| Файлы | Что измерено и на какой выборке |
|---|---|
| [open_cat_scores.csv](open_cat_scores.csv) (128 стр.)<br>[open_cat_final.csv](open_cat_final.csv) (6 стр.)<br>[open_cat_slices.csv](open_cat_slices.csv) (24 стр.)<br>[open_cat_ablation.csv](open_cat_ablation.csv) (2 стр.) | Поиск параметров CatBoost и сравнение лучших вариантов на всём окне и на подвыборках. Срезы и абляции указывают свою базу. |
| [open_boost_runs.csv](open_boost_runs.csv) (144 стр.)<br>[open_boost_capacity.csv](open_boost_capacity.csv) (35 стр.)<br>[open_boost_selection.csv](open_boost_selection.csv) (8 стр.) | Движок, набор признаков, окно, seed и число деревьев. Кривые и выбранные на T3 конфигурации являются выборками из экспериментов. |
| [open_boost_final.csv](open_boost_final.csv) (18 стр.)<br>[open_boost_seedmean.csv](open_boost_seedmean.csv) (2 стр.)<br>[open_boost_ablation.csv](open_boost_ablation.csv) (8 стр.) | Различия финалистов с указанной базой, AUC среднего вероятностей двух seed и потери при удалении семейств признаков. |
| [open_joint.csv](open_joint.csv) (34 стр.)<br>[open_feedback_search.csv](open_feedback_search.csv) (37 стр.) | Совместные наборы входов и опыты с доступной обратной связью. В каждой строке заданы окно, объём обучения и число оцениваемых показов. |
| [open_extra.csv](open_extra.csv) (21 стр.)<br>[open_extra_contrasts.csv](open_extra_contrasts.csv) (2 стр.)<br>[open_extra_semantic_effect.csv](open_extra_semantic_effect.csv) (8 стр.) | Дополнительные модели семейства Extra Trees и сравнения на общих показах. Число исключённых строк и пересекающих границу сессий относится к обучающей части. |

## Гибридный CatBoost

| Файлы | Что измерено и на какой выборке |
|---|---|
| [open_fusion_cat_all_runs.csv](open_fusion_cat_all_runs.csv) (57 стр.) | Объединённый журнал фаз поиска, сравнения и финального обучения. Указаны окно, seed, число признаков и деревьев, объёмы fit и held. |
| [open_fusion_cat_runs.csv](open_fusion_cat_runs.csv) (44 стр.)<br>[open_fusion_cat_extended.csv](open_fusion_cat_extended.csv) (5 стр.) | Основной и дополнительный журналы того же семейства. При подсчёте запусков используйте объединённый журнал, чтобы не учитывать одинаковые записи дважды. |
| [open_fusion_cat_worker_V_1701.csv](open_fusion_cat_worker_V_1701.csv) (2 стр.)<br>[open_fusion_cat_worker_V_2027.csv](open_fusion_cat_worker_V_2027.csv) (2 стр.)<br>[open_fusion_cat_worker_TEST_1701.csv](open_fusion_cat_worker_TEST_1701.csv) (2 стр.)<br>[open_fusion_cat_worker_TEST_2027.csv](open_fusion_cat_worker_TEST_2027.csv) (2 стр.) | Частичные журналы независимых запусков. Имя задаёт окно оценки и seed, в строке указаны число деревьев и выборка. Для TEST отсутствуют метки. |
| [open_fusion_cat_final.csv](open_fusion_cat_final.csv) (6 стр.)<br>[open_fusion_cat_slices.csv](open_fusion_cat_slices.csv) (36 стр.)<br>[open_fusion_cat_importance.csv](open_fusion_cat_importance.csv) (222 стр.) | Финальное сравнение и срезы по показам. Важность измерена по одному признаку на строку, шкала важности отличается от разницы ROC-AUC при переобучении. |

## Предыдущие просмотры, контекст и доступность исходов

| Файлы | Что измерено и на какой выборке |
|---|---|
| [open_history_dictionary.csv](open_history_dictionary.csv) (28 стр.)<br>[open_history_feature_audit.csv](open_history_feature_audit.csv) (120 стр.)<br>[open_history_propagation_audit.csv](open_history_propagation_audit.csv) (16 стр.) | Определения признаков и момент их доступности, покрытие и отдельный AUC. В аудите срезов auc_on_finite вычислен по показам, где признак определён. |
| [open_history_profile_integrity.csv](open_history_profile_integrity.csv) (3 стр.)<br>[open_history_interest_segments.csv](open_history_interest_segments.csv) (12 стр.) | Согласованность исходной истории повторных устройств между файлами и CTR среди показов с выбранным типом интереса. |
| [open_history_results.csv](open_history_results.csv) (46 стр.)<br>[open_history_paired.csv](open_history_paired.csv) (16 стр.) | Прогоны по группам исторических признаков, сравнимые AUC и интервалы. Поле pred сохраняет исторический локатор кеша прогона. |
| [open_history_gate.csv](open_history_gate.csv) (10 стр.)<br>[open_history_base_overlay.csv](open_history_base_overlay.csv) (14 стр.)<br>[open_history_selected_overlay.csv](open_history_selected_overlay.csv) (14 стр.)<br>[open_history_overlay_transfer.csv](open_history_overlay_transfer.csv) (44 стр.) | Веса и фильтры для прибавления исторического сигнала к прежней базе или выбранной смеси. active — число показов, куда применена поправка. |
| [open_context_audit.csv](open_context_audit.csv) (21 стр.)<br>[open_context_row_alignment.csv](open_context_row_alignment.csv) (4 стр.)<br>[open_context_release.csv](open_context_release.csv) (5 стр.)<br>[open_context_selection.json](open_context_selection.json) (JSON) | Наличие контекста, сверка строк по полям и доступность исходов в начале блока. JSON фиксирует параметры варианта, отобранного в этом семействе. |
| [open_context_echo_audit.csv](open_context_echo_audit.csv) (24 стр.)<br>[open_context_echo_standardized.csv](open_context_echo_standardized.csv) (12 стр.) | Самостоятельный AUC сигналов предшествующего поведения на строках с определённым значением. Сопоставленный CTR приведён для общих страт. |
| [open_context_metrics.csv](open_context_metrics.csv) (17 стр.)<br>[open_context_nominees.csv](open_context_nominees.csv) (2 стр.)<br>[open_context_slices.csv](open_context_slices.csv) (14 стр.) | Прогоны контекстных моделей, результаты кандидата и AUC для отдельных групп запросов и доступной истории. |
| [open_context_lift_grid.csv](open_context_lift_grid.csv) (6 стр.)<br>[open_context_lift_auc.csv](open_context_lift_auc.csv) (2 стр.) | Настройка силы поправки на T3 и перенос в V. В grid отдельно указаны результаты для ранней и поздней части периода. |
| [open_context_peer_grid_legacy.csv](open_context_peer_grid_legacy.csv) (21 стр.)<br>[open_context_peer_grid_selected.csv](open_context_peer_grid_selected.csv) (21 стр.)<br>[open_context_peer_adjustment_legacy.csv](open_context_peer_adjustment_legacy.csv) (2 стр.)<br>[open_context_peer_adjustment_selected.csv](open_context_peer_adjustment_selected.csv) (2 стр.) | Подбор поправки по соседям в запросе на частях T3 и проверка фиксированного веса. Исходная и выбранная смеси оцениваются отдельно. |
| [open_visibility_audit.csv](open_visibility_audit.csv) (32 стр.)<br>[open_release_sources.csv](open_release_sources.csv) (10 стр.) | Сколько прошлых меток открыто по заданному правилу и когда. past_used относится к историческим показам, held_supported_rows — к проверочным. |
| [open_release_metrics.csv](open_release_metrics.csv) (32 стр.)<br>[open_release_shortlist.csv](open_release_shortlist.csv) (8 стр.)<br>[open_release_diagnostics.csv](open_release_diagnostics.csv) (8 стр.)<br>[open_released_training.csv](open_released_training.csv) (3 стр.) | Модельные проверки договора о доступности меток, диагностические альтернативы, ограничение самой обучающей выборки. В released_training оценка на одних и тех же 269 481 показах T3. |

## Содержание объявлений, разреженные модели и нейронные сети

| Файлы | Что измерено и на какой выборке |
|---|---|
| [open_semantic_single.csv](open_semantic_single.csv) (72 стр.)<br>[open_semantic_boost.csv](open_semantic_boost.csv) (84 стр.)<br>[open_semantic_contrasts.csv](open_semantic_contrasts.csv) (24 стр.) | Самостоятельные сигналы и обучение с признаками содержания и графа. Срезы привязаны к полю segment, интервалы — к конкретной паре предсказаний. |
| [open_semantic_cat.csv](open_semantic_cat.csv) (8 стр.)<br>[open_semantic_cat_contrasts.csv](open_semantic_cat_contrasts.csv) (2 стр.)<br>[open_semantic_purge.csv](open_semantic_purge.csv) (3 стр.) | Версия CatBoost, парная разница и чувствительность к удалению обучающих строк в пересекающих границу сессиях. |
| [open_sparse_runs.csv](open_sparse_runs.csv) (27 стр.)<br>[open_sparse_summary.csv](open_sparse_summary.csv) (40 стр.) | Линейные и факторизационные модели на разреженных полях. В сводке приведены доля добавляемого прогноза, корреляция с базой, AUC и число показов. |
| [open_sparse_ffm.csv](open_sparse_ffm.csv) (10 стр.)<br>[open_sparse_leaves.csv](open_sparse_leaves.csv) (32 стр.)<br>[open_sparse_pairwise.csv](open_sparse_pairwise.csv) (20 стр.) | Полевые факторизационные модели, разреженные признаки листьев деревьев и парная функция потерь. Каждая строка задаёт набор полей, эпоху и окно проверки. |
| [open_neural_scores.csv](open_neural_scores.csv) (36 стр.)<br>[open_neural_epochs.csv](open_neural_epochs.csv) (83 стр.)<br>[open_neural_finalists.csv](open_neural_finalists.csv) (6 стр.) | Прогоны сетей, качество по эпохам и оценка выбранных ансамблей seed. Несколько эпох одного обучения относятся к одной траектории модели. |
| [open_neural_contrasts.csv](open_neural_contrasts.csv) (12 стр.)<br>[open_neural_segments.csv](open_neural_segments.csv) (120 стр.) | Сравнение архитектур на одинаковых показах и диагностика по сегментам. Поле rows — размер сегмента, event_count — число кликов. |
