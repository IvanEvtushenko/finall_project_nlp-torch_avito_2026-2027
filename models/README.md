# Обученные модели

Здесь лежат модели итогового варианта (`config/strict.yaml`, тег s6). По ним получен файл прогноза `results/submission_strict_s6.csv`.

| Файлы в `final/` | Модель |
| --- | --- |
| `nn_seed0.pt` … `nn_seed7.pt` | нейросеть на PyTorch, 8 сидов |
| `xgb_seed0.ubj` … `xgb_seed2.ubj` | XGBoost, 3 сида |
| `lgb_seed0.txt` … `lgb_seed2.txt` | LightGBM, 3 сида |
| `cat_seed0.cbm`, `cat_seed1.cbm` | CatBoost, 2 сида |

Итоговый прогноз — среднее рангов четырёх моделей с равными весами; прогноз каждой модели — среднее по её сидам.

Прогноз из этих файлов без обучения (признаки строятся из сырых данных, модели берутся отсюда):

```bash
python -m src.strict.pipeline --config config/strict_team_build.yaml --predict --models models/final
```

Проверка 09.12: прогноз из этих файлов даёт те же ROC-AUC моделей и смеси до пятого знака (смесь 0,65756 на второй половине `val` и 0,66274 на всём `val`) и тот же порядок строк, что `results/submission_strict_s6.csv`; вероятности расходятся не больше чем на 0,0001. Размеры и контрольные суммы файлов — в `final/manifest.json`.
