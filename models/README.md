# Обученные модели облегчённого варианта

Здесь лежат две модели варианта для прода (`config/prod.yaml`). По ним получен файл прогноза `results/submission_strict_prod.csv`.

| Файл в `prod/` | Модель |
| --- | --- |
| `nn_seed0.pt` | нейросеть на PyTorch, один сид |
| `lgb_seed0.txt` | LightGBM, один сид |

Прогноз — среднее рангов двух моделей с равными весами.

Прогноз из этих файлов без обучения (признаки строятся из сырых данных, модели берутся отсюда):

```bash
python -m src.strict.pipeline --config config/prod.yaml --predict --models models/prod
```

Проверка 09.12: прогноз из этих файлов побайтно совпал с `results/submission_strict_prod.csv`; ROC-AUC смеси 0,65778 на второй половине `val` и 0,66303 на всём `val`. Размеры и контрольные суммы файлов — в `prod/manifest.json`.
