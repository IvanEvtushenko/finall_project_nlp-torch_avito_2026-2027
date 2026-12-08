#!/bin/bash
# Воспроизведение итоговых вариантов папки local (из корня репозитория): кеш матриц + слои сети, kNN на 3 сидах,
# GAM, kNN и RFF в пространстве 40 признаков LightGBM. Около 25 минут без очереди на карту.
set -e
cd /home/ivan/Desktop/MIPT_2026-2027_hw/final_project_eda
P=/home/ivan/Desktop/MIPT_2026-2027_hw/final_project/.venv/bin/python
L=scratch/div/local
export OMP_NUM_THREADS=3
scratch/div/gpu.sh $P $L/emb.py pen 0,1,2                    # кеш npy + предпоследний слой сидов 0-2, ~1 мин
for s in 0 1 2; do scratch/div/gpu.sh $P $L/knn.py emb$s; done # kNN, ~4 мин на сид
$P $L/mk.py u1000 knn_emb emb0 emb1 emb2                       # -> local/knn_emb/pred_*.parquet
$P $L/gam.py                                                   # -> local/gam, local/nb, ~1,5 мин
$P $L/lgbsp.py 40                                              # пространство 40 признаков LightGBM
scratch/div/gpu.sh $P $L/knn.py lgb40                          # ~4,5 мин
$P $L/mk.py g200 knn_lgb40 lgb40
DEV=cpu $P $L/rff.py lgb40 rff_lgb40                           # ~5 мин на процессоре
for v in knn_emb gam knn_lgb40 rff_lgb40; do $P scratch/div/member_eval.py $L/$v local_$v; done
