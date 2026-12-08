#!/bin/bash
# Итоговый вариант fwfm_k4_i_drop: поля (~20 с, процессор) и FwFM k4 + id объявления, 1 эпоха, 5 сидов (~40 с на карте + очередь).
# Запуск из корня репозитория: scratch/div/fm/run_final.sh
set -e
PY=/home/ivan/Desktop/MIPT_2026-2027_hw/final_project/.venv/bin/python
OMP_NUM_THREADS=3 $PY scratch/div/fm/prep.py
scratch/div/gpu.sh $PY scratch/div/fm/train_fm.py --model fwfm --k 4 --l2 1e-4 --ids i \
  --drop '(i|u|ui|uc|us|ub|brand|sub)_(n|clk|n24|n8)|ui_noclk' --epochs 1 --seeds 0,1,2,3,4 --out fwfm_k4_i_drop
# замер: $PY scratch/div/member_eval.py scratch/div/fm/fwfm_k4_i_drop <имя>
