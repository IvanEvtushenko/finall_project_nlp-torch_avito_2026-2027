#!/bin/bash
# Малый шаг обучения (выбран на хвосте train): широкая логрегрессия на корзинах и FM k4 + id объявления, по 3 сида
PY=/home/ivan/Desktop/MIPT_2026-2027_hw/final_project/.venv/bin/python
T=scratch/div/fm/train_fm.py
D='(i|u|ui|uc|us|ub|brand|sub)_(n|clk|n24|n8)|ui_noclk'
$PY $T --model lr --lr 3e-4 --epochs 3 --seeds 0,1,2 --out lr_bins
$PY $T --model fm --k 4 --l2 1e-4 --ids i --drop "$D" --lr 1e-4 --epochs 3 --seeds 0,1,2 --out fm_k4_i_drop_lowlr
