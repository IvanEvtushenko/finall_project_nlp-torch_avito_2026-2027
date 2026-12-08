#!/bin/bash
# Регуляризация на хвосте train, сид 0: FM k4 + id объявления, без счётчиков меток
PY=/home/ivan/Desktop/MIPT_2026-2027_hw/final_project/.venv/bin/python
T=scratch/div/fm/train_fm.py
D='(i|u|ui|uc|us|ub|brand|sub)_(n|clk|n24|n8)|ui_noclk'
$PY $T --model fm --tail --epochs 4 --k 4 --ids i --drop "$D" --l2 1e-3 --l2lin 1e-4 --out tail
$PY $T --model fm --tail --epochs 4 --k 4 --ids i --drop "$D" --l2 1e-3 --l2lin 1e-3 --out tail
$PY $T --model fm --tail --epochs 4 --k 4 --ids i --drop "$D" --l2 1e-2 --l2lin 1e-2 --out tail
$PY $T --model fm --tail --epochs 4 --k 4 --ids i --drop "$D" --l2 1e-3 --l2lin 1e-3 --lr 3e-4 --out tail
$PY $T --model fm --tail --epochs 4 --k 8 --ids i --drop "$D" --l2 1e-2 --l2lin 1e-3 --batch 16384 --lr 2e-3 --out tail
