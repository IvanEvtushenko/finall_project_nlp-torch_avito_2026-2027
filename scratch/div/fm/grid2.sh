#!/bin/bash
# Проба на всём train (сид 0) для первого замера и отбор вариантов с id и FwFM на хвосте train
PY=/home/ivan/Desktop/MIPT_2026-2027_hw/final_project/.venv/bin/python
T=scratch/div/fm/train_fm.py
$PY $T --model fm --k 4 --l2 1e-4 --epochs 1 --seeds 0 --out fm_k4_noid
$PY $T --model fm --tail --epochs 2 --k 4 --l2 1e-4 --ids i --out tail
$PY $T --model fm --tail --epochs 2 --k 4 --l2 1e-4 --ids ui --out tail
$PY $T --model fm --tail --epochs 2 --k 8 --l2 1e-3 --ids ui --out tail
$PY $T --model fwfm --tail --epochs 2 --k 4 --l2 1e-4 --out tail
$PY $T --model fwfm --tail --epochs 2 --k 4 --l2 1e-4 --ids ui --out tail
$PY $T --model fm --tail --epochs 2 --k 4 --l2 1e-4 --ids ui --onecycle 1 --lr 2e-3 --out tail
