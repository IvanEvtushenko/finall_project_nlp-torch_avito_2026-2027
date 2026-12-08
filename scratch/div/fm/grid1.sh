#!/bin/bash
# Отбор на хвосте train, сид 0
PY=/home/ivan/Desktop/MIPT_2026-2027_hw/final_project/.venv/bin/python
T=scratch/div/fm/train_fm.py
$PY $T --model lr --tail --epochs 6 --lr 3e-3 --out tail
$PY $T --model fm --tail --epochs 4 --lr 1e-3 --l2 1e-3 --out tail
$PY $T --model fm --tail --epochs 4 --lr 1e-3 --l2 1e-2 --out tail
$PY $T --model fm --tail --epochs 4 --lr 1e-3 --k 4 --l2 1e-4 --out tail
$PY $T --model fm --tail --epochs 4 --lr 3e-4 --l2 1e-4 --out tail
