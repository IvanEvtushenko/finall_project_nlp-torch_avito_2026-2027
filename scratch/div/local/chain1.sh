#!/bin/bash
# последовательная очередь шагов на карте: слой h1 сида 0 -> kNN h1e0 -> kNN emb1 -> kNN emb2
export OMP_NUM_THREADS=3
cd /home/ivan/Desktop/MIPT_2026-2027_hw/final_project_eda
scratch/div/gpu.sh /home/ivan/Desktop/MIPT_2026-2027_hw/final_project/.venv/bin/python scratch/div/local/emb.py h1 0 > scratch/div/local/emb_h1.log 2>&1
scratch/div/gpu.sh /home/ivan/Desktop/MIPT_2026-2027_hw/final_project/.venv/bin/python scratch/div/local/knn.py h1e0 > scratch/div/local/knn_h1e0.log 2>&1
scratch/div/gpu.sh /home/ivan/Desktop/MIPT_2026-2027_hw/final_project/.venv/bin/python scratch/div/local/knn.py emb1 > scratch/div/local/knn_emb1.log 2>&1
scratch/div/gpu.sh /home/ivan/Desktop/MIPT_2026-2027_hw/final_project/.venv/bin/python scratch/div/local/knn.py emb2 > scratch/div/local/knn_emb2.log 2>&1
