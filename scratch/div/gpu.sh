#!/bin/bash
# Занять одно из двух мест на видеокарте (общие замки стенда) и выполнить команду: scratch/div/gpu.sh python ...
exec 8>/tmp/geo_gpu_0.lock; exec 9>/tmp/geo_gpu_1.lock
while true; do
  if flock -n 8; then break; fi
  if flock -n 9; then break; fi
  sleep 3
done
exec "$@"
