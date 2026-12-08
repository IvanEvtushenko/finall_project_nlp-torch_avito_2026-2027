#!/usr/bin/env bash
# Минимальная цепочка признаков fusion_cat_wide из кода команды (ветка EDA) и выгрузка
# разрешённых входов в WS/strict_compare/strict_features.parquet. Модели не обучаются.
#
#   team_chain.sh WORKSPACE DATA
#
# WORKSPACE - рабочая копия; если её нет, создаётся их командой workspace.py prepare.
# DATA      - папка с train/val/test/item_embeddings.parquet и sample_submission.csv;
#             ссылки WORKSPACE/data/* каждый раз перенаправляются на неё.
# Перенесено из final_project_team_strict/strict_compare/team_chain.sh; код команды берётся из research/reproduce
# этой же ветки (TEAM_RESEARCH по умолчанию — корень репозитория), опись входов и выгрузка — из src/strict/team.
# Окружение: PY (python основной среды), TEAM_RESEARCH (корень с research/reproduce),
#            CPU_LOCK (файл flock, по умолчанию /tmp/night_cpu.lock),
#            START_AT (имя шага, с которого продолжить после сбоя; ранние шаги пропускаются).
set -euo pipefail

WS=$(realpath -m "$1")
DATA=$(realpath "$2")
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}
TEAM_RESEARCH=${TEAM_RESEARCH:-$(cd "$HERE/../../.." && pwd)}
CPU_LOCK=${CPU_LOCK:-/tmp/night_cpu.lock}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

for f in train.parquet val.parquet test.parquet item_embeddings.parquet sample_submission.csv; do
  [ -e "$DATA/$f" ] || { echo "нет $DATA/$f" >&2; exit 1; }
done
if [ ! -f "$WS/.avito-research-workspace" ]; then
  "$PY" "$TEAM_RESEARCH/research/reproduce/scripts/workspace.py" prepare --dest "$WS" --data "$DATA"
fi
for f in train.parquet val.parquet test.parquet item_embeddings.parquet sample_submission.csv; do
  ln -sfn "$(realpath "$DATA/$f")" "$WS/data/$f"
done
mkdir -p "$WS/strict_compare"
for f in export_strict_features.py inputs_strict.csv; do
  [ "$HERE/$f" -ef "$WS/strict_compare/$f" ] || cp "$HERE/$f" "$WS/strict_compare/$f"
done
cd "$WS"

START_AT=${START_AT:-}
step() {  # step NAME command...
  local name=$1; shift
  if [ -n "$START_AT" ]; then
    [ "$name" = "$START_AT" ] && START_AT="" || { echo "skip $name"; return 0; }
  fi
  echo "[$(date +%T)] $name"
  flock "$CPU_LOCK" "$@"
}
pyfn() {  # pyfn "LIMITS" "import x; x.f()"  - те же ограничения потоков, что в их запуске
  "$PY" -c "import sys; sys.path.insert(0, 'analysis'); from threadpoolctl import threadpool_limits
with threadpool_limits($1):
    $2"
}
export -f pyfn
export PY

step events            "$PY" run.py events
step coverage          "$PY" analysis/idea_coverage.py
step context           "$PY" analysis/research_features.py
step full67            bash -c 'pyfn "limits=1, user_api=\"blas\"" "from catboost_research import projection; projection()"'
step feedback          bash -c 'pyfn "limits=None" "import open_feedback; open_feedback.prepare()"'
step history           bash -c 'pyfn "2" "import open_history_features as h; h.prep()"'
step open_context      "$PY" analysis/open_context.py --features
step graph             "$PY" analysis/open_history_graph.py
step profiles          "$PY" analysis/research_profiles.py
step stand             "$PY" analysis/research_stand.py
step projection        "$PY" analysis/open_projection.py
step release           bash -c 'pyfn "limits=1, user_api=\"blas\"" "import open_release; open_release.prepare()"'
step semantic          "$PY" analysis/open_semantic.py prepare
step context_extra     "$PY" analysis/open_context_extra.py
step joint             bash -c 'pyfn "limits=None" "import open_joint; open_joint.prepare()"'
step export            "$PY" strict_compare/export_strict_features.py
echo "[$(date +%T)] CHAIN_DONE $WS"
