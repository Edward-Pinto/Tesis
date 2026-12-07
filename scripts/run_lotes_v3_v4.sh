#!/usr/bin/env bash
# Genera los baricentros del manifiesto v3 con la config ganadora v4
# (AP reg=0.002 CLAHE 1.5/4; PA reg=0.003 CLAHE 0.5/4). Secuencial en la GPU.
set -uo pipefail
cd "$(dirname "$0")/.."

SALIDA=data/processed/lotes_v3_v4
MANIFIESTO=data/processed/manifiesto_pares_v3.csv

echo "[$(date -Iseconds)] Inicio AP" >> results/lotes_v3_v4_run.log
python -u src/preprocessing/generar_sinteticas_lotes.py \
  --manifiesto "$MANIFIESTO" --vista AP --n 3905 \
  --salida "$SALIDA" --backends gpu > results/lotes_v3_v4_AP.log 2>&1
ESTADO_AP=$?
echo "[$(date -Iseconds)] Fin AP (exit=$ESTADO_AP)" >> results/lotes_v3_v4_run.log

echo "[$(date -Iseconds)] Inicio PA" >> results/lotes_v3_v4_run.log
python -u src/preprocessing/generar_sinteticas_lotes.py \
  --manifiesto "$MANIFIESTO" --vista PA --n 1095 \
  --salida "$SALIDA" --backends gpu > results/lotes_v3_v4_PA.log 2>&1
ESTADO_PA=$?
echo "[$(date -Iseconds)] Fin PA (exit=$ESTADO_PA)" >> results/lotes_v3_v4_run.log

echo "[$(date -Iseconds)] TODO LISTO AP=$ESTADO_AP PA=$ESTADO_PA" >> results/lotes_v3_v4_run.log
exit $(( ESTADO_AP != 0 || ESTADO_PA != 0 ))
