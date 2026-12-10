#!/usr/bin/env bash
# Lote de baricentros v4 (224x224) usando manifiesto v4 y configuracion ganadora v4.
# Config: AP reg=0.002 CLAHE 1.5/4 | PA reg=0.003 CLAHE 0.5/4 | debiased | suma_pre
# No se modifica el manifiesto v4 ni el config.py.
set -uo pipefail
cd "$(dirname "$0")/.."

MANIFIESTO=data/processed/manifiesto_pares_v4.csv
SALIDA=data/processed/lotes_v4
LOG=results/lotes_v4_run.log

echo "[$(date -Iseconds)] Inicio lote v4 (224x224) manifiesto v4" | tee -a "$LOG"

echo "[$(date -Iseconds)] Inicio AP (1390 pares)" | tee -a "$LOG"
python -u src/preprocessing/generar_sinteticas_lotes.py \
  --manifiesto "$MANIFIESTO" --vista AP --n 1390 \
  --salida "$SALIDA" --backends gpu >> "$LOG" 2>&1
ESTADO_AP=$?
echo "[$(date -Iseconds)] Fin AP (exit=$ESTADO_AP)" | tee -a "$LOG"

echo "[$(date -Iseconds)] Inicio PA (371 pares)" | tee -a "$LOG"
python -u src/preprocessing/generar_sinteticas_lotes.py \
  --manifiesto "$MANIFIESTO" --vista PA --n 371 \
  --salida "$SALIDA" --backends gpu >> "$LOG" 2>&1
ESTADO_PA=$?
echo "[$(date -Iseconds)] Fin PA (exit=$ESTADO_PA)" | tee -a "$LOG"

echo "[$(date -Iseconds)] TODO LISTO lote v4 AP=$ESTADO_AP PA=$ESTADO_PA" | tee -a "$LOG"
exit $(( ESTADO_AP != 0 || ESTADO_PA != 0 ))
