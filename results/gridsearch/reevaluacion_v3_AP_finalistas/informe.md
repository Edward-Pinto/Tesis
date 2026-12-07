# Reevaluación de finalistas v3 — corrida_v3_AP (AP, 224×224)

Generado: 2026-11-29T11:15:06
Duración: 22.7 min
Semillas: [42, 43, 44] | pares por configuración y semilla: 18
Configuraciones: 10 (ganadora v3, baseline y sobrevivientes de la última ronda de cada etapa).

## Resultado

- **Ganador v3 sigue siendo el ganador:** NO.
- Ganador corregido: configuración `6` (cfg_id del `configs.json`).
- Score corregido del ganador: 0.7601; segundo: 0.7579.
- ΔSSIM (baricentro − euclidiano) medio del ganador corregido: -0.0344.

## Tabla de configuraciones

| cfg_id | es_ganador_v3 | cumple | score | ranking | score_v3 | SSIM_vs_fuentes | delta_SSIM_vs_euclid_ref | nitidez_rel | SSIM_max_vs_fuente | tiempo_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 6 | False | True | 0.7601 | 1 | 0.9243 | 0.8375 | -0.0344 | 0.9145 | 0.8829 | 2.9580 |
| 7 | False | True | 0.7579 | 2 | 0.9239 | 0.8376 | -0.0343 | 0.9142 | 0.8829 | 2.8792 |
| 9 | False | True | 0.6755 | 3 | 0.5454 | 0.8434 | -0.0344 | 0.8886 | 0.8819 | 1.7667 |
| 5 | False | True | 0.5969 | 4 | 0.6771 | 0.8089 | -0.0755 | 0.9583 | 0.8530 | 3.3542 |
| 4 | False | True | 0.5898 | 5 | 0.6555 | 0.8084 | -0.0760 | 0.9602 | 0.8524 | 3.3208 |
| 8 | False | True | 0.5567 | 6 | 0.5941 | 0.8331 | -0.0396 | 0.8878 | 0.8726 | 1.7407 |
| 0 | True | True | 0.5554 | 7 | 0.5867 | 0.8332 | -0.0396 | 0.8875 | 0.8727 | 1.6249 |
| 3 | False | True | 0.0137 | 8 | 0.2386 | 0.7909 | -0.0849 | 0.8758 | 0.8347 | 3.4978 |
| 2 | False | True | 0.0050 | 9 | 0.4688 | 0.7903 | -0.0854 | 0.8755 | 0.8340 | 3.1835 |
| 1 | False | True | 0.0000 | 10 | 0.2386 | 0.7903 | -0.0854 | 0.8748 | 0.8340 | 3.1740 |

## Notas

- Los pares se generaron con el índice de grupo único por clase ya corregido.
- La caché de baricentros es nueva (`work/` de esta carpeta): no se reutilizó la caché v3 viciada.
- La cobertura se calcula ahora sobre los 18 pares, no sobre 6.
- Esta reevaluación cubre los sobrevivientes registrados en la v3; no rehace las 357 iteraciones.
