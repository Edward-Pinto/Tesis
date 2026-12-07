# Reevaluación de finalistas v3 — corrida_v3_AP_64 (AP, 64×64)

Generado: 2026-11-29T12:05:19
Duración: 9.5 min
Semillas: [42, 43, 44] | pares por configuración y semilla: 18
Configuraciones: 4 (ganadora v3, baseline y sobrevivientes de la última ronda de cada etapa).

## Resultado

- **Ganador v3 sigue siendo el ganador:** NO.
- Ganador corregido: configuración `1` (cfg_id del `configs.json`).
- Score corregido del ganador: 1.0000; segundo: 0.0000.
- ΔSSIM (baricentro − euclidiano) medio del ganador corregido: -0.0624.

## Tabla de configuraciones

| cfg_id | es_ganador_v3 | cumple | score | ranking | score_v3 | SSIM_vs_fuentes | delta_SSIM_vs_euclid_ref | nitidez_rel | SSIM_max_vs_fuente | tiempo_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | False | True | 1.0000 | 1 | 0.7962 | 0.7614 | -0.0624 | 1.0757 | 0.8338 | 1.7489 |
| 0 | True | True | 0.0000 | 2 | 0.2462 | 0.7566 | -0.0415 | 1.0967 | 0.8330 | 1.7109 |
| 3 | False | True | 0.0000 | 3 | 0.2462 | 0.7566 | -0.0415 | 1.0967 | 0.8330 | 1.4965 |
| 2 | False | False | — | 4 | 0.8167 | 0.8032 | -0.0357 | 1.0307 | 0.8739 | 4.7097 |

## Notas

- Los pares se generaron con el índice de grupo único por clase ya corregido.
- La caché de baricentros es nueva (`work/` de esta carpeta): no se reutilizó la caché v3 viciada.
- La cobertura se calcula ahora sobre los 18 pares, no sobre 6.
- Esta reevaluación cubre los sobrevivientes registrados en la v3; no rehace las 357 iteraciones.
