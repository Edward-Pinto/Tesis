# Reevaluación de finalistas v3 — corrida_v3_PA_64 (PA, 64×64)

Generado: 2026-11-29T12:08:49
Duración: 3.5 min
Semillas: [42, 43, 44] | pares por configuración y semilla: 18
Configuraciones: 3 (ganadora v3, baseline y sobrevivientes de la última ronda de cada etapa).

## Resultado

- **Ganador v3 sigue siendo el ganador:** sí.
- Ganador corregido: configuración `0` (cfg_id del `configs.json`).
- Score corregido del ganador: 0.5000; segundo: 0.5000.
- ΔSSIM (baricentro − euclidiano) medio del ganador corregido: -0.0649.

## Tabla de configuraciones

| cfg_id | es_ganador_v3 | cumple | score | ranking | score_v3 | SSIM_vs_fuentes | delta_SSIM_vs_euclid_ref | nitidez_rel | SSIM_max_vs_fuente | tiempo_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | True | True | 0.5000 | 1 | 0.6320 | 0.7863 | -0.0649 | 1.1359 | 0.8513 | 0.9622 |
| 2 | False | True | 0.5000 | 2 | 0.6320 | 0.7863 | -0.0649 | 1.1359 | 0.8513 | 0.9672 |
| 1 | False | False | — | 3 | 0.6876 | 0.7990 | -0.0513 | 1.1071 | 0.8607 | 1.4575 |

## Notas

- Los pares se generaron con el índice de grupo único por clase ya corregido.
- La caché de baricentros es nueva (`work/` de esta carpeta): no se reutilizó la caché v3 viciada.
- La cobertura se calcula ahora sobre los 18 pares, no sobre 6.
- Esta reevaluación cubre los sobrevivientes registrados en la v3; no rehace las 357 iteraciones.
