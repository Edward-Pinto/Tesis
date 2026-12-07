# Reevaluación de finalistas v3 — corrida_v3_PA (PA, 224×224)

Generado: 2026-11-29T11:55:49
Duración: 40.7 min
Semillas: [42, 43, 44] | pares por configuración y semilla: 18
Configuraciones: 13 (ganadora v3, baseline y sobrevivientes de la última ronda de cada etapa).

## Resultado

- **Ganador v3 sigue siendo el ganador:** sí.
- Ganador corregido: configuración `0` (cfg_id del `configs.json`).
- Score corregido del ganador: 0.9956; segundo: 0.8520.
- ΔSSIM (baricentro − euclidiano) medio del ganador corregido: -0.0714.

## Tabla de configuraciones

| cfg_id | es_ganador_v3 | cumple | score | ranking | score_v3 | SSIM_vs_fuentes | delta_SSIM_vs_euclid_ref | nitidez_rel | SSIM_max_vs_fuente | tiempo_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | True | True | 0.9956 | 1 | 0.9929 | 0.8198 | -0.0714 | 0.9426 | 0.8535 | 2.0412 |
| 12 | False | True | 0.8520 | 2 | 0.9120 | 0.8138 | -0.0745 | 0.9345 | 0.8478 | 2.1114 |
| 8 | False | True | 0.7128 | 3 | 0.8469 | 0.7919 | -0.0855 | 1.0594 | 0.8318 | 3.4752 |
| 10 | False | True | 0.7058 | 4 | 0.6214 | 0.8026 | -0.0453 | 0.9181 | 0.8597 | 3.2863 |
| 9 | False | True | 0.5557 | 5 | 0.7695 | 0.7764 | -0.0932 | 1.0147 | 0.8160 | 3.5002 |
| 7 | False | True | 0.5373 | 6 | 0.6322 | 0.7759 | -0.0936 | 1.0163 | 0.8155 | 3.4535 |
| 11 | False | True | 0.5073 | 7 | 0.7233 | 0.7787 | -0.0905 | 0.9321 | 0.8157 | 2.1067 |
| 6 | False | True | 0.0741 | 8 | 0.6226 | 0.7596 | -0.1027 | 0.9302 | 0.7988 | 3.4298 |
| 5 | False | True | 0.0367 | 9 | 0.5590 | 0.7576 | -0.1035 | 0.9293 | 0.7969 | 3.4246 |
| 4 | False | True | 0.0197 | 10 | 0.5626 | 0.7551 | -0.1063 | 0.9412 | 0.7941 | 3.4389 |
| 3 | False | True | 0.0168 | 11 | 0.5649 | 0.7547 | -0.1067 | 0.9422 | 0.7937 | 3.4357 |
| 1 | False | True | 0.0138 | 12 | 0.4119 | 0.7542 | -0.1072 | 0.9455 | 0.7931 | 3.4053 |
| 2 | False | True | 0.0133 | 13 | 0.4021 | 0.7541 | -0.1072 | 0.9451 | 0.7931 | 3.4367 |

## Notas

- Los pares se generaron con el índice de grupo único por clase ya corregido.
- La caché de baricentros es nueva (`work/` de esta carpeta): no se reutilizó la caché v3 viciada.
- La cobertura se calcula ahora sobre los 18 pares, no sobre 6.
- Esta reevaluación cubre los sobrevivientes registrados en la v3; no rehace las 357 iteraciones.
