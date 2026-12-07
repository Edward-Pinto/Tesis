# Paso 6 - Manifiesto de pares v3 (solo neumonia, por edad y similitud)

Generado: 2026-12-06T23:37:10  |  duracion: 751.8 s

Entregable: `data/processed/manifiesto_pares_v3.csv`. El manifiesto v2
`data/processed/manifiesto_pares_v2.csv` se conserva sin tocar.

## Diseno
- Version: 3.
- Clase: `Lung Opacity` (unica clase).
- Niveles: [100, 500, 1000] (cuota acumulativa por `rango_clase`).
- Proporcion: 1:1 (1 par por imagen elegible).
- Pares por imagen (k): 5 (v2 usaba k=1).
- Esquema principal: `similitud`.
- Intervalos de edad: 0-19, 20-39, 40-59, 60+.
- Emparejamiento: vecino mas cercano en embeddings AlexNet (coseno) con tope por imagen.
- Similitud de fuentes: SSIM entre las distribuciones .npy de las fuentes (min-max, data_range=1).

## Imagenes elegibles

- Total (Lung Opacity, train, `val_reservada == False`, con edad y `.npy`): **3577**
- AP: 2780
- PA: 797
- 0-19: 281
- 20-39: 995
- 40-59: 1499
- 60+: 802

| Nivel | Imagenes elegibles | Pares del nivel | Pares acumulados | AP | PA |
|---|---:|---:|---:|---:|---:|
| N=100 | 100 | 448 | 448 | 351 | 97 |
| N=500 | 500 | 2047 | 2495 | 1614 | 433 |
| N=1000 | 1000 | 2505 | 5000 | 1940 | 565 |

> La cuota es acumulativa: los pares de N=100 cuentan para N=500 y N=1000.
> En v3 el objetivo de cada nivel es n * k pares (k = pares por imagen),
> por lo que el total de pares crece aproximadamente k veces respecto a v2.

## Pares por nivel, vista y grupo de edad

| Nivel | Vista | Edad | Pares | rango_max | Sim. embedding (media) | SSIM fuentes (media) |
|---|---|---|---:|---:|---:|---:|
| 100 | AP | 0-19 | 6 | 95 | 0.8754 | 0.6422 |
| 100 | AP | 20-39 | 85 | 98 | 0.9237 | 0.7722 |
| 100 | AP | 40-59 | 155 | 100 | 0.9557 | 0.8049 |
| 100 | AP | 60+ | 105 | 96 | 0.9427 | 0.7978 |
| 100 | PA | 0-19 | 1 | 64 | 0.8711 | 0.4788 |
| 100 | PA | 20-39 | 45 | 93 | 0.9158 | 0.6203 |
| 100 | PA | 40-59 | 15 | 56 | 0.918 | 0.5715 |
| 100 | PA | 60+ | 36 | 91 | 0.9245 | 0.5944 |
| 500 | AP | 0-19 | 139 | 498 | 0.9209 | 0.6817 |
| 500 | AP | 20-39 | 415 | 500 | 0.9558 | 0.7993 |
| 500 | AP | 40-59 | 740 | 499 | 0.9652 | 0.8212 |
| 500 | AP | 60+ | 320 | 489 | 0.9572 | 0.8007 |
| 500 | PA | 0-19 | 44 | 448 | 0.9094 | 0.5281 |
| 500 | PA | 20-39 | 140 | 494 | 0.9527 | 0.6061 |
| 500 | PA | 40-59 | 140 | 479 | 0.9506 | 0.63 |
| 500 | PA | 60+ | 109 | 492 | 0.951 | 0.6265 |
| 1000 | AP | 0-19 | 195 | 991 | 0.9337 | 0.704 |
| 1000 | AP | 20-39 | 565 | 999 | 0.961 | 0.7992 |
| 1000 | AP | 40-59 | 765 | 997 | 0.9669 | 0.821 |
| 1000 | AP | 60+ | 415 | 1000 | 0.9588 | 0.7973 |
| 1000 | PA | 0-19 | 65 | 956 | 0.9421 | 0.5811 |
| 1000 | PA | 20-39 | 135 | 998 | 0.9611 | 0.6311 |
| 1000 | PA | 40-59 | 200 | 975 | 0.9585 | 0.6299 |
| 1000 | PA | 60+ | 165 | 976 | 0.9586 | 0.6305 |

## Similitud global

- Similitud embedding (coseno): media 0.9558 (IC 95% 0.9551-0.9564), n=5000.
- SSIM entre fuentes: media 0.7584 (IC 95% 0.7553-0.7614), n=5000.
- Imagenes distintas usadas: 994.
- Maximo de participaciones de una misma imagen: 26.

## Cupos y deficits

| Nivel | Vista | Edad | Imagenes | Objetivo | Previos | Cupo | Cupo efectivo | Generados | Deficit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 100 | AP | 0-19 | 4 | 20 | 0 | 20 | 6 | 6 | 14 |
| 100 | AP | 20-39 | 17 | 85 | 0 | 85 | 85 | 85 | 0 |
| 100 | AP | 40-59 | 31 | 155 | 0 | 155 | 155 | 155 | 0 |
| 100 | AP | 60+ | 21 | 105 | 0 | 105 | 105 | 105 | 0 |
| 100 | PA | 0-19 | 2 | 10 | 0 | 10 | 1 | 1 | 9 |
| 100 | PA | 20-39 | 10 | 50 | 0 | 50 | 45 | 45 | 5 |
| 100 | PA | 40-59 | 6 | 30 | 0 | 30 | 15 | 15 | 15 |
| 100 | PA | 60+ | 9 | 45 | 0 | 45 | 36 | 36 | 9 |
| 500 | AP | 0-19 | 29 | 145 | 6 | 139 | 139 | 139 | 0 |
| 500 | AP | 20-39 | 100 | 500 | 85 | 415 | 415 | 415 | 0 |
| 500 | AP | 40-59 | 179 | 895 | 155 | 740 | 740 | 740 | 0 |
| 500 | AP | 60+ | 85 | 425 | 105 | 320 | 320 | 320 | 0 |
| 500 | PA | 0-19 | 10 | 50 | 1 | 49 | 44 | 44 | 5 |
| 500 | PA | 20-39 | 37 | 185 | 45 | 140 | 140 | 140 | 0 |
| 500 | PA | 40-59 | 31 | 155 | 15 | 140 | 140 | 140 | 0 |
| 500 | PA | 60+ | 29 | 145 | 36 | 109 | 109 | 109 | 0 |
| 1000 | AP | 0-19 | 68 | 340 | 145 | 195 | 195 | 195 | 0 |
| 1000 | AP | 20-39 | 213 | 1065 | 500 | 565 | 565 | 565 | 0 |
| 1000 | AP | 40-59 | 332 | 1660 | 895 | 765 | 765 | 765 | 0 |
| 1000 | AP | 60+ | 168 | 840 | 425 | 415 | 415 | 415 | 0 |
| 1000 | PA | 0-19 | 22 | 110 | 45 | 65 | 65 | 65 | 0 |
| 1000 | PA | 20-39 | 64 | 320 | 185 | 135 | 135 | 135 | 0 |
| 1000 | PA | 40-59 | 71 | 355 | 155 | 200 | 200 | 200 | 0 |
| 1000 | PA | 60+ | 62 | 310 | 145 | 165 | 165 | 165 | 0 |

> Un deficit aparece cuando la celda tiene tan pocas imagenes que no existen
> suficientes pares unicos para llegar a la cuota k por imagen.

## Experimento: 30 pares por similitud vs 30 al azar

- Archivo: `E:\Tesis\data\processed\manifiesto_experimento_similitud_vs_azar_v3.csv`.
- Pares: 30 por similitud + 30 al azar (total 60).
- Cada par al azar comparte celda (vista x edad) y pesos con su par por similitud.

| Brazo | Sim. embedding media | IC 95% | SSIM fuentes media |
|---|---:|---|---:|
| Similitud | 0.9823 | 0.9801-0.9844 | 0.8245 |
| Azar | 0.9184 | 0.9024-0.9327 | 0.7167 |

- Diferencia apareada (similitud - azar): **0.0639** (IC 95% 0.0498-0.08).

> El experimento es la comparacion solicitada en el plan. La pregunta final (si el
> emparejamiento por similitud mejora `dens_rel`, plausibilidad y preferencia) se
> responde con la inspeccion ciega y las metricas del paso 2 sobre ambos grupos.

## Verificacion

- Pares: 5000
- `pair_id` unicos: 5000
- Pares unicos: 5000
- Niveles: [100, 500, 1000]
- Errores: 0
- Imagenes distintas usadas: 994
- Max participaciones por imagen: 26
- Media participaciones por imagen: 10.06

Sin errores: solo clase Lung Opacity, mismo vista y grupo de edad, solo train
no reservado, pesos en [0,2; 0,8], sin pares repetidos y niveles anidados.

## Comparacion con el manifiesto v2

- Anterior v2: 1000 pares en total (`E:\Tesis\data\processed\manifiesto_pares_v2.csv`), solo Lung Opacity.
- v3: 5000 pares, solo Lung Opacidad, k=5 pares por imagen.

## Nota

La inspeccion y las metricas de este manifiesto son preliminares y no clinicas.
La validacion clinica queda fuera del alcance del trabajo.
