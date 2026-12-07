# Paso 6 - Manifiesto de pares v2 (solo neumonia, por edad y similitud)

Generado: 2026-12-04T23:59:20  |  duracion: 5.7 s

Entregable: `data/processed/manifiesto_pares_v2.csv`. El manifiesto anterior
`data/processed/manifiesto_pares.csv` se conserva sin tocar.

## Diseno
- Clase: `Lung Opacity` (unica clase).
- Niveles: [100, 500, 1000] (cuota acumulativa por `rango_clase`).
- Proporcion: 1:1 (1 par por imagen elegible).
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
| N=100 | 100 | 99 | 99 | 73 | 26 |
| N=500 | 500 | 401 | 500 | 320 | 81 |
| N=1000 | 1000 | 500 | 1000 | 388 | 112 |

> La cuota es acumulativa: los pares de N=100 cuentan para N=500 y N=1000.
> Por eso los pares acumulados igualan el numero de imagenes elegibles del nivel
> (1 par por imagen elegible, proporcion 1:1).

## Pares por nivel, vista y grupo de edad

| Nivel | Vista | Edad | Pares | rango_max | Sim. embedding (media) | SSIM fuentes (media) |
|---|---|---|---:|---:|---:|---:|
| 100 | AP | 0-19 | 4 | 95 | 0.8921 | 0.6887 |
| 100 | AP | 20-39 | 17 | 98 | 0.9313 | 0.7692 |
| 100 | AP | 40-59 | 31 | 100 | 0.9695 | 0.8271 |
| 100 | AP | 60+ | 21 | 96 | 0.9604 | 0.8259 |
| 100 | PA | 0-19 | 1 | 64 | 0.8711 | 0.4788 |
| 100 | PA | 20-39 | 10 | 93 | 0.939 | 0.6423 |
| 100 | PA | 40-59 | 6 | 56 | 0.9367 | 0.588 |
| 100 | PA | 60+ | 9 | 91 | 0.9419 | 0.5874 |
| 500 | AP | 0-19 | 25 | 498 | 0.9413 | 0.711 |
| 500 | AP | 20-39 | 83 | 500 | 0.9652 | 0.8157 |
| 500 | AP | 40-59 | 148 | 499 | 0.9728 | 0.8349 |
| 500 | AP | 60+ | 64 | 489 | 0.9689 | 0.8257 |
| 500 | PA | 0-19 | 9 | 448 | 0.9444 | 0.5996 |
| 500 | PA | 20-39 | 27 | 494 | 0.967 | 0.6127 |
| 500 | PA | 40-59 | 25 | 479 | 0.9637 | 0.662 |
| 500 | PA | 60+ | 20 | 492 | 0.9626 | 0.6472 |
| 1000 | AP | 0-19 | 39 | 991 | 0.9602 | 0.7715 |
| 1000 | AP | 20-39 | 113 | 987 | 0.9721 | 0.8363 |
| 1000 | AP | 40-59 | 153 | 985 | 0.9789 | 0.8635 |
| 1000 | AP | 60+ | 83 | 1000 | 0.9761 | 0.8468 |
| 1000 | PA | 0-19 | 12 | 956 | 0.9604 | 0.6306 |
| 1000 | PA | 20-39 | 27 | 998 | 0.9732 | 0.6569 |
| 1000 | PA | 40-59 | 40 | 975 | 0.9726 | 0.6701 |
| 1000 | PA | 60+ | 33 | 976 | 0.9718 | 0.6747 |

## Similitud global

- Similitud embedding (coseno): media 0.9684 (IC 95% 0.9674-0.9694), n=1000.
- SSIM entre fuentes: media 0.7892 (IC 95% 0.7826-0.7955), n=1000.
- Imagenes distintas usadas: 770.
- Maximo de participaciones de una misma imagen: 7.

## Cupos y deficits

| Nivel | Vista | Edad | Imagenes | Objetivo | Previos | Cupo | Cupo efectivo | Generados | Deficit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 100 | AP | 0-19 | 4 | 4 | 0 | 4 | 4 | 4 | 0 |
| 100 | AP | 20-39 | 17 | 17 | 0 | 17 | 17 | 17 | 0 |
| 100 | AP | 40-59 | 31 | 31 | 0 | 31 | 31 | 31 | 0 |
| 100 | AP | 60+ | 21 | 21 | 0 | 21 | 21 | 21 | 0 |
| 100 | PA | 0-19 | 2 | 2 | 0 | 2 | 1 | 1 | 1 |
| 100 | PA | 20-39 | 10 | 10 | 0 | 10 | 10 | 10 | 0 |
| 100 | PA | 40-59 | 6 | 6 | 0 | 6 | 6 | 6 | 0 |
| 100 | PA | 60+ | 9 | 9 | 0 | 9 | 9 | 9 | 0 |
| 500 | AP | 0-19 | 29 | 29 | 4 | 25 | 25 | 25 | 0 |
| 500 | AP | 20-39 | 100 | 100 | 17 | 83 | 83 | 83 | 0 |
| 500 | AP | 40-59 | 179 | 179 | 31 | 148 | 148 | 148 | 0 |
| 500 | AP | 60+ | 85 | 85 | 21 | 64 | 64 | 64 | 0 |
| 500 | PA | 0-19 | 10 | 10 | 1 | 9 | 9 | 9 | 0 |
| 500 | PA | 20-39 | 37 | 37 | 10 | 27 | 27 | 27 | 0 |
| 500 | PA | 40-59 | 31 | 31 | 6 | 25 | 25 | 25 | 0 |
| 500 | PA | 60+ | 29 | 29 | 9 | 20 | 20 | 20 | 0 |
| 1000 | AP | 0-19 | 68 | 68 | 29 | 39 | 39 | 39 | 0 |
| 1000 | AP | 20-39 | 213 | 213 | 100 | 113 | 113 | 113 | 0 |
| 1000 | AP | 40-59 | 332 | 332 | 179 | 153 | 153 | 153 | 0 |
| 1000 | AP | 60+ | 168 | 168 | 85 | 83 | 83 | 83 | 0 |
| 1000 | PA | 0-19 | 22 | 22 | 10 | 12 | 12 | 12 | 0 |
| 1000 | PA | 20-39 | 64 | 64 | 37 | 27 | 27 | 27 | 0 |
| 1000 | PA | 40-59 | 71 | 71 | 31 | 40 | 40 | 40 | 0 |
| 1000 | PA | 60+ | 62 | 62 | 29 | 33 | 33 | 33 | 0 |

> Un deficit aparece cuando la celda tiene tan pocas imagenes que no existen
> suficientes pares unicos para llegar a la cuota 1:1 (por ejemplo, 2 imagenes solo
> permiten 1 par).

## Experimento: 30 pares por similitud vs 30 al azar

- Archivo: `E:\Tesis\data\processed\manifiesto_experimento_similitud_vs_azar.csv`.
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

- Pares: 1000
- `pair_id` unicos: 1000
- Pares unicos: 1000
- Niveles: [100, 500, 1000]
- Errores: 0

Sin errores: solo clase Lung Opacity, mismo vista y grupo de edad, solo train
no reservado, pesos en [0,2; 0,8], sin pares repetidos y niveles anidados.

## Comparacion con el manifiesto anterior

- Anterior: 2998 pares en total (`E:\Tesis\data\processed\manifiesto_pares.csv`), todas las clases.
- Pares de Lung Opacity en el anterior: 1000.
- v2: 1000 pares, solo Lung Opacity.

## Nota

La inspeccion y las metricas de este manifiesto son preliminares y no clinicas.
La validacion clinica queda fuera del alcance del trabajo.
