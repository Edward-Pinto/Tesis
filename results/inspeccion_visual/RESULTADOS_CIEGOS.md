# Resultados inspeccion visual ciega (Paso 4.3 — Analisis)

Generado automaticamente desde `results/inspeccion_visual/ciega/`.
Inspeccion preliminar **no clinica**. La validacion clinica queda fuera del alcance.

## Diseno
- Pares unicos evaluados: 120 (de 120 originales + 10 repetidos con X/Y invertido)
- Calificadores: 2 (ciego, sin hablar entre ellos durante la calificacion)
- Metodos en cada panel: baricentro de Wasserstein vs promedio euclidiano (X/Y aleatorio)

---
## 1. Tasa de preferencia global

| Calificador | Metodo | N preferido | % | IC 95% |
|---|---|---|---|---|
| Calificador 1 | baricentro | 4 | 3.3% | [0.008, 0.067] |
| Calificador 1 | euclidiano | 85 | 70.8% | [0.625, 0.792] |
| Calificador 1 | empate | 31 | 25.8% | [0.175, 0.342] |
| Calificador 2 | baricentro | 19 | 15.8% | [0.092, 0.225] |
| Calificador 2 | euclidiano | 94 | 78.3% | [0.708, 0.858] |
| Calificador 2 | empate | 7 | 5.8% | [0.017, 0.100] |

> Interpretacion: el porcentaje se lee sobre el metodo que ocupa X o Y en cada panel;
> como la asignacion fue aleatoria, las tasas son directamente comparables entre tecnicas.

## 2. Acuerdo entre calificadores (kappa de Cohen)

- Pares con ambas calificaciones: 120
- Kappa de Cohen: **0.255**
- Acuerdo directo: 82/120 = **68.3%**
- Interpretacion (Landis & Koch): **justo**

Tabla de contingencia (cal1 x cal2):
```
pref_c2_metodo  baricentro  empate  euclidiano
pref_c1_metodo                                
baricentro               3       0           1
empate                   9       4          18
euclidiano               7       3          75
```

## 3. Consistencia en paneles repetidos (X/Y intercambiado)

- Pares mostrados dos veces (con X/Y invertido): 10

| Calificador | Pares consistentes | Total pares | % consistente |
|---|---|---|---|
| Calificador 1 | 7 | 10 | 70.0% |
  Detalle no consistentes (Calificador 1):
    - AP_224_008: euclidiano vs empate
    - AP_224_015: euclidiano vs empate
    - AP_224_030: baricentro vs empate
| Calificador 2 | 7 | 10 | 70.0% |
  Detalle no consistentes (Calificador 2):
    - AP_224_030: baricentro vs euclidiano
    - PA_64_002: baricentro vs euclidiano
    - PA_64_021: baricentro vs euclidiano

> Un par es consistente si el calificador elige el mismo metodo en ambas
> presentaciones (aunque X/Y esten intercambiados).

## 4. Tasa de contorno doble por metodo

| Calificador | Metodo | N con contorno doble | Total | Tasa |
|---|---|---|---|---|
| Calificador 1 | baricentro | 65 | 120 | 0.542 |
| Calificador 1 | euclidiano | 21 | 119 | 0.176 |
| Calificador 2 | baricentro | 0 | 120 | 0.000 |
| Calificador 2 | euclidiano | 0 | 120 | 0.000 |

> La tasa se calcula tomando el valor de contorno_doble del metodo que ocupa X o Y
> en cada panel, segun la clave desanonimizada.

## 5. Resultado por vista y resolucion (Calificador 1)

| Vista | Res | N | Baricentro % | Euclidiano % | Empate % |
|---|---|---|---|---|---|
| AP | 64 | 30 | 3.3% | 53.3% | 43.3% |
| AP | 224 | 30 | 6.7% | 73.3% | 20.0% |
| PA | 64 | 30 | 3.3% | 66.7% | 30.0% |
| PA | 224 | 30 | 0.0% | 90.0% | 10.0% |

### Kappa por vista

| Vista | Kappa | Acuerdo directo |
|---|---|---|
| AP | 0.329 | 41/60 (68.3%) |
| PA | 0.144 | 41/60 (68.3%) |

## 6. Resultado por tercil de similitud entre fuentes (Calificador 1)

- Pares sin asignacion de tercil: 0

| Tercil | N | Similitud fuentes (mean) | Baricentro % | Euclidiano % | Empate % |
|---|---|---|---|---|---|
| T1_baja_sim | 40 | 0.548 | 2.5% | 82.5% | 15.0% |
| T2_media_sim | 40 | 0.680 | 5.0% | 67.5% | 27.5% |
| T3_alta_sim | 40 | 0.799 | 2.5% | 62.5% | 35.0% |

> Fuente de similitud: `results/inspeccion_visual/terciles_inspeccion.csv` (Paso 3).

## 7. Interpretacion y conclusiones

- **Calificador 1**: prefiere baricentro en 3.3% vs euclidiano en 70.8%.
- **Calificador 2**: prefiere baricentro en 15.8% vs euclidiano en 78.3%.
- **Acuerdo entre calificadores**: kappa 0.255 (justo), acuerdo directo 68.3%.
- **Consistencia en repetidos**: C1 70.0%, C2 70.0%.

- **Contorno doble (C1)**: baricentro 0.542 (65/120) vs euclidiano 0.176 (21/119).

> **Nota:** es una inspeccion preliminar no clinica. El criterio de paso para escalar
> se define con el director (Paso 7). La validacion clinica queda fuera del alcance.
