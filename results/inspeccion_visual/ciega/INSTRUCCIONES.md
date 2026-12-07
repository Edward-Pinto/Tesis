# Inspección visual ciega — instrucciones

Cada panel muestra cuatro radiografías de izquierda a derecha:

| A | B | X | Y |
|---|---|---|---|
| fuente real 1 | fuente real 2 | sintética 1 | sintética 2 |

X e Y son dos imágenes generadas a partir de A y B. **No se dice cuál técnica produjo cada una.**
La asignación de X e Y es aleatoria y cambia de un panel a otro.

## Reglas
1. Califiquen **por separado** y **sin conversar** durante la calificación.
2. Vayan en el orden de la planilla (los paneles ya están barajados).
3. No abran `CLAVE_NO_ABRIR/clave.csv` hasta que ambos terminen.
4. Algunos paneles aparecen dos veces con X e Y invertidos: no intenten recordar la respuesta anterior.
5. Es una inspección preliminar **no clínica**.

## Qué anotar por panel
| Columna | Valores |
|---|---|
| `preferida` | `X`, `Y` o `empate` (cuál se ve más como una radiografía real y plausible) |
| `contorno_doble_X`, `contorno_doble_Y` | `1` si se ven estructuras duplicadas (p. ej. dos juegos de clavículas o costillas superpuestas), `0` si no |
| `anatomia_plausible_X`, `anatomia_plausible_Y` | `1` poco plausible, `2` aceptable, `3` muy plausible |
| `artefactos` | `ninguno`, `halo`, `ruido`, `borde duplicado` u `otro` |
| `comentario` | texto libre (opcional) |
| `fecha` | fecha de la calificación |

## Qué mirar
Costillas, silueta cardiaca, diafragma, clavículas, bordes duplicados, halos y ruido amplificado.
Comparen X e Y entre sí y también con A y B.
