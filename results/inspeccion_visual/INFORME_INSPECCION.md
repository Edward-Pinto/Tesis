# Paso 5 · Inspección visual de baricentros

Generado: 2026-11-29T12:14:40 · 120 pares · duración 5.3 min.

## Configuración usada

Cada grupo usa la configuración ganadora de la reevaluación corregida del grid search v3. Las imágenes de los cuatro paneles son las mismas que alimentaron las métricas.

- Vista/resolución: AP 224, PA 224, AP 64, PA 64
- Semilla de pares: 42; pares por clase: 10 (3 clases).
- Pesos: aleatorios en [0.2, 0.8], verificados par a par.

## Resumen automático

| Vista | Res | Pares | Estado ok | SSIM vs fuentes | ΔSSIM vs euclid | ΔPSNR vs euclid | Nitidez rel | SSIM máx fuente |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AP | 224 | 30 | 28 | 0.8359 | -0.0340 | -0.72 | 0.924 | 0.886 |
| PA | 224 | 30 | 30 | 0.8283 | -0.0641 | -1.68 | 0.931 | 0.873 |
| AP | 64 | 30 | 26 | 0.7472 | -0.0657 | -1.42 | 1.085 | 0.838 |
| PA | 64 | 30 | 25 | 0.7854 | -0.0583 | -1.81 | 1.167 | 0.863 |

> **Señal de alerta:** el ΔSSIM (baricentro − promedio euclidiano) es negativo en todas las configuraciones evaluadas. Es decir, el promedio euclidiano es más similar a las fuentes según SSIM. Eso no prueba que sea mejor clínicamente, pero hace que la inspección visual sea decisiva. Si el revisor no ve una mayoría de baricentros claramente superiores y sin artefactos, el plan indica volver al Paso 4.


## Cómo revisar

1. Abrir `contactos/<VISTA>_<RES>/baricentros.png` y `euclidianos.png` para una pasada rápida.
2. Abrir las figuras individuales de `figuras/<VISTA>_<RES>/` (4 paneles: A, B, baricentro, euclidiano).
3. En `pares.csv`, completar las columnas vacías: `estructura_costillas`, `silueta_cardiaca`, `diafragma`, `artefactos`, `radiografia_plausible`, `supera_euclidiano_visual`, `revisado_por`, `fecha_revision`, `comentarios`.
4. Ordenar por `prioridad=alta` primero; `banderas_auto` indica copia a fuente, nitidez fuera de rango, saturación o inferioridad automática frente al euclidiano.

## Criterio de paso (sección 7 del plan)

- [ ] Costillas, silueta cardiaca y diafragma conservados en la mayoría.
- [ ] Sin halos, ruido amplificado ni bordes duplicados en la mayoría.
- [ ] La sintética parece una radiografía plausible en la mayoría.
- [ ] La mayoría se ve claramente mejor que el promedio euclidiano.
- [ ] Revisado con el director y, si es posible, con criterio clínico.

**Estado:** pendiente de revisión humana. Este script no puede marcar el paso como aprobado.
