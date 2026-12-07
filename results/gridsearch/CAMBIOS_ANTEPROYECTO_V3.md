# Texto para actualizar el anteproyecto después del grid search v3

El anteproyecto no está en este repositorio; este archivo contiene el texto
listo para copiar, derivado de la sección 15 de
`plan_gridsearch_sinkhorn_por_sesiones.md` y del plan de ajuste
(`plan_ajuste_anteproyecto.md`, sección 15).

## Marco teórico

Mantener la sección de regularización entrópica y las iteraciones de Sinkhorn.
Añadir, solo si la sesión de finalistas elige la variante debiased:

> Se emplea el baricentro de Wasserstein debiased de Janati, Cuturi y Gramfort
> (2020), que minimiza la suma ponderada de divergencias de Sinkhorn en lugar
> del costo regularizado, reduciendo el desenfoque introducido por `reg`.

Si gana la variante estándar, citar Solomon et al. (2015) como formulación
utilizada y registrar que la alternativa debiased se evaluó y se descartó por
costo/beneficio.

## Objetivo específico 1

> Los parámetros de generación incluyen la regularización `reg` y la variante
> del solver (Sinkhorn estándar o debiased), determinadas mediante un grid
> search por etapas en dos fases (cribado y confirmación), ejecutado por sesiones.

Mantener el costo medido a 64×64 y 224×224. Si la sesión 11 no se completa,
declararlo en limitaciones.

## Metodología, Fase 2b

> El baricentro se calculó con Sinkhorn estándar / debiased (tachar lo que no
> corresponda) sobre pares de la misma clase y vista, con pesos en [0.2, 0.8].
> El ajuste se realizó con un grid search por etapas, en dos fases (cribado
> barato y confirmación de finalistas) y por sesiones reanudables, con control
> de fuga mediante `particion.csv` (`train`, `val_reservada=False`) y tres clases.

## Limitaciones

- Ajuste del preprocesamiento con muestra pequeña en el cribado (21 imágenes)
  y confirmación con 45 imágenes por vista.
- Una sola base de datos (RSNA) y ausencia de validación clínica.
- Si aplica: reajuste de `reg` a 64×64 no completado.
- La variante estándar y la debiased se compararon solo entre finalistas; si la
  diferencia quedó dentro de la desviación entre semillas se eligió la más barata.

## Plan paso a paso

El cambio 3.10 (reajustar `reg` a 64×64) se mantiene y corresponde a la
sesión 11 de `results/gridsearch/bitacora_sesiones.md`.
