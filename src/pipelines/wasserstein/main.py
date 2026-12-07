# -*- coding: utf-8 -*-
"""
main.py
-------
Punto de entrada del pipeline de generacion de imagenes por baricentro
de Wasserstein.

QUE HACE, EN ORDEN:
  1. Toma N imagenes .dcm de la carpeta de datos crudos (por defecto
     data/raw/stage_2_train_images).
  2. Las agrupa en lotes (segun TAMANOS_GRUPO en config.py) y calcula el
     baricentro de Wasserstein de cada lote -> esa es la "imagen nueva".
  3. Mide tiempo, memoria e iteraciones de cada calculo (protocolo ya
     validado en el benchmark original).
  4. Guarda las imagenes generadas en una carpeta que se BORRA Y VUELVE A
     CREAR en cada corrida, para que nunca se mezclen con corridas viejas.
  5. Guarda todas las metricas de costo/tiempo en results.csv.

COMO USARLO:
    python main.py --num-images 20
    python main.py --num-images 50 --data-dir data/raw/stage_2_train_images \
                    --output-dir resultados --aleatorio --semilla 7

Corre "python main.py --help" para ver todas las opciones.
"""

import argparse
import csv
import itertools
import os

import config
from barycenter_pipeline import medir_y_generar_barycenter
from io_utils import (
    crear_grupos,
    guardar_imagen_generada,
    limpiar_y_crear_carpeta,
    listar_dicoms,
    preparar_lote,
    seleccionar_imagenes,
)


def parsear_argumentos():
    parser = argparse.ArgumentParser(
        description="Pipeline de generacion de imagenes por baricentro de Wasserstein (POT)."
    )
    parser.add_argument(
        "--num-images", type=int, required=True,
        help="Cuantas imagenes .dcm tomar de la carpeta de datos.",
    )
    parser.add_argument(
        "--data-dir", type=str, default=config.CARPETA_DATOS_DEFAULT,
        help=f"Carpeta con los .dcm de entrada (default: {config.CARPETA_DATOS_DEFAULT}).",
    )
    parser.add_argument(
        "--output-dir", type=str, default=config.CARPETA_RESULTADOS_DEFAULT,
        help=f"Carpeta raiz de resultados (default: {config.CARPETA_RESULTADOS_DEFAULT}).",
    )
    parser.add_argument(
        "--aleatorio", action="store_true",
        help="Selecciona las imagenes al azar en vez de tomar las primeras N (usa --semilla).",
    )
    parser.add_argument(
        "--semilla", type=int, default=config.SEMILLA_DEFAULT,
        help=f"Semilla para la seleccion aleatoria (default: {config.SEMILLA_DEFAULT}).",
    )
    return parser.parse_args()


def main():
    args = parsear_argumentos()

    carpeta_imagenes_salida = os.path.join(args.output_dir, config.SUBCARPETA_IMAGENES)
    ruta_csv = os.path.join(args.output_dir, config.NOMBRE_CSV)

    # --- 1. Seleccionar imagenes de entrada --------------------------------
    rutas_disponibles = listar_dicoms(args.data_dir, config.EXTENSION_DICOM)
    print(f"Se encontraron {len(rutas_disponibles)} imagenes .dcm en '{args.data_dir}'.")

    rutas_seleccionadas = seleccionar_imagenes(
        rutas_disponibles, args.num_images, aleatorio=args.aleatorio, semilla=args.semilla
    )
    print(f"Se usaran {len(rutas_seleccionadas)} imagenes para esta corrida.")

    print(f"Backends a probar: {config.BACKENDS}")
    if not config.CUDA_AVAILABLE:
        print("(No se detecto GPU o PyTorch con CUDA; solo se probara CPU)")

    # --- 2. Preparar la carpeta de salida (se limpia en cada corrida) ------
    os.makedirs(args.output_dir, exist_ok=True)
    limpiar_y_crear_carpeta(carpeta_imagenes_salida)
    print(f"Carpeta de imagenes generadas lista (limpia): '{carpeta_imagenes_salida}'")

    # --- 3. Recorrer todas las combinaciones del protocolo -----------------
    resultados = []
    combinaciones = itertools.product(
        config.RESOLUCIONES, config.TAMANOS_GRUPO, config.REGULARIZACIONES, config.BACKENDS
    )

    for resolucion, tamano_grupo, reg, backend in combinaciones:
        if tamano_grupo > len(rutas_seleccionadas):
            print(
                f"Saltando combinacion: se necesitan grupos de {tamano_grupo} imagenes "
                f"pero solo hay {len(rutas_seleccionadas)} seleccionadas."
            )
            continue

        grupos = crear_grupos(rutas_seleccionadas, tamano_grupo)
        print(
            f"\n--- resolucion={resolucion} grupo={tamano_grupo} reg={reg} "
            f"backend={backend} -> {len(grupos)} imagen(es) nueva(s) ---"
        )

        for idx_grupo, rutas_grupo in enumerate(grupos):
            try:
                lote = preparar_lote(rutas_grupo, resolucion)
            except Exception as e:
                print(f"  Error preparando el grupo {idx_grupo}: {e}")
                continue

            nombre_archivo = (
                f"barycenter_res{resolucion}_grp{tamano_grupo}_reg{reg}"
                f"_{backend}_g{idx_grupo:03d}.{config.FORMATO_IMAGEN_SALIDA}"
            )
            ruta_imagen_salida = os.path.join(carpeta_imagenes_salida, nombre_archivo)
            imagenes_usadas = ";".join(os.path.basename(r) for r in rutas_grupo)

            bary_final = None
            for rep in range(config.REPETICIONES):
                try:
                    bary, tiempo, memoria, iteraciones = medir_y_generar_barycenter(
                        lote, reg, backend
                    )
                    bary_final = bary  # el calculo es deterministico; nos quedamos con el ultimo
                    print(
                        f"  grupo {idx_grupo} rep {rep + 1}/{config.REPETICIONES}: "
                        f"{tiempo:.3f}s, {memoria:.1f}MB, {iteraciones} iteraciones"
                    )
                    resultados.append({
                        "resolucion": resolucion,
                        "tamano_grupo": tamano_grupo,
                        "reg": reg,
                        "backend": backend,
                        "grupo_idx": idx_grupo,
                        "imagenes_usadas": imagenes_usadas,
                        "repeticion": rep + 1,
                        "tiempo_s": round(tiempo, 4),
                        "memoria_mb": round(memoria, 2),
                        "iteraciones": iteraciones,
                        "archivo_generado": nombre_archivo,
                    })
                except Exception as e:
                    print(f"  Error en grupo {idx_grupo}, repeticion {rep + 1}: {e}")

            if bary_final is not None:
                try:
                    guardar_imagen_generada(bary_final, ruta_imagen_salida)
                except Exception as e:
                    print(f"  Error guardando la imagen del grupo {idx_grupo}: {e}")

    # --- 4. Guardar metricas de costo/tiempo -------------------------------
    if resultados:
        with open(ruta_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=resultados[0].keys())
            writer.writeheader()
            writer.writerows(resultados)
        print(f"\nListo. {len(resultados)} filas de metricas guardadas en '{ruta_csv}'.")
        print(f"Imagenes nuevas guardadas en '{carpeta_imagenes_salida}'.")
    else:
        print("\nNo se genero ningun resultado. Revisa los mensajes de error de arriba.")


if __name__ == "__main__":
    main()
