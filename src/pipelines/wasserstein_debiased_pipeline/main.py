# -*- coding: utf-8 -*-
"""main.py — Punto de entrada del pipeline debiased.

Flujo: selecciona N imágenes -> las agrupa (TAMANOS_GRUPO) -> baricentro
debiased por grupo (imagen nueva) -> mide tiempo/memoria/iteraciones/nitidez
-> guarda PNGs (carpeta que se BORRA y recrea) y results.csv.
La fidelidad SSIM se mide aparte con fidelidad.py.

Uso:
    python main.py --num-images 20
    python main.py --num-images 20 --data-dir data/raw/stl10_train --extension .png --output-dir resultados_stl10
    (STL10: primero python preparar_stl10.py --split train)

OJO: la carpeta de imágenes generadas se borra en cada corrida; usa un
--output-dir distinto por dataset. Ver --help para todas las opciones.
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
    varianza_laplaciano,
)


def parsear_argumentos():
    parser = argparse.ArgumentParser(
        description="Pipeline de baricentro de Wasserstein DEBIASED (POT)."
    )
    parser.add_argument("--num-images", type=int, required=True,
                        help="Cuántas imágenes tomar de la carpeta de datos.")
    parser.add_argument("--data-dir", type=str, default=config.CARPETA_DATOS_DEFAULT,
                        help=f"Carpeta de entrada (default: {config.CARPETA_DATOS_DEFAULT}).")
    parser.add_argument("--extension", type=str, default=config.EXTENSION_DICOM,
                        help=f"Extensión de entrada, ej. .dcm o .png (default: {config.EXTENSION_DICOM}).")
    parser.add_argument("--output-dir", type=str, default=config.CARPETA_RESULTADOS_DEFAULT,
                        help=f"Carpeta raíz de resultados (default: {config.CARPETA_RESULTADOS_DEFAULT}).")
    parser.add_argument("--aleatorio", action="store_true",
                        help="Selección aleatoria en vez de las primeras N (usa --semilla).")
    parser.add_argument("--semilla", type=int, default=None,
                        help="Semilla aleatoria. Si no se especifica, usa una basada en tiempo (corridas distintas).")
    return parser.parse_args()


def verificar_gpu():
    """Aborta con mensaje claro si se pide GPU pero no hay CUDA (antes de borrar nada)."""
    if "gpu" not in config.BACKENDS or config.CUDA_AVAILABLE:
        return
    if config.TORCH_AVAILABLE:
        import torch
        detalle = (f"PyTorch {torch.__version__} (CUDA de la compilación: {torch.version.cuda}). "
                   "Si termina en '+cpu' o CUDA es None, es build solo-CPU.")
    else:
        detalle = "PyTorch no está instalado."
    raise SystemExit(
        "ERROR: pipeline configurado para GPU pero PyTorch no detecta CUDA.\n"
        f"  Detectado: {detalle}\n"
        "  Revisar: 1) nvidia-smi  2) reinstalar PyTorch con CUDA (pytorch.org).\n"
        '  Para CPU a propósito: BACKENDS = ["cpu"] en config.py.'
    )


def main():
    args = parsear_argumentos()
    verificar_gpu()

    carpeta_imagenes_salida = os.path.join(args.output_dir, config.SUBCARPETA_IMAGENES)
    ruta_csv = os.path.join(args.output_dir, config.NOMBRE_CSV)

    # 1. Selección de imágenes de entrada
    rutas_disponibles = listar_dicoms(args.data_dir, args.extension)
    print(f"Se encontraron {len(rutas_disponibles)} imágenes '{args.extension}' en '{args.data_dir}'.")
    rutas_seleccionadas = seleccionar_imagenes(
        rutas_disponibles, args.num_images, aleatorio=args.aleatorio, semilla=args.semilla
    )
    print(f"Se usarán {len(rutas_seleccionadas)} imágenes.")

    print(f"Backends: {config.BACKENDS} | Métodos: {config.METODOS_SINKHORN}")
    if not config.CUDA_AVAILABLE:
        print("(Sin GPU/CUDA; solo se probará CPU)")

    # 2. Carpeta de salida (se limpia en cada corrida)
    os.makedirs(args.output_dir, exist_ok=True)
    limpiar_y_crear_carpeta(carpeta_imagenes_salida)
    print(f"Carpeta de generadas lista (limpia): '{carpeta_imagenes_salida}'")

    # 3. Todas las combinaciones del protocolo
    resultados = []
    combinaciones = itertools.product(
        config.RESOLUCIONES, config.TAMANOS_GRUPO, config.REGULARIZACIONES,
        config.BACKENDS, config.METODOS_SINKHORN,
    )
    for resolucion, tamano_grupo, reg, backend, metodo in combinaciones:
        if tamano_grupo > len(rutas_seleccionadas):
            print(f"Saltando: grupo de {tamano_grupo} pero solo hay {len(rutas_seleccionadas)} imágenes.")
            continue
        grupos = crear_grupos(rutas_seleccionadas, tamano_grupo)
        print(f"\n--- res={resolucion} grp={tamano_grupo} reg={reg} {backend}/{metodo} -> {len(grupos)} nueva(s) ---")

        for idx_grupo, rutas_grupo in enumerate(grupos):
            try:
                lote = preparar_lote(rutas_grupo, resolucion)
            except Exception as e:
                print(f"  Error preparando grupo {idx_grupo}: {e}")
                continue

            nombre_archivo = (
                f"barycenter_debiased_res{resolucion}_grp{tamano_grupo}_reg{reg}"
                f"_{backend}_{metodo}_g{idx_grupo:03d}.{config.FORMATO_IMAGEN_SALIDA}"
            )
            ruta_imagen_salida = os.path.join(carpeta_imagenes_salida, nombre_archivo)
            imagenes_usadas = ";".join(os.path.basename(r) for r in rutas_grupo)

            bary_final = None
            for rep in range(config.REPETICIONES):
                try:
                    bary, tiempo, memoria, iteraciones = medir_y_generar_barycenter(
                        lote, reg, backend, metodo=metodo)
                    bary_final = bary  # determinístico; basta el último
                    nitidez = varianza_laplaciano(bary)  # fuera del cronómetro
                    convergio = iteraciones is not None and iteraciones < config.NUM_ITER_MAX - 1
                    print(f"  grupo {idx_grupo} rep {rep + 1}/{config.REPETICIONES}: "
                          f"{tiempo:.3f}s, {memoria:.1f}MB, {iteraciones} it, nitidez={nitidez:.2f}"
                          + ("" if convergio else "  [NO CONVERGIÓ]"))
                    resultados.append({
                        "resolucion": resolucion, "tamano_grupo": tamano_grupo,
                        "reg": reg, "backend": backend, "metodo_sinkhorn": metodo,
                        "grupo_idx": idx_grupo, "imagenes_usadas": imagenes_usadas,
                        "repeticion": rep + 1, "tiempo_s": round(tiempo, 4),
                        "memoria_mb": round(memoria, 2), "iteraciones": iteraciones,
                        "convergio": convergio,
                        "nitidez_laplaciano": round(nitidez, 4),
                        "archivo_generado": nombre_archivo,
                    })
                except Exception as e:
                    print(f"  Error en grupo {idx_grupo}, rep {rep + 1}: {e}")

            if bary_final is not None:
                try:
                    guardar_imagen_generada(bary_final, ruta_imagen_salida)
                except Exception as e:
                    print(f"  Error guardando grupo {idx_grupo}: {e}")

    # 4. Métricas a CSV
    if resultados:
        with open(ruta_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=resultados[0].keys())
            writer.writeheader()
            writer.writerows(resultados)
        print(f"\nListo. {len(resultados)} filas en '{ruta_csv}'.")
        print(f"Imágenes en '{carpeta_imagenes_salida}'.")
    else:
        print("\nSin resultados. Revisa los errores de arriba.")


if __name__ == "__main__":
    main()
