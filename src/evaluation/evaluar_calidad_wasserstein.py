"""
Evaluación de calidad de imágenes generadas por Baricentros de Wasserstein
(comparación contra radiografías reales del dataset RSNA Pneumonia)

Métricas incluidas:
    - FID  (Fréchet Inception Distance)  -> realismo a nivel de distribución
    - SSIM (Structural Similarity)        -> fidelidad estructural por par
    - PSNR (Peak Signal-to-Noise Ratio)   -> fidelidad a nivel de píxel
    - LPIPS (Learned Perceptual Similarity)-> similitud perceptual (red preentrenada)

Requisitos:
    pip install pytorch-fid lpips scikit-image torch torchvision opencv-python-headless pydicom --break-system-packages
"""

import os
import glob
import csv
import json
import hashlib
import numpy as np
import cv2
import torch
import lpips
from scipy import linalg
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from pytorch_fid import fid_score
from pytorch_fid.inception import InceptionV3

# Extensiones que pytorch-fid reconoce internamente (pytorch_fid/fid_score.py)
EXTENSIONES_FID = {"bmp", "jpg", "jpeg", "pgm", "png", "ppm", "tif", "tiff", "webp"}

# Raiz del proyecto: src/evaluation/evaluar_calidad_wasserstein.py -> parents[2] = Tesis/
from pathlib import Path as _Path
_RAIZ = _Path(__file__).resolve().parents[2]
CARPETA_CACHE_FID = str(_RAIZ / ".fid_cache")
DIR_METRICS_DEFAULT = str(_RAIZ / "results" / "metrics")
DIR_FIGURES_DEFAULT = str(_RAIZ / "results" / "figures")


# ---------------------------------------------------------------------------
# Parche de compatibilidad: en versiones recientes de scipy, sqrtm() ya no
# acepta el argumento 'disp' ni devuelve una tupla (resultado, error_est).
# pytorch-fid sigue usando la firma vieja, así que reemplazamos su función
# por una versión equivalente compatible con scipy nuevo.
# ---------------------------------------------------------------------------
def _frechet_distance_compatible(mu1, sigma1, mu2, sigma2, eps=1e-6):
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)

    assert mu1.shape == mu2.shape, "Los vectores de medias tienen longitudes distintas"
    assert sigma1.shape == sigma2.shape, "Las matrices de covarianza tienen dimensiones distintas"

    diff = mu1 - mu2

    resultado = linalg.sqrtm(sigma1.dot(sigma2))
    covmean = resultado[0] if isinstance(resultado, tuple) else resultado

    if not np.isfinite(covmean).all():
        print(f"  Aviso: producto casi singular en el cálculo del FID; se agrega {eps} a la diagonal.")
        offset = np.eye(sigma1.shape[0]) * eps
        resultado = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
        covmean = resultado[0] if isinstance(resultado, tuple) else resultado

    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError(f"Componente imaginaria significativa en covmean: {m}")
        covmean = covmean.real

    tr_covmean = np.trace(covmean)

    return diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean


fid_score.calculate_frechet_distance = _frechet_distance_compatible


# ---------------------------------------------------------------------------
# Cacheo de estadísticas (mu, sigma) por carpeta, para no repetir la
# extracción de activaciones de InceptionV3 (la parte lenta) si vuelves a
# correr el script.
# ---------------------------------------------------------------------------
def _clave_cache(carpeta: str) -> str:
    archivos = sorted(glob.glob(os.path.join(carpeta, "*")))
    firma = f"{os.path.abspath(carpeta)}|{len(archivos)}"
    return hashlib.md5(firma.encode()).hexdigest()


def _obtener_estadisticas(carpeta: str, model, batch_size, dims, device, usar_cache=True):
    os.makedirs(CARPETA_CACHE_FID, exist_ok=True)
    ruta_cache = os.path.join(CARPETA_CACHE_FID, _clave_cache(carpeta) + ".npz")

    if usar_cache and os.path.exists(ruta_cache):
        print(f"  Usando estadísticas cacheadas para '{carpeta}'")
        datos = np.load(ruta_cache)
        return datos["mu"], datos["sigma"]

    mu, sigma = fid_score.compute_statistics_of_path(carpeta, model, batch_size, dims, device, num_workers=0)

    if usar_cache:
        np.savez(ruta_cache, mu=mu, sigma=sigma)

    return mu, sigma


# ---------------------------------------------------------------------------
# 0. Utilidades de diagnóstico / conversión DICOM -> PNG
# ---------------------------------------------------------------------------
def contar_imagenes_validas(carpeta: str) -> dict:
    """Cuenta cuántos archivos en 'carpeta' tienen una extensión que pytorch-fid
    reconoce, y reporta qué otras extensiones hay presentes (para detectar,
    p. ej., que en realidad son .dcm)."""
    if not os.path.isdir(carpeta):
        return {"existe": False, "validas": 0, "extensiones_encontradas": {}}

    conteo_ext = {}
    for ruta in glob.glob(os.path.join(carpeta, "*")):
        if os.path.isfile(ruta):
            ext = os.path.splitext(ruta)[1].lower().lstrip(".")
            conteo_ext[ext] = conteo_ext.get(ext, 0) + 1

    validas = sum(n for ext, n in conteo_ext.items() if ext in EXTENSIONES_FID)
    return {"existe": True, "validas": validas, "extensiones_encontradas": conteo_ext}


def verificar_carpetas_fid(ruta_reales: str, ruta_generadas: str) -> None:
    """Lanza un error claro y explicativo si alguna carpeta no tiene imágenes
    en un formato que pytorch-fid pueda leer, en vez de dejar que reviente
    con 'batch_size=0'."""
    for nombre, ruta in [("reales", ruta_reales), ("generadas", ruta_generadas)]:
        info = contar_imagenes_validas(ruta)
        if not info["existe"]:
            raise FileNotFoundError(f"La carpeta de {nombre} no existe: {ruta}")
        if info["validas"] == 0:
            raise ValueError(
                f"La carpeta de {nombre} ('{ruta}') no contiene imágenes en un "
                f"formato soportado por pytorch-fid ({sorted(EXTENSIONES_FID)}).\n"
                f"Extensiones encontradas ahí: {info['extensiones_encontradas'] or 'ninguna'}.\n"
                f"Si son archivos DICOM (.dcm), conviértelos primero con "
                f"convertir_dicom_a_png() antes de calcular el FID."
            )
        print(f"  Carpeta '{nombre}': {info['validas']} imágenes válidas encontradas ({ruta})")


def convertir_dicom_a_png(carpeta_dicom: str, carpeta_salida: str, limite: int = None) -> int:
    """Convierte todos los .dcm de carpeta_dicom a .png en carpeta_salida.
    Requiere: pip install pydicom --break-system-packages
    Devuelve el número de imágenes convertidas."""
    import pydicom  # import local para no exigir la dependencia si no se usa

    os.makedirs(carpeta_salida, exist_ok=True)
    rutas_dcm = sorted(glob.glob(os.path.join(carpeta_dicom, "*.dcm")))
    if limite:
        rutas_dcm = rutas_dcm[:limite]

    convertidas = 0
    for ruta in rutas_dcm:
        try:
            ds = pydicom.dcmread(ruta)
            img = ds.pixel_array.astype(np.float32)
            # Normalizar a 0-255 para poder guardarla como PNG de 8 bits
            img -= img.min()
            maximo = img.max()
            if maximo > 0:
                img = img / maximo * 255.0
            img = img.astype(np.uint8)

            nombre_base = os.path.splitext(os.path.basename(ruta))[0]
            ruta_salida = os.path.join(carpeta_salida, nombre_base + ".png")
            cv2.imwrite(ruta_salida, img)
            convertidas += 1
        except Exception as e:
            print(f"  Aviso: no se pudo convertir {ruta}: {e}")

    print(f"Convertidas {convertidas} imágenes DICOM -> PNG en '{carpeta_salida}'")
    return convertidas


# ---------------------------------------------------------------------------
# 1. FID entre carpeta de imágenes reales y carpeta de imágenes generadas
#    (no requiere que estén emparejadas 1 a 1, compara distribuciones)
# ---------------------------------------------------------------------------
def calcular_fid(
    ruta_reales: str,
    ruta_generadas: str,
    batch_size: int = 32,
    device: str = None,
    usar_cache: bool = True,
) -> float:
    """
    ruta_reales / ruta_generadas: carpetas con imágenes .png/.jpg
    Requiere al menos ~30-50 imágenes por carpeta para que el FID sea confiable.

    usar_cache=True guarda/reutiliza las estadísticas (mu, sigma) de cada
    carpeta en '.fid_cache/', para no repetir la extracción de activaciones
    de InceptionV3 (la parte lenta) si vuelves a correr el script.
    """
    verificar_carpetas_fid(ruta_reales, ruta_generadas)

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dims = 2048  # dimensión estándar de InceptionV3 pool3
    block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[dims]
    model = InceptionV3([block_idx]).to(device)

    print("  Obteniendo estadísticas de imágenes reales...")
    mu1, sigma1 = _obtener_estadisticas(ruta_reales, model, batch_size, dims, device, usar_cache)
    print("  Obteniendo estadísticas de imágenes generadas...")
    mu2, sigma2 = _obtener_estadisticas(ruta_generadas, model, batch_size, dims, device, usar_cache)

    return _frechet_distance_compatible(mu1, sigma1, mu2, sigma2)


# ---------------------------------------------------------------------------
# 2. SSIM y PSNR por par (imagen real vs su versión generada/aumentada)
# ---------------------------------------------------------------------------
def cargar_gris(ruta_img: str) -> np.ndarray:
    img = cv2.imread(ruta_img, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"No se pudo leer: {ruta_img}")
    return img


def calcular_ssim_psnr(ruta_real: str, ruta_generada: str) -> dict:
    real = cargar_gris(ruta_real)
    generada = cargar_gris(ruta_generada)

    # Igualar tamaños si difieren
    if real.shape != generada.shape:
        generada = cv2.resize(generada, (real.shape[1], real.shape[0]))

    valor_ssim = ssim(real, generada, data_range=255)
    valor_psnr = psnr(real, generada, data_range=255)
    return {"ssim": valor_ssim, "psnr": valor_psnr}


# ---------------------------------------------------------------------------
# 3. LPIPS (similitud perceptual) por par
# ---------------------------------------------------------------------------
_modelo_lpips = None


def _obtener_modelo_lpips(device: str = None):
    global _modelo_lpips
    if _modelo_lpips is None:
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        _modelo_lpips = lpips.LPIPS(net="alex").to(device)
    return _modelo_lpips


def _preparar_tensor_lpips(ruta_img: str, device: str) -> torch.Tensor:
    img = cv2.imread(ruta_img, cv2.IMREAD_GRAYSCALE)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    img_rgb = cv2.resize(img_rgb, (256, 256))
    tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 127.5 - 1.0  # rango [-1, 1]
    return tensor.unsqueeze(0).to(device)


# ---------------------------------------------------------------------------
# 3b. SSIM + PSNR + LPIPS calculados juntos, por imagen individual.
#     Devuelve una lista con el detalle de CADA par (no solo el promedio),
#     que es lo que necesitas para exportar a CSV, graficar distribuciones
#     y encontrar las imágenes mejor/peor generadas.
# ---------------------------------------------------------------------------
def calcular_metricas_por_par(pares_rutas: list, device: str = None) -> list:
    """pares_rutas: lista de tuplas (ruta_real, ruta_generada)
    Devuelve: [{"nombre_imagen": ..., "ssim": ..., "psnr": ..., "lpips": ...}, ...]"""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    modelo_lpips = _obtener_modelo_lpips(device)

    detalle = []
    with torch.no_grad():
        for ruta_real, ruta_generada in pares_rutas:
            r = calcular_ssim_psnr(ruta_real, ruta_generada)

            t_real = _preparar_tensor_lpips(ruta_real, device)
            t_generada = _preparar_tensor_lpips(ruta_generada, device)
            valor_lpips = modelo_lpips(t_real, t_generada).item()

            detalle.append(
                {
                    "nombre_imagen": os.path.basename(ruta_real),
                    "ssim": r["ssim"],
                    "psnr": r["psnr"],
                    "lpips": valor_lpips,
                }
            )

    return detalle


def resumir_metricas_por_par(detalle: list) -> dict:
    """Promedios y desviaciones estándar a partir de la lista que devuelve
    calcular_metricas_por_par()."""
    if not detalle:
        return {}
    ssims = [d["ssim"] for d in detalle]
    psnrs = [d["psnr"] for d in detalle]
    lpips_vals = [d["lpips"] for d in detalle]
    return {
        "ssim_promedio": float(np.mean(ssims)),
        "ssim_std": float(np.std(ssims)),
        "psnr_promedio": float(np.mean(psnrs)),
        "psnr_std": float(np.std(psnrs)),
        "lpips_promedio": float(np.mean(lpips_vals)),
        "lpips_std": float(np.std(lpips_vals)),
    }


# ---------------------------------------------------------------------------
# 3c. Emparejamiento por MANIFIESTO (caso baricentros: cada generada viene
#     de un GRUPO de varias imágenes reales, no de una sola). Usa el CSV que
#     genera barycenter_pipeline.py (columna 'imagenes_usadas').
# ---------------------------------------------------------------------------
def leer_manifiesto_csv(ruta_csv: str) -> list:
    """Lee el CSV de barycenter_pipeline.py y devuelve una lista de dicts,
    uno por baricentro generado, con 'imagenes_usadas' ya separado en una
    lista de nombres de archivo .dcm (venían unidos con ';')."""
    if not os.path.exists(ruta_csv):
        raise FileNotFoundError(f"No se encontró el manifiesto CSV: {ruta_csv}")

    with open(ruta_csv, newline="", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))

    for fila in filas:
        fila["imagenes_usadas"] = [n.strip() for n in fila["imagenes_usadas"].split(";") if n.strip()]

    return filas


def _dcm_a_png(nombre_dcm: str) -> str:
    """'archivo.dcm' -> 'archivo.png' (mismo criterio que usa convertir_dicom_a_png)."""
    return os.path.splitext(nombre_dcm)[0] + ".png"


def calcular_metricas_desde_manifiesto(
    ruta_csv: str,
    carpeta_reales: str,
    carpeta_generadas: str,
    device: str = None,
) -> tuple:
    """
    Compara cada baricentro generado contra CADA imagen real que formó su
    propio grupo (según la columna 'imagenes_usadas' del manifiesto), en vez
    de buscar un archivo real con el mismo nombre (que no existe cuando el
    baricentro resume varias imágenes).

    Devuelve: (detalle_pares, detalle_grupos)
        detalle_pares:  una fila por cada par individual (real, generada)
                         -> útil para histogramas y ver outliers puntuales
        detalle_grupos: una fila por baricentro, con TODOS los metadatos
                         originales del CSV (reg, backend, tamano_grupo,
                         tiempo_s, memoria_mb, iteraciones, ...) más el
                         promedio de ssim/psnr/lpips dentro de ese grupo
                         -> útil para correlacionar hiperparámetros con calidad
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    modelo_lpips = _obtener_modelo_lpips(device)

    manifiesto = leer_manifiesto_csv(ruta_csv)
    print(f"  Manifiesto leído: {len(manifiesto)} filas en '{ruta_csv}'")

    # Varias filas pueden compartir el mismo 'archivo_generado' (p. ej. varias
    # 'repeticion' del mismo experimento, usadas solo para medir tiempo/memoria
    # de forma repetida). Como el algoritmo es determinista, esas filas
    # corresponden a la MISMA imagen generada; calcular SSIM/PSNR/LPIPS varias
    # veces sobre ella no aporta nada y sesga el promedio hacia los
    # experimentos más repetidos. Nos quedamos con una sola fila por imagen.
    vistos = set()
    filas_unicas = []
    for fila in manifiesto:
        clave = fila["archivo_generado"]
        if clave in vistos:
            continue
        vistos.add(clave)
        filas_unicas.append(fila)

    n_duplicados = len(manifiesto) - len(filas_unicas)
    if n_duplicados > 0:
        print(
            f"  Aviso: {n_duplicados} filas repetían el mismo 'archivo_generado' "
            f"(mismas repeticiones del experimento); se calcula la calidad una sola vez "
            f"por imagen única ({len(filas_unicas)} baricentros distintos)."
        )

    detalle_pares = []
    detalle_grupos = []

    with torch.no_grad():
        for fila in filas_unicas:
            archivo_generado = fila["archivo_generado"]
            ruta_generada = os.path.join(carpeta_generadas, archivo_generado)

            if not os.path.exists(ruta_generada):
                print(f"  Aviso: no existe '{ruta_generada}' (grupo {fila.get('grupo_idx')}); se omite.")
                continue

            ssims, psnrs, lpips_vals = [], [], []

            for nombre_dcm in fila["imagenes_usadas"]:
                nombre_png = _dcm_a_png(nombre_dcm)
                ruta_real = os.path.join(carpeta_reales, nombre_png)

                if not os.path.exists(ruta_real):
                    print(f"  Aviso: no existe la real '{ruta_real}' (grupo {fila.get('grupo_idx')}); se omite ese par.")
                    continue

                r = calcular_ssim_psnr(ruta_real, ruta_generada)
                t_real = _preparar_tensor_lpips(ruta_real, device)
                t_generada = _preparar_tensor_lpips(ruta_generada, device)
                valor_lpips = modelo_lpips(t_real, t_generada).item()

                ssims.append(r["ssim"])
                psnrs.append(r["psnr"])
                lpips_vals.append(valor_lpips)

                detalle_pares.append(
                    {
                        "grupo_idx": fila.get("grupo_idx"),
                        "archivo_generado": archivo_generado,
                        "imagen_real": nombre_png,
                        "ssim": r["ssim"],
                        "psnr": r["psnr"],
                        "lpips": valor_lpips,
                    }
                )

            if not ssims:
                continue

            fila_grupo = dict(fila)
            fila_grupo["imagenes_usadas"] = ";".join(fila["imagenes_usadas"])
            fila_grupo["n_imagenes_comparadas"] = len(ssims)
            fila_grupo["ssim_promedio_grupo"] = float(np.mean(ssims))
            fila_grupo["psnr_promedio_grupo"] = float(np.mean(psnrs))
            fila_grupo["lpips_promedio_grupo"] = float(np.mean(lpips_vals))
            detalle_grupos.append(fila_grupo)

    return detalle_pares, detalle_grupos



def evaluar_calidad_generadas(carpeta_reales: str, carpeta_generadas: str, ruta_manifiesto_csv: str = None):
    """
    Genera un reporte con FID (distribución) + SSIM/PSNR/LPIPS.

    ruta_manifiesto_csv: ruta al CSV que genera barycenter_pipeline.py
        (con la columna 'imagenes_usadas'). Si se da, cada baricentro se
        compara contra las imágenes reales que efectivamente lo formaron.
        Si no se da (o el archivo no existe), solo se calcula el FID.

    Devuelve: (reporte, detalle_pares, detalle_grupos)
        reporte:        dict con los promedios (fid, ssim_promedio, etc.)
        detalle_pares:  métricas de cada par individual (real, generada)
        detalle_grupos: métricas por baricentro + metadatos del CSV
                         (reg, backend, tamano_grupo, tiempo_s, ...)
    """
    print("Verificando carpetas...")
    print("Calculando FID (esto puede tardar unos minutos)...")
    valor_fid = calcular_fid(carpeta_reales, carpeta_generadas)
    reporte = {"fid": valor_fid}
    detalle_pares, detalle_grupos = [], []

    if ruta_manifiesto_csv and os.path.exists(ruta_manifiesto_csv):
        print("Calculando SSIM/PSNR/LPIPS por grupo (usando el manifiesto)...")
        detalle_pares, detalle_grupos = calcular_metricas_desde_manifiesto(
            ruta_manifiesto_csv, carpeta_reales, carpeta_generadas
        )
        reporte.update(resumir_metricas_por_par(detalle_pares))
    else:
        print("Aviso: no se dio un manifiesto CSV válido; se omite SSIM/PSNR/LPIPS.")

    return reporte, detalle_pares, detalle_grupos


# ---------------------------------------------------------------------------
# 4b. Exportar resultados a archivos, para poder analizarlos después
#     (Excel/pandas, la tesis, gráficas, etc.)
# ---------------------------------------------------------------------------
def guardar_resumen_json(reporte: dict, ruta_salida: str = None) -> None:
    """Guarda los valores promedio (fid, ssim_promedio, psnr_promedio, lpips_promedio, etc.)."""
    ruta_salida = ruta_salida or os.path.join(DIR_METRICS_DEFAULT, "reporte_resumen.json")
    os.makedirs(os.path.dirname(ruta_salida), exist_ok=True)
    with open(ruta_salida, "w", encoding="utf-8") as f:
        json.dump(reporte, f, indent=2, ensure_ascii=False)
    print(f"Resumen guardado en '{ruta_salida}'")


def guardar_detalle_csv(detalle_por_par: list, ruta_salida: str = None) -> None:
    """Guarda una fila por imagen (nombre_imagen, ssim, psnr, lpips).
    Ábrelo en Excel/Sheets/pandas para hacer tu propio análisis: histogramas,
    filtrar outliers, correlacionar con otras variables, etc."""
    if not detalle_por_par:
        print("No hay detalle por par para guardar (no se encontraron pares emparejados).")
        return
    if ruta_salida is None:
        # Distinguir pares vs grupos por las claves presentes
        es_grupo = "ssim_promedio_grupo" in detalle_por_par[0] or "archivo_generado" in detalle_por_par[0] and "imagen_real" not in detalle_por_par[0] and "nombre_imagen" not in detalle_por_par[0]
        nombre = "metricas_por_grupo.csv" if es_grupo else "metricas_por_par.csv"
        ruta_salida = os.path.join(DIR_METRICS_DEFAULT, nombre)
    os.makedirs(os.path.dirname(ruta_salida), exist_ok=True)
    with open(ruta_salida, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(detalle_por_par[0].keys()))
        writer.writeheader()
        writer.writerows(detalle_por_par)
    print(f"Detalle por imagen guardado en '{ruta_salida}' ({len(detalle_por_par)} filas)")


def graficar_distribuciones(detalle_por_par: list, carpeta_salida: str = None) -> None:
    """Genera histogramas de SSIM, PSNR y LPIPS, y un dispersograma SSIM vs LPIPS,
    para inspeccionar visualmente qué tan parejo (o disperso) es el resultado
    entre todas las imágenes, y detectar outliers.
    Requiere: pip install matplotlib --break-system-packages"""
    carpeta_salida = carpeta_salida or DIR_FIGURES_DEFAULT
    if not detalle_por_par:
        print("No hay detalle por par para graficar.")
        return

    import matplotlib
    matplotlib.use("Agg")  # backend sin interfaz gráfica, seguro para correr como script
    import matplotlib.pyplot as plt

    os.makedirs(carpeta_salida, exist_ok=True)

    ssims = [d["ssim"] for d in detalle_por_par]
    psnrs = [d["psnr"] for d in detalle_por_par]
    lpips_vals = [d["lpips"] for d in detalle_por_par]

    for nombre_metrica, valores, etiqueta in [
        ("ssim", ssims, "SSIM"),
        ("psnr", psnrs, "PSNR (dB)"),
        ("lpips", lpips_vals, "LPIPS"),
    ]:
        plt.figure(figsize=(6, 4))
        plt.hist(valores, bins=30, color="#4C72B0", edgecolor="black")
        plt.xlabel(etiqueta)
        plt.ylabel("Número de imágenes")
        plt.title(f"Distribución de {etiqueta} (reales vs. generadas)")
        plt.tight_layout()
        plt.savefig(os.path.join(carpeta_salida, f"histograma_{nombre_metrica}.png"), dpi=150)
        plt.close()

    plt.figure(figsize=(6, 5))
    plt.scatter(ssims, lpips_vals, alpha=0.5, s=15, color="#C44E52")
    plt.xlabel("SSIM (más alto = más parecido estructuralmente)")
    plt.ylabel("LPIPS (más bajo = más parecido perceptualmente)")
    plt.title("SSIM vs. LPIPS por imagen")
    plt.tight_layout()
    plt.savefig(os.path.join(carpeta_salida, "dispersion_ssim_vs_lpips.png"), dpi=150)
    plt.close()

    print(f"Gráficas guardadas en '{carpeta_salida}/'")


def graficar_metrica_vs_hiperparametro(
    detalle_grupos: list,
    columna_x: str,
    columna_y: str,
    carpeta_salida: str = None,
) -> None:
    """Grafica una métrica de calidad (columna_y, ej. 'ssim_promedio_grupo')
    contra un hiperparámetro del manifiesto (columna_x, ej. 'reg', 'backend',
    'tamano_grupo'). Si columna_x es numérica hace un scatter; si es texto
    (categórica) hace un boxplot por categoría.

    Ejemplos de preguntas que esto responde para tu tesis:
        - ¿La regularización (reg) afecta la calidad (ssim_promedio_grupo)?
        - ¿gpu es más rápido (tiempo_s) que cpu sin perder calidad?
        - ¿Grupos más grandes (tamano_grupo) generan baricentros peores?
    """
    carpeta_salida = carpeta_salida or DIR_FIGURES_DEFAULT
    if not detalle_grupos:
        print("No hay detalle por grupo para graficar.")
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(carpeta_salida, exist_ok=True)

    valores_x_crudos = [fila[columna_x] for fila in detalle_grupos]
    valores_y = [float(fila[columna_y]) for fila in detalle_grupos]

    es_numerico = True
    valores_x = []
    for v in valores_x_crudos:
        try:
            valores_x.append(float(v))
        except (TypeError, ValueError):
            es_numerico = False
            break

    plt.figure(figsize=(6, 5))
    if es_numerico:
        plt.scatter(valores_x, valores_y, alpha=0.6, s=25, color="#4C72B0")
    else:
        categorias = sorted(set(valores_x_crudos))
        datos_por_categoria = [
            [valores_y[i] for i, v in enumerate(valores_x_crudos) if v == cat] for cat in categorias
        ]
        plt.boxplot(datos_por_categoria)
        plt.xticks(range(1, len(categorias) + 1), categorias)

    plt.xlabel(columna_x)
    plt.ylabel(columna_y)
    plt.title(f"{columna_y} vs. {columna_x}")
    plt.tight_layout()
    ruta = os.path.join(carpeta_salida, f"{columna_y}_vs_{columna_x}.png")
    plt.savefig(ruta, dpi=150)
    plt.close()
    print(f"Gráfica guardada en '{ruta}'")


def imprimir_casos_extremos(detalle_por_par: list, n: int = 5) -> None:
    """Muestra las n imágenes con mejor y peor LPIPS (la métrica más alineada
    con percepción humana). Útil para elegir ejemplos concretos que mostrar
    en la tesis, o para revisar visualmente qué está fallando en los peores casos."""
    if not detalle_por_par:
        return

    def _etiqueta(d: dict) -> str:
        if "nombre_imagen" in d:
            return d["nombre_imagen"]
        return f"{d.get('archivo_generado', '?')}  <->  {d.get('imagen_real', '?')}"

    ordenado = sorted(detalle_por_par, key=lambda d: d["lpips"])
    print(f"\nMejores {n} coincidencias (LPIPS más bajo = más parecidas perceptualmente):")
    for d in ordenado[:n]:
        print(f"  {_etiqueta(d)}: ssim={d['ssim']:.3f}  psnr={d['psnr']:.2f}  lpips={d['lpips']:.4f}")
    print(f"\nPeores {n} coincidencias (LPIPS más alto = más distintas perceptualmente):")
    for d in ordenado[-n:]:
        print(f"  {_etiqueta(d)}: ssim={d['ssim']:.3f}  psnr={d['psnr']:.2f}  lpips={d['lpips']:.4f}")


# ---------------------------------------------------------------------------
# 5. Ejemplo de uso
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    CARPETA_REALES_DICOM = str(_RAIZ / "data" / "raw" / "rsna" / "stage_2_train_images")  # .dcm originales
    CARPETA_REALES = str(_RAIZ / "data" / "raw" / "rsna" / "stage_2_train_images_png")  # version PNG
    CARPETA_GENERADAS = str(_RAIZ / "results" / "pipelines" / "pipeline_debiased" / "ultima_corrida" / "imagenes_generadas")
    RUTA_MANIFIESTO_CSV = str(_RAIZ / "results" / "pipelines" / "pipeline_debiased" / "ultima_corrida" / "results.csv")

    # Si aún no existe la carpeta de reales en PNG, conviértela desde DICOM.
    # (Pon un 'limite' si solo quieres convertir una muestra para pruebas rápidas.)
    if not os.path.isdir(CARPETA_REALES) or contar_imagenes_validas(CARPETA_REALES)["validas"] == 0:
        print(f"No se encontraron PNGs en '{CARPETA_REALES}'. Convirtiendo desde DICOM...")
        convertir_dicom_a_png(CARPETA_REALES_DICOM, CARPETA_REALES)

    reporte, detalle_pares, detalle_grupos = evaluar_calidad_generadas(
        CARPETA_REALES, CARPETA_GENERADAS, ruta_manifiesto_csv=RUTA_MANIFIESTO_CSV
    )

    print("\n--- Reporte de calidad (promedios) ---")
    for k, v in reporte.items():
        print(f"{k}: {v:.4f}")

    # Archivos para analizar los resultados después:
    guardar_resumen_json(reporte, os.path.join(DIR_METRICS_DEFAULT, "reporte_resumen.json"))
    guardar_detalle_csv(detalle_pares, os.path.join(DIR_METRICS_DEFAULT, "metricas_por_par.csv"))
    guardar_detalle_csv(detalle_grupos, os.path.join(DIR_METRICS_DEFAULT, "metricas_por_grupo.csv"))
    graficar_distribuciones(detalle_pares, DIR_FIGURES_DEFAULT)
    imprimir_casos_extremos(detalle_pares, n=5)

    # Relacionar hiperparámetros con calidad (ajusta las columnas a lo que te interese):
    if detalle_grupos:
        graficar_metrica_vs_hiperparametro(detalle_grupos, "reg", "ssim_promedio_grupo")
        graficar_metrica_vs_hiperparametro(detalle_grupos, "tamano_grupo", "ssim_promedio_grupo")

    # Para tiempo/memoria sí interesa ver TODAS las repeticiones (no deduplicadas),
    # para capturar la variabilidad entre corridas del mismo experimento.
    if os.path.exists(RUTA_MANIFIESTO_CSV):
        manifiesto_completo = leer_manifiesto_csv(RUTA_MANIFIESTO_CSV)
        graficar_metrica_vs_hiperparametro(manifiesto_completo, "backend", "tiempo_s")