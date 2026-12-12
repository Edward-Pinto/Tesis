"""Dataset de radiografías a partir de los manifiestos de construir_datasets.py."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

CLASES_3 = ["Normal", "No Lung Opacity / Not Normal", "Lung Opacity"]
CLASES_BIN = ["Sin neumonia", "Neumonia (Lung Opacity)"]

MEDIA = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def nombres_clases(esquema):
    return CLASES_BIN if esquema == "binario" else CLASES_3


def etiqueta(clase, esquema):
    if esquema == "binario":
        return int(clase == "Lung Opacity")
    return CLASES_3.index(clase)


class RadiografiasDataset(Dataset):
    """Lee PNG en escala de grises, los lleva a 3 canales y normaliza con las
    estadísticas de ImageNet (los pesos preentrenados lo esperan).

    No aplica aumento en línea a propósito: el aumento es la variable del
    experimento y ya está hecho (offline) en las versiones del dataset."""

    def __init__(self, manifiesto, raiz=".", esquema="binario", tamano=224, limite=None, semilla=0):
        df = pd.read_csv(manifiesto)
        if limite and len(df) > limite:
            df = df.sample(n=limite, random_state=semilla).reset_index(drop=True)
        self.df = df
        self.raiz = Path(raiz)
        self.tamano = tamano
        self.esquema = esquema
        self.y = np.array([etiqueta(c, esquema) for c in df["clase"]], dtype=np.int64)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        ruta = self.raiz / self.df["ruta"].iloc[i]
        try:
            img = Image.open(ruta)
            if img.mode in ("I;16", "I"):             # PNG de 16 bits: escalar, no recortar
                arr = np.asarray(img, dtype=np.float32)
                img = Image.fromarray(np.clip(arr / 257.0, 0, 255).astype(np.uint8))
            else:
                img = img.convert("L")
        except FileNotFoundError:
            raise FileNotFoundError(f"No existe la imagen {ruta} (revisa --raiz y los manifiestos)") from None
        if img.size != (self.tamano, self.tamano):
            img = img.resize((self.tamano, self.tamano), Image.BILINEAR)
        a = np.asarray(img, dtype=np.float32) / 255.0
        a = np.repeat(a[None], 3, axis=0)
        a = (a - MEDIA) / STD
        return torch.from_numpy(a), int(self.y[i])
