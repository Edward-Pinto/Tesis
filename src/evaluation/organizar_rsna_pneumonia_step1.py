import os
import shutil
from pathlib import Path
from collections import Counter

import pandas as pd
import pydicom
from tqdm import tqdm


def main():
    # Rutas
    base_raw = Path("data/raw/rsna_dataset")
    img_dir = base_raw / "stage_2_train_images"
    labels_csv = base_raw / "stage_2_train_labels.csv"

    out_root = Path("data/processed/Final_preprocessed/step_1")
    neumonia_dir = out_root / "Neumonia"
    no_neumonia_dir = out_root / "No_neumonia"
    ap_dir = neumonia_dir / "AP"
    pa_dir = neumonia_dir / "PA"

    # Crear carpetas
    for d in [neumonia_dir, no_neumonia_dir, ap_dir, pa_dir]:
        d.mkdir(parents=True, exist_ok=True)

    print(f"Leyendo etiquetas: {labels_csv}")
    df = pd.read_csv(labels_csv)
    
    # Obtener un registro único por paciente (hay casos con múltiples filas por bbox)
    df_unique = df.drop_duplicates(subset=["patientId"])[["patientId", "Target"]]
    print(f"Pacientes únicos: {len(df_unique)}")

    stats = Counter()
    missing = []
    unknown_view = []

    for _, row in tqdm(df_unique.iterrows(), total=len(df_unique), desc="Organizando DICOMs"):
        pid = row["patientId"]
        target = int(row["Target"])
        src_dcm = img_dir / f"{pid}.dcm"

        if not src_dcm.exists():
            missing.append(pid)
            continue

        if target == 0:
            # Sin neumonía
            dst = no_neumonia_dir / f"{pid}.dcm"
            shutil.copy2(src_dcm, dst)
            stats["No_neumonia"] += 1
            continue

        if target == 1:
            # Con neumonía -> clasificar por ViewPosition
            try:
                ds = pydicom.dcmread(src_dcm, stop_before_pixels=False)
                view_pos = getattr(ds, "ViewPosition", None)
                if view_pos is None:
                    # Algunos DICOMs usan otros campos
                    view_pos = ds.get((0x0018, 0x5101), None)
                    if view_pos is not None:
                        view_pos = view_pos.value
                if view_pos:
                    view_pos_str = str(view_pos).strip().upper()
                else:
                    view_pos_str = "UNKNOWN"
            except Exception as e:
                print(f"Error leyendo {pid}.dcm: {e}")
                view_pos_str = "UNKNOWN"

            if view_pos_str == "AP":
                dst = ap_dir / f"{pid}.dcm"
                shutil.copy2(src_dcm, dst)
                stats["Neumonia_AP"] += 1
            elif view_pos_str == "PA":
                dst = pa_dir / f"{pid}.dcm"
                shutil.copy2(src_dcm, dst)
                stats["Neumonia_PA"] += 1
            else:
                # Si no se identifica, guardar en Neumonia/ pero con sufijo para revisar
                unknown_view.append((pid, view_pos_str))
                dst = neumonia_dir / f"{pid}_{view_pos_str}.dcm"
                shutil.copy2(src_dcm, dst)
                stats["Neumonia_UNKNOWN"] += 1
            continue

    print("\n=== RESUMEN ===")
    for k in sorted(stats.keys()):
        print(f"{k}: {stats[k]}")

    if missing:
        print(f"\n[AVISO] Archivos .dcm no encontrados: {len(missing)} (ej: {missing[:5]})")
    if unknown_view:
        print(f"\n[AVISO] ViewPosition no identificado para {len(unknown_view)} casos con neumonía (guardados directamente en Neumonia/ con sufijo):")
        for pid, vp in unknown_view[:10]:
            print(f"  {pid} -> {vp}")
        if len(unknown_view) > 10:
            print(f"  ... y {len(unknown_view)-10} más")


if __name__ == "__main__":
    main()
