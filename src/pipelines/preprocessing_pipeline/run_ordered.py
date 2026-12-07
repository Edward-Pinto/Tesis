"""Ejecuta en orden los pipelines según solicitud:
1. prepare_adapted.py -> stage_2 (desde stage_1)
2. techniques_adapted.py -> stage_3 (desde stage_2)
3. pairs_adapted.py -> stage_4 (pares CSVs desde stage_2)
4. barycenter_adapted.py -> stage_5 + reportes stage_6 (desde stage_3+stage_4)
5. evaluate_adapted.py -> resumen en stage_6

Cada resultado se guarda en results/preprocessing_pipeline/stage_{#} según orden.
"""
import argparse, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

def step(script, *extra):
    cmd = [sys.executable, str(HERE/script), *extra]
    print("\n>>", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=HERE)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    ow = ["--overwrite"] if args.overwrite else []

    # 1: DICOM (stage1) -> PNG (stage2)
    step("prepare_adapted.py", *ow)
    # 2: PNG (stage2) -> técnicas (stage3)
    step("techniques_adapted.py", *ow)
    # 3: PNG (stage2) -> pares CSV (stage4)
    step("pairs_adapted.py")
    # 4: técnicas (stage3)+pares (stage4) -> sintéticas (stage5) + reportes (stage6)
    step("barycenter_adapted.py", *ow)
    # 5: reportes (stage6) -> resumen (stage6)
    step("evaluate_adapted.py")

if __name__ == "__main__":
    main()
