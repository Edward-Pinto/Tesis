"""Ejecuta todo el flujo en orden (OPCIONAL).

Cada script es independiente y tambien se puede ejecutar por separado:
    python prepare.py | techniques.py | pairs.py | barycenter.py | evaluate.py

Uso: python run_all.py [--overwrite] [--skip-prepare]"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def step(script, *extra):
    cmd = [sys.executable, str(HERE / script), *extra]
    print("\n>>", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--skip-prepare", action="store_true", help="si base/ ya existe")
    args = ap.parse_args()
    ow = ["--overwrite"] if args.overwrite else []

    if not args.skip_prepare:
        step("prepare.py", *ow)
    step("techniques.py", *ow)
    step("pairs.py")
    step("barycenter.py", *ow)
    step("evaluate.py")


if __name__ == "__main__":
    main()
