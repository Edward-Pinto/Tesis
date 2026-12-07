"""Ejecuta las 5 técnicas en orden. Uso: python run_all.py [--overwrite]"""
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
for script in sorted(here.glob("0*_*.py")):
    print(f"\n=== {script.name} ===")
    subprocess.run([sys.executable, str(script), *sys.argv[1:]], check=True)
