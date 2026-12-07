import pydicom
import os
from pathlib import Path

base = Path('E:/Tesis/data/processed/Final_preprocessed/step_1')
total = 0
bad = 0
bad_files = []
for root, dirs, files in os.walk(base):
    for f in files:
        if f.lower().endswith('.dcm'):
            total += 1
            try:
                ds = pydicom.dcmread(os.path.join(root, f), stop_before_pixels=True)
                ps = getattr(ds, 'PhotometricInterpretation', None)
                if ps != 'MONOCHROME2':
                    bad += 1
                    if len(bad_files) < 5:
                        bad_files.append((os.path.join(root, f), ps))
            except Exception as e:
                bad += 1
                if len(bad_files) < 5:
                    bad_files.append((os.path.join(root, f), f'ERR:{e}'))
            if total % 5000 == 0:
                print(f'checked {total}...', flush=True)
print(f'TOTAL={total} BAD={bad}')
for b in bad_files:
    print(b)
