"""Read the E79 output tree without importing torch or starting a simulation."""
import json
from pathlib import Path
import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from experiment_paths import output as experiment_output

root = experiment_output("E079")
for path in sorted((root/'status').glob('*.json')):
    print(path.stem,json.loads(path.read_text()))
for phase in ['archive','expanded']:
    print(phase,'models',len(list((root/phase/'models').glob('*.json'))),'/30')
for split in ['train','valid']:
    print(split,'menus',len(list((root/split/'menus').glob('*.npz'))),
          'additional continuations',len(list((root/split/'branches').glob('*/*.json'))))
for path in sorted((root/'results').glob('*')):
    print(path.name,len(list(path.glob('*.json'))),'/200')
for path in sorted((root/'logs').glob('*.log')):
    if 'Traceback' in path.read_text():
        print('Check log',path)
