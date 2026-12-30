"""Read the E79 output tree without importing torch or starting a simulation."""
import json
from pathlib import Path

root=Path(__file__).resolve().parents[2]/'current/E系列实验输出/e56_1000_cruise/e79/learned_hmcts32'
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
