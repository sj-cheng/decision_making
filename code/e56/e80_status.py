"""Quick status without initializing CUDA or importing the simulator."""
from pathlib import Path
import json
root=Path(__file__).resolve().parents[2]/'current/E系列实验输出/e56_1000_cruise/e80/learned_hmcts32'
def count(pattern):return sum(1 for _ in root.glob(pattern))
for label,pattern,total in [('A','results/A*/*.json',1200),('probes','probes/*/*.json',1000),
                            ('D-off','results/off_*/*.json',600)]:
    print(label,count(pattern),'/',total)
for name,n in [('B',18),('C',15),('D',21)]:
    print(name,'models',count(name+'/*_77?.json'),'/',n,'ready',(root/name/'ready.json').exists())
print('D trained policy tests',count('results/*_77?/*.json')-count('results/off_*/*.json'),'/ 4200')
print('ABCD audited',(root/'ABCD.json').exists())
for path in sorted((root/'E/status').glob('*.json')):print(path.stem,json.loads(path.read_text()))
for path in sorted((root/'logs').glob('*.log')):
    if 'Traceback' in path.read_text():print('check',path)
