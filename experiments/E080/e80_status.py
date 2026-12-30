"""Quick status without initializing CUDA or importing the simulator."""
from pathlib import Path
import sys
import collections
sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from experiment_paths import output as experiment_output

root = experiment_output("E080")
def count(pattern):return sum(1 for _ in root.glob(pattern))
for label,pattern,total in [('A','results/A*/*.json',1200),('probes','probes/*/*.json',1000),
                            ('D-off','results/off_*/*.json',600)]:
    print(label,count(pattern),'/',total)
for name,n in [('B',18),('C',15),('D',21)]:
    print(name,'models',count(name+'/*_77?.json'),'/',n,'ready',(root/name/'ready.json').exists())
print('D trained policy tests',count('results/*_77?/*.json')-count('results/off_*/*.json'),'/ 4200')
print('ABCD audited',(root/'ABCD.json').exists())
# Count durable outputs, not just tasks submitted by the last process after a restart.
titan=(root/'titan.node').exists()
print('E files on', 'Titan' if titan else 'leader (includes received batches)')
rounds=collections.Counter(int(p.parent.name.split('_')[-1]) for p in (root/'E/samples').glob('*/*.npz'))
for k,n in sorted(rounds.items()):
    total=288 if k==1 else 1008 if k<=6 else 288 if titan else 864
    print(f'round{k}',n,'/',total)
tests=collections.Counter(int(p.parent.name.split('_')[0][1:]) for p in (root/'E/results').glob('*/*.json'))
for i,n in sorted(tests.items()):print(f'E{i} tests',n,'/ 600')
print('E complete',(root/'E/complete.json').exists())
for path in sorted((root/'logs').glob('*.log')):
    if 'Traceback' in path.read_text():print('check',path)
