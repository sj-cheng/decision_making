"""Local E81 progress from durable outputs; no torch import."""
import json
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

from e80_peer import OUT as E80
from experiment_paths import output as experiment_output

root = experiment_output("E081")
titan=(E80/'titan.node').exists()
for g in ('CFGH' if titan else 'ABCDEFGH'):
    folder=root/g
    if not folder.exists():continue
    choice=folder/'selected.json'
    state='training'
    if choice.exists():
        r=json.loads(choice.read_text())
        state=r['versions'][r['index']]
    if g=='B':
        state=f"rollouts={len(list(folder.glob('samples/*/*.npz')))}/1728, updates={len(list(folder.glob('updates/*.json')))}/36"
    tags=['E8' if g=='B' else g]
    count=[len(list((folder/'results'/f'{tags[0]}_{s}').glob('*.json'))) for s in (771,772,773)]
    print(g,state,'tests',count,'/ 3 x 200','done' if (folder/'done.json').exists() else '')
