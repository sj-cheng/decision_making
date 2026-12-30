"""File counts only. Run on either server from repo root."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

from e80_peer import OUT
from experiment_paths import output as experiment_output

d = experiment_output("E082")
for g in ('FHI' if (OUT/'titan.node').is_file() else 'ABCDEFHIJKL'):
    k={'I':'H','K':'J'}.get(g,g)
    if g=='A':print('attempt labels',len(list((d/'attempts').glob('*/*.npz'))),'/300')
    if g=='L':print('PPO samples',len(list((d/'L/rollouts').glob('*/*.npz'))),'/432')
    if not (d/k).exists() and g in 'FHI':continue
    counts=[len(list((d/g/'results'/f'{g}_{s}').glob('*.json'))) for s in range(771,774)]
    print(g,'trained' if (d/k/'trained.json').exists() else 'pending',counts,'/600','done' if (d/g/'done.json').exists() else '')
