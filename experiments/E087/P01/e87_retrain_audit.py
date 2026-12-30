"""Separate post-capture failures from local action substitutions and global vetoes."""
from collections import Counter, defaultdict
import csv
import json
from tempfile import TemporaryDirectory
from pathlib import Path
import sys

_CRUISE = Path(__file__).resolve().parents[3] / "code" / "legacy_runs"
sys.path.insert(0, str(_CRUISE))

from e87_follow_report import BASE, OLD, ROOT, atomic, measure, read, report


def main():
    original=read(OLD/'manifest.json')
    keys=original['keys']
    # Reproduce the frozen screening report using the new reporting path.
    with TemporaryDirectory() as tmp:
        rows={}
        for a in ('B2','intercept'):
            folder=BASE/'episodes' if a=='B2' else OLD/'episodes'/a
            protocol='B2-disc-0.30-v2' if a=='B2' else 'P0-screen-v1'
            rows[a]=[measure(folder/k,a,k,protocol,original['models'][k[:3]]) for k in keys]
        report(Path(tmp),'核对',rows,[('intercept','B2')],'初筛配对',120)
        old=read(OLD/'summary.json')
        new=read(Path(tmp)/'summary.json')
        for a,r in new['arms'].items():
            for field in ('cycles','p_vetoes','p_clean_double','static_veto','vehicle_veto','pct','double'):
                check={'vehicle_veto':'car_veto','double':'doubles'}.get(field,field)
                assert r[field]==old['arms'][a][check]
    with (BASE/'pairs.csv').open() as f:
        pairs=list(csv.DictReader(f))
    assert len(pairs)==len({(r['case'],r['seed']) for r in pairs})==600
    counts=defaultdict(Counter)
    for r in pairs:
        key=r['seed']+'_'+r['case']
        row=measure(BASE/'episodes'/key,'B2',key,'B2-disc-0.30-v2',original['models'][r['seed']])
        assert row['double']==int(r['new_double']) and row['p_vetoes']==int(r['pursuer_vetoes'])
        groups=['all','win' if row['double'] else 'miss']
        if int(r['old_double']) and not row['double']:
            groups.append('lost')
        for group in groups:
            counts[group].update(n=1,decisions=row['cycles']*2,no_veto=1-row['p_veto_case'],
                                 **{k:row[k] for k in ('double','first','early_miss','p_vetoes','direct',
                                                      'stop','static_veto','vehicle_veto','alternative')})
    for c in counts.values():
        c['direct_pct']=100*c['direct']/c['decisions']
    atomic(ROOT/'retrain_audit.json',json.dumps(counts,indent=2))
    print(json.dumps(counts,indent=2))


if __name__=='__main__':
    main()
