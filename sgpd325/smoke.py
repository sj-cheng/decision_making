import csv
from pathlib import Path
import sys
import full, lb

records = Path(sys.argv[1])
for driver, file, methods in [
    (full, 'local.csv', [('SGPD','SO1000'), ('NTE+','SGPD'), ('Value','SGPD')]),
    (lb, 'lb50/local.csv', [('RM','LB')])
]:
    with (records/file).open() as f:
        rows = list(csv.DictReader(f))
    for pair in methods:
        ref = min((r for r in rows if (r['p'], r['e']) == pair), key=lambda r:int(r['steps']))
        out = dict(zip(driver.header, driver.run(('paper', *pair, int(ref['j'])))))
        diff = {k:(ref[k],v) for k,v in out.items() if k!='ms' and str(v)!=ref[k]}
        print(pair, ref['j'], 'steps', out['steps'], 'differences', diff)
        if diff:
            raise SystemExit('Replay differs from reference. Check compiler, CPU and Python versions.')
