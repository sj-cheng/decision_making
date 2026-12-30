"""Run in decision_making/code/e56 or directly from parallel4/analysis in the project environment. Read-only recheck."""
import sys, io, contextlib, json
from pathlib import Path
import multiprocessing as mp
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[6]/'code/e56'))
from e87_body_replay import load_run
def verify(f):
    with contextlib.redirect_stdout(io.StringIO()):
        s=load_run(f.parent)['summary']
    return (str(f.relative_to(out.parent)), s['cycles'], s['min_centre_distance'],s['min_static_gap'])
if __name__=='__main__':
    files=sorted(out.parent.glob('eval/*/*/*/run.json'))
    assert len(files)==1940
    with mp.get_context('fork').Pool(14) as pool:
        rows=list(pool.imap(verify,files,chunksize=4))
    print(json.dumps(dict(games=len(rows),cycles=sum(v[1] for v in rows),min_centre_m=min(v[2] for v in rows),min_static_gap_m=min(v[3] for v in rows),checked=[v[0] for v in rows])))
