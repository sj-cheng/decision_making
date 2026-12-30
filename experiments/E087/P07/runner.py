"""Entry point for the frozen P07 replay checks and evaluation queues."""
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from episode import HOST, ROOT, CASES, CHECKS, preflight, replay, simulate, write


def check():
    starts=[k for k in CASES if k.endswith('_s00')]
    assert len(starts)==12
    jobs=[(name,case) for case in starts for name in CHECKS]
    path=ROOT/'meta'/f'{HOST}-checks.json'
    print(time.ctime(),'replaying',len(jobs),'prior controls')
    results={m:{} for m in CHECKS}
    with ProcessPoolExecutor(56 if HOST=='titan' else 38,mp_context=mp.get_context('fork')) as pool:
        tasks={pool.submit(replay,job): job for job in jobs}
        for f in as_completed(tasks):
            name,case=tasks[f]
            result=f.result()
            results[name][case]=result['ok']
            if not result['ok']:
                print('different',name,case,result['max_abs'])
            write(path,dict(completed=sum(map(len,results.values())),total=len(tasks),results=results,
                            passed=[n for n,grp in results.items() if len(grp)==12 and all(grp.values())]))
    print(time.ctime(),'checks finished')


if __name__=='__main__':
    preflight()
    print(time.ctime(),HOST,'preflight passed, warming up')
    simulate(CHECKS['V2'],next(iter(CASES.values())),2)
    if sys.argv[1]=='check':
        check()
    elif sys.argv[1]=='eval':
        import evaluate
        evaluate.run()
    else:
        raise ValueError(sys.argv[1:])
