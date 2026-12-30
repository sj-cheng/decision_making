"""Persistent tmux driver with a common 92-core queue and explicit dependencies."""
import os
import fcntl
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from multiprocessing import get_context
from pathlib import Path

import torch
import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

import e68_belief as experiment


def execute(task):
    phase,arg=task
    torch.set_num_threads(1)
    if phase=="archive":experiment.archive(arg)
    elif phase=="collect":experiment.collect(arg)
    elif phase=="train":experiment.train(arg)
    elif phase=="eval":experiment.evaluation(arg)
    elif phase=="prediction":experiment.prediction_report()
    elif phase=="audit":experiment.data_audit()
    elif phase=="report":experiment.report()
    return phase, str(arg.get("case")) if isinstance(arg,dict) else str(arg)


def main():
    experiment.OUT.mkdir(parents=True, exist_ok=True)
    lock = (experiment.OUT/"driver.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    experiment.initialize()
    cases=experiment.read(experiment.OUT/"cases.json")
    sources=experiment.TRAIN+experiment.VALID
    tasks=[("collect",c) for c in sources]
    tasks += [("archive",c) for c in sources]
    tasks += [("eval",(arm,c)) for c in cases for arm in ("geometry","memory_cv")]
    workers=min(92,len(os.sched_getaffinity(0)))
    complete=Counter()
    errors=[]
    scheduled=set()
    attempts=Counter()
    with ProcessPoolExecutor(workers,mp_context=get_context("spawn")) as pool:
        futures={pool.submit(execute,t):t for t in tasks}
        def add(task):
            futures[pool.submit(execute,task)]=task
        while futures:
            done,_=wait(futures,timeout=20,return_when=FIRST_COMPLETED)
            for future in done:
                task=futures.pop(future)
                try:
                    result=future.result()
                    complete[result[0]]+=1
                    if task[0]=="train":
                        for c in cases:add(("eval",(task[1],c)))
                        if task[1]=="forecast":add(("prediction",None))
                except Exception:
                    detail=dict(task=str(task),traceback=traceback.format_exc())
                    errors.append(detail)
                    print(detail["task"],detail["traceback"],flush=True)
                    key=repr(task)
                    if attempts[key]<1:
                        attempts[key]+=1
                        add(task)
                    else:
                        experiment.save(experiment.OUT/"failed.json",errors)
            if complete["collect"]==len(sources) and complete["archive"]==len(sources):
                if "audit" not in scheduled:
                    add(("audit",None));scheduled.add("audit")
            if complete["audit"] == 1:
                for kind in ("student_fixed","student_full","forecast"):
                    if kind not in scheduled:
                        add(("train",kind));scheduled.add(kind)
            experiment.save(experiment.OUT/"status.json",dict(completed=dict(complete),pending=len(futures),
                scheduled=sorted(scheduled),workers=workers,errors=errors,last_update=time.time()))
    if complete["eval"]==len(cases)*len(experiment.ARMS):
        experiment.report()
        experiment.save(experiment.OUT/"complete.json",dict(completed=dict(complete),errors=errors))
    else:
        raise RuntimeError(f"Incomplete E68: {dict(complete)}")


if __name__=="__main__":
    main()
