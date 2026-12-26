"""Run frozen drivers in disposable directories, keeping original records read-only."""
import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import sys

here = Path(__file__).resolve().parent
work = here/'work'
python = sys.executable
records = here/'records'

def call(script, *args):
    subprocess.run([python, '-u', script, *args], check=True)

def prepare(root):
    dest = root/'repro325/full325'
    lb = dest/'lb50'
    lb.mkdir(parents=True, exist_ok=True)
    for item in (here/'inputs').iterdir():
        if item.suffix == '.xlsx':
            shutil.copy(item, root)
        elif item.is_dir():
            shutil.copytree(item, dest/item.name, dirs_exist_ok=True)
        else:
            shutil.copy(item, dest)
    for q in (records/'lb50').glob('*.queue'):
        shutil.copy(q, lb)
    return dest

def stage(dest):
    code = here.parent/'code'
    if not list((code/'cpp/build').glob('bindings*.so')):
        raise SystemExit('First run bash sgpd325/build.sh')
    shutil.copytree(code, dest/'code', dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__','current','.git','*.log','*.pt'))
    for name in ['full.py','lb.py','generate.py','smoke.py']:
        src = (here/name).read_text()
        # The original model_dir override already points at the frozen l58 files.
        (dest/name).write_text(src.replace("repo='/data2/sjc/decision_making'", "repo=str(D)"))

def report(dest, frozen):
    lb = dest/'lb50'
    if frozen:
        for sub in ('','lb50'):
            for host in ('local.csv','titan.csv'):
                shutil.copy(records/sub/host, dest/sub/host)
    base = dest/'pre_lb50'
    base.mkdir(exist_ok=True)
    shutil.copy(here/'report/audit.py', dest)
    shutil.copy(here/"report"/"paired.py", dest)
    for script in ['checklb.py','combine.py','export.py']:
        shutil.copy(here/'report'/script, lb)
    call(dest/'paired.py')
    with (base/'episodes.csv').open('w',newline='') as f:
        for host in ('local','titan'):
            with (dest/(host+'.csv')).open() as g:
                reader = csv.DictReader(g)
                if host == 'local':
                    writer = csv.DictWriter(f, fieldnames=reader.fieldnames+['host'])
                    writer.writeheader()
                for row in reader:
                    writer.writerow(dict(row, host=host))
    call(lb/'export.py')
    if frozen:
        for artifact, name in [(dest/'paired.md','paired.md'), (base/'summary.csv','nonlb.csv'), (lb/'lbsummary.csv','lb.csv')]:
            if artifact.read_bytes() != (here/'results'/name).read_bytes():
                raise ValueError(name)
        import openpyxl
        for name in ('summary.csv','episodes.csv'):
            if (lb/name).read_bytes() != (here/'results'/name).read_bytes():
                raise ValueError(name)
        def values(folder):
            book = openpyxl.load_workbook(next(folder.glob('*.xlsx')))
            return {s.title:list(s.values) for s in book}
        if values(lb) != values(here/'results'):
            raise ValueError('Excel cells differ')
        print('Verified 40,000 games, summary and workbook')
    print(lb)

if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Do not use python -O: simulations include assertions')
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['verify','report','smoke','init','full','lb','generate','train-init'])
    parser.add_argument('host', nargs='?', choices=['local','titan'])
    parser.add_argument('workers', nargs='?', type=int, default=1)
    args = parser.parse_args()
    if args.mode in ('full','lb') and (not args.host or args.workers < 1):
        parser.error('specify host and positive worker count')
    if args.mode in ('full','lb'):
        path = work/'rerun/repro325/full325'/(args.mode+'.py')
        if not path.exists():
            parser.error('run init once before launching workers')
        call(path,args.host,str(args.workers))
    elif args.mode in ('verify','report'):
        report(prepare(work/('archive' if args.mode=='verify' else 'rerun')),args.mode=='verify')
    else:
        dest = prepare(work/('rerun' if args.mode=='init' else args.mode))
        stage(dest)
        if args.mode=='smoke':
            call(dest/'smoke.py', records)
        elif args.mode=='generate':
            call(dest/'generate.py')
            for name in ('maps.json','starts.npy'):
                if (dest/name).read_bytes() != (here/'inputs'/name).read_bytes():
                    raise ValueError(name)
            print('250 maps and 1000 starts match')
        elif args.mode=='train-init':
            training = dest/'training'
            training.mkdir(exist_ok=True)
            for path in (here/'training').glob('*.py'):
                shutil.copy(path,training)
            print(training)
