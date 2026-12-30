"""Read one P6 snapshot without starting simulation, training or network activity."""
from pathlib import Path
import json,time

def status(root):
    def read(name):
        path=root/name
        return json.loads(path.read_bytes()) if path.is_file() else {}
    print('E87 第六批',time.strftime('%Y-%m-%d %H:%M:%S %Z'))
    for host,p in [('主机','value/main'),('TITAN','titan/value/titan')]:
        r=read(p+'.json')
        if not r:print(host,'等待状态');continue
        state='完成' if (root/(p+'.done.json')).is_file() else f"快照距今 {int(time.time()-r['time'])} 秒"
        print(f"{host}   {r['live']} 个采集任务，{r['states']} 个状态，{r['branches']} 条分支，"
              f"最近 CPU {100*r['busy']:.1f}%，失败 {len(r['failures'])}，重试 {r['retries']}，{state}")
    x=read('value/progress.json')
    if x:print('已汇总',x['states'],'/ 40000 个状态，分片',x['by_mode'])
    train=read('training.json')
    if train:
        p=train['published']
        print(f"训练   预览 {len(p['preview'])}/8，正式 {len(p['full'])}/24，当前批次 {train['active'] or '无'}")
    total=done=0
    for label,d in [('主评测','eval'),('外部开发','external/dev'),('修正对照','external/repair'),('外部测试','external/holdout')]:
        schedule=read(d+'/plan.json')
        progress=read(d+'/progress.json')
        n=sum(schedule.get('counts',{}).values())
        w=progress.get('completed',0)
        s='已复核完毕' if (root/d/'scores.json').exists() else ('已有记录' if progress else '已排队')
        print(f'{label}  {w} / {n} 局  {s}',end='')
        if d=='eval':print(f"  运行 {progress.get('live',0)}，重试 {progress.get('retries',0)}，失败 {len(progress.get('errors',[]))}",end='')
        print()
        done+=w;total+=n
    if total:print(f'新增评测总计 {done} / {total} 局（{100*done/total:.2f}%）')
    q=read('external/queue.json')
    if q.get('state')=='failed':print('外部队列异常',q)
if __name__=='__main__':
    root,=Path(__file__).resolve().parents[2].glob('current/E*/e56_1000*/e87/body_r030/parallel6')
    status(root)
