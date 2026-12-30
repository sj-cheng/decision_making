"""Trace descriptions at fixed elapsed times. Evaluation only, no policy changes."""
from audit import *
def extract(x):
    a,c,seed=x['arm'],x['case'],x['seed']
    loc=p/'eval'/x['group']/a/c
    r=load(loc/'run.json')
    with np.load(loc/'motion.npz') as z:pos=z['history'][::100,:,0]
    alive=np.ones((len(pos),2),bool)
    for e in r['summary']['events']:
        alive[int(np.ceil(e['time'])):,e['evader']]=False
    peers=np.linalg.norm(pos[:,2]-pos[:,3],axis=1)
    seen=np.zeros((len(pos),2,2),bool)
    reserve=np.zeros((len(pos),2),bool)
    for i,l in enumerate(r['logs']):
        for j in range(2):
            me=l['local'][f'P{j}']
            seen[i,j,me['camera']]=True
            reserve[i,j]=me['choice']=='reserve'
    steps=np.arange(len(pos))
    t1=float(x['first_s'])
    t2=float(x['double_s'])
    nearest=np.linalg.norm(pos[:,2:,None,:]-pos[:,None,:2,:],axis=-1).argmin(2)
    result=dict(arm=a,seed=seed,case=c,layout=x['layout'],p_min=float(x['p_team']),p_reserve=int(reserve.any()),first_s=t1,double_s=t2)
    for label,mask in [('open',(steps<10)&(steps<t1)),('before',steps<t1),('after',(steps>=t1)&(steps<t2))]:
        ct=mask.sum()
        view=seen[mask]&alive[mask,None,:]
        result[label+'_n']=int(ct)
        result[label+'_spacing']=round(float(peers[mask].sum()),5)
        result[label+'_same_nearest']=int((nearest[mask,0]==nearest[mask,1]).sum())
        result[label+'_both_targets']=int(view.any(1).all(1).sum())
        result[label+'_overlap']=int(view.all(1).any(1).sum())
        result[label+'_none']=int((~view.any(axis=(1,2))).sum())
    for k in [5,10]:
        result[f'gap{k}']=float(peers[k]) if k<len(peers) else ''
    return result
if __name__=='__main__':
    with open(out/'episodes.csv') as f:
        jobs=[x for x in csv.DictReader(f) if x['panel']=='holdout' and x['arm'] in ('V2','V2fix','F2')]
    with get_context('fork').Pool(9) as pool:rows=pool.map(extract,jobs,chunksize=6)
    save('spacing.csv',rows)
    for a in ('V2','V2fix','F2'):
        r=[x for x in rows if x['arm']==a]
        print(a, 'p_min<1m, <2m, reserve games',sum(x['p_min']<1 for x in r),sum(x['p_min']<2 for x in r),sum(x['p_reserve'] for x in r))
        for k in [5,10]:
            z=[x[f'gap{k}'] for x in r if x[f'gap{k}']!='']
            print(k,len(z),np.mean(z))
        for tag in ('open','before','after'):
            n=sum(x[tag+'_n'] for x in r)
            print(tag,n,{k:round(sum(x[tag+'_'+k] for x in r)/n,4) for k in ('spacing','same_nearest','both_targets','overlap','none')})
