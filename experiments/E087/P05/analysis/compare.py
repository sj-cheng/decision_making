"""Matched wins and exploratory intervals. Resample maps, not games or training replicas."""
import ctypes,sys
if sys.platform=="linux": ctypes.CDLL(None).prctl(41,1,0,0,0)
from audit import out,p,p4,save,load,Counter,defaultdict,csv,np
def table(path):
    with path.open() as s:return list(csv.DictReader(s))
rows=table(out/'episodes.csv')
def count(rr,k):return sum(int(x[k]) for x in rr)
def values(rr,k):return np.array([float(x[k]) for x in rr])
def mean(rr,k):return round(float(values(rr,k).mean()),4)
def group(rr,s):
    result=defaultdict(list)
    for x in rr:result[x[s]].append(x)
    return result
test=group([r for r in rows if r['panel']=='holdout'],'arm')
dev=group([r for r in rows if r['panel']=='development'],'arm')
for r in table(p4/'analysis/episodes.csv'):
    if r['group'] not in ('value','dev'):continue
    r.update(seed='771',panel='development',eveto=r['evader_veto'],any_p=r['veto_games'],under5=r['under_5cm'],under1=r['under_1cm'],
        single_s=str(float(r['double_s'])-float(r['first_s'])),at50=int(float(r['double_s'])<=50 and r['double']=='1'))
    dev[r['arm']].append(r)
for r in rows+[x for rr in dev.values() for x in rr]:
    r['all_veto']=int(r['veto'])+int(r['eveto'])
    r['no_fallback']=int(int(r['clean']) and int(r['reserve'])==0)
    for mm in (10,15,20,30,50):
        if 'p_gap' in r:
            r[f'clean_{mm}mm']=int(int(r['clean']) and float(r['p_gap'])>=mm/1000)
def summary(rr):
    counts='games first double clean all_clean no_fallback veto eveto any_p any_e cycles at50 under1 under5 reserve policy search avoid decisions diff_f2 diff_path hit_static hit_team hit_enemy'.split()
    result={k:count(rr,k) for k in counts}
    result.update({k:mean(rr,k) for k in ('first_s','double_s','single_s')})
    for k in ('veto','eveto','all_veto'):result[k+'_per100']=round(100*count(rr,k)/count(rr,'cycles'),5)
    for k in ('p_gap','p_static','p_team','p_enemy'):
        result['median_'+k+'_cm']=round(float(np.median(values(rr,k)))*100,4)
    return result
save('totals.csv',[dict(arm=a,**summary(rr)) for a,rr in test.items()])
save('by_seed.csv',[dict(arm=a,seed=k,**summary(gr)) for a,rr in test.items() for k,gr in group(rr,'seed').items()])
save('by_map.csv',[dict(arm=a,layout=k,**summary(gr)) for a,rr in test.items() for k,gr in group(rr,'layout').items()])
save('dev.csv',[dict(arm=a,**{k:count(rr,k) for k in ('games','first','double','clean','all_clean','veto','eveto','cycles','under5')},
                double_s=mean(rr,'double_s')) for a,rr in dev.items()])
def key(r):return (r['map_hash'],r['case'],r['case_seed'],r['seed'])
def matched(dataset,a,b):
    seeds={r['seed'] for r in dataset[a]} & {r['seed'] for r in dataset[b]}
    x,y=[sorted((r for r in dataset[z] if r['seed'] in seeds),key=key) for z in (a,b)]
    assert list(map(key,x))==list(map(key,y)) and len(x)==len(set(map(key,x)))
    return x,y
boot={n:np.random.default_rng(875555+n).multinomial(n,np.full(n,1/n),size=100000).astype(float) for n in (12,20)}
def compare(panel,dataset,a,b):
    x,y=matched(dataset,a,b)
    layers=group(x,'map_hash')
    n=len(layers)
    assert all(len(gr)==len(x)//n for gr in layers.values())
    if panel=='holdout' and (a,b)==('V2','F2'):assert all(i['menu']==j['menu'] and i['menu'] for i,j in zip(x,y))
    for k in ('first','double','clean','all_clean','no_fallback','any_p','at50','first_s','double_s','single_s','veto_per100','eveto_per100','all_veto_per100','under5','under1') + (tuple(f'clean_{mm}mm' for mm in (10,15,20,30,50)) if panel=='holdout' else ()):
        rate=k.endswith('_per100')
        binary=not rate and not k.endswith('_s')
        def bymap(rr,key):return values(rr,key).reshape(n,-1).sum(1)
        def calc(rr):
            num=bymap(rr,k.replace('_per100',''))*(1 if k.endswith('_s') else 100)
            den=bymap(rr,'cycles' if rate else 'games')
            return num.sum()/den.sum(), num/den,(boot[n]@num)/(boot[n]@den)
        A,Am,As=calc(x)
        B,Bm,Bs=calc(y)
        lo,hi=np.quantile(As-Bs,[.025,.975])
        delta=Am-Bm
        won=lost=''
        if binary:
            diff=values(x,k)-values(y,k)
            won,lost=int((diff>0).sum()),int((diff<0).sum())
        yield dict(panel=panel,a=a,b=b,pairs=len(x),metric=k,A=round(A,4),B=round(B,4),delta=round(A-B,4),
            lo95=round(lo,4),hi95=round(hi,4),maps_higher=int((delta>1e-9).sum()),maps_lower=int((delta< -1e-9).sum()),only_A=won,only_B=lost)
queries=[('V2',a) for a in ('F2','V2fix','B2-common','A5F','safe05','V1')]+[('B2-common','A5F'),('V2fix','F2'),('V2fix','safe05'),('A5F','A5L3'),('F2','B2-common')]
devpairs=[('V2',a) for a in ('V1','V2fix','V2mask','V2shuffle','F2')]+[('V1','V1mask'),('V1','V1shuffle'),('F2fix','F2'),('V2fix','F2fix')]
save('paired.csv',[row for panel,data,qq in [('holdout',test,queries),('dev',dev,devpairs)] for a,b in qq for row in compare(panel,data,a,b)])
curves=[]
for a,rr in test.items():
    for t in range(81):
        met=(values(rr,'double_s')<=t)*values(rr,'double')
        curves.append(dict(method=a,second=t,games=len(rr),double=int(met.sum()),clean=int(met@values(rr,'clean')),all_clean=int(met@values(rr,'all_clean'))))
save('curves.csv',curves)
for a,rr in test.items():
    singles=[x for x in rr if x['first']=='1' and x['double']=='0']
    bins=Counter(count(group_rr,'double') for group_rr in group(rr,'case').values())
    ok=[x for x in singles if int(x['exposure'])>=10]
    print(a,'double by start',bins,'single',len(singles),'first before 50',sum(float(r['first_s'])<=50 for r in singles),
       '>=10s to search',len(ok),'closest>2',sum(float(r['nearest'])>2 for r in ok),'never seen',sum(int(r['visible'])==0 for r in ok),'last10blind',count(ok,'tail_blind'))
for a in ('V2','F2','V2fix'):
    for b in ('F2','V2fix'):
        if a==b:continue
        x,y=matched(test,a,b)
        print(a,b,'same 1st menu',sum(i['menu']==j['menu'] for i,j in zip(x,y)))
print('total games, cycles, min all',len(rows),count(rows,'cycles'),min(values(rows,'all_min')))
