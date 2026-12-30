"""Descriptive comparison of close approaches after the first catch. Traces only."""
from audit import *
def one(r):
    folder=p/'eval'/r['group']/r['arm']/r['case']
    s=load(folder/'run.json')['summary']
    target=1-s['events'][0]['evader']
    start=(int(float(r['first_s']))+1)*100
    end=round(float(r['double_s'])*100)
    with np.load(folder/'motion.npz') as z:pos=z['history'][start:end+1,:,0]
    row={k:r[k] for k in ['arm','seed','case','double','first_s','double_s','veto','eveto','reserve','visible']}
    row.update(near='',entry='',other_at_entry='',second_in4='',flag='')
    if not len(pos):
        row['flag']='already_done'
        return row
    d=np.linalg.norm(pos[:,2:]-pos[:,target,None],axis=-1)
    row['near']=round(float(d.min()),5)
    almost=np.flatnonzero(d.min(axis=1)<=2.)
    if not len(almost):
        row['flag']='outside2'
        return row
    i=almost[0]
    row.update(entry=(start+i)/100,other_at_entry=round(float(d[i].max()),5),second_in4=int(d[i].max()<=4.))
    row['flag']='by60' if row['entry']<=60 else 'late'
    return row
if __name__=='__main__':
    with open(out/'episodes.csv') as f:
        jobs=[r for r in csv.DictReader(f) if r['panel']=='holdout' and r['arm'] in ('V2','V2fix','F2') and r['first']=='1']
    with get_context('fork').Pool(8) as pool:results=pool.map(one,jobs,chunksize=8)
    save('pursuit.csv',results)
    for a in ('V2','V2fix','F2'):
        r=[x for x in results if x['arm']==a]
        print(a,Counter((x['double'],x['flag']) for x in r))
        for k in ('0','1'):
            z=[x for x in r if x['double']==k and x['flag']=='by60']
            print(k,len(z),sum(x['second_in4'] for x in z),np.median([x['other_at_entry'] for x in z]),sum(x['veto']=='0' for x in z))
