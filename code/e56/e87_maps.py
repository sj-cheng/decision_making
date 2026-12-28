from e86_data import OUT as E86,PREV,cases,e,verify,Path,IS_TITAN
import hashlib
ROOT=E86.parents[1]/'e87'/E86.name
def development():
    verify()
    hashes={c['map_hash'] for split in ('train','valid','test') for c in cases(split)}
    hashes.update(c['map_hash'] for c in e.read(E86.parents[1]/'e84'/E86.name/'extra/cases.json'))
    for n in (10000,20000,50000):
        p=PREV/str(n)/'extra/cases.json'
        if p.exists():hashes.update(c['map_hash'] for c in e.read(p))
    if IS_TITAN:assert len(hashes)==5025,len(hashes)
    folder=ROOT/'development'
    if not (folder/'cases.json').is_file():
        assert not IS_TITAN
        e.b.cases(folder,870101,20,'e87dev',hashes,starts_per_layout=10)
    cs=e.read(folder/'cases.json')
    fresh={c['map_hash'] for c in cs}
    assert len(fresh)==20 and not hashes&fresh and len(cs)==len({c['case'] for c in cs})==200
    h=hashlib.sha256()
    for c in cs:
        p=folder/'worlds'/(c['case']+'.json')
        c['path']=str(p)
        assert e.b.map_key(e.read(p)['map'])==c['map_hash']
        h.update(p.read_bytes())
    h.update((folder/'cases.json').read_bytes())
    print('development',len(cs),'excluded',len(hashes),'digest',h.hexdigest())
    return cs
if __name__=='__main__':development()
