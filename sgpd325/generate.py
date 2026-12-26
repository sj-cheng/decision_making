from full import np, env, D, json
def prepare():
 rng=np.random.default_rng(325)
 maps=[]
 for j in range(250):
  obs=[]
  for _ in range(rng.integers(2,7)):
   while True:
    c=rng.uniform(-8,8,2)
    if all(np.max(abs(c-x))>2.2 for x in obs):break
   obs.append(c)
  maps.append([np.stack([c-1,c+1],1).tolist() for c in obs])
 (D/'maps.json').write_text(json.dumps(maps))
 p=env('paper'); data=[]
 for i in range(200):
  for s in range(5):
   np.random.seed(1000+s+10000*i)
   p.obstacles=list(np.array(maps[(5*i+s)%250]))
   data.append(p.initialize())
 np.save(D/'starts.npy',np.stack(data))
prepare()
