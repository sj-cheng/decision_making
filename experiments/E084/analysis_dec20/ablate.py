import os,sys,subprocess,struct
import numpy as np
from pathlib import Path
exec((Path(__file__).parent/'check_prefix.py').read_text().split('jobs={')[0])
def run(row):
 r,modules=row
 sub=subprocess.Popen([sys.executable,'-u','-c',"""
import numpy as np,sys
for line in sys.stdin:
 a=np.frombuffer(bytes.fromhex(line),dtype=np.float64)
 print(np.argsort(a).astype('int64').tobytes().hex(),flush=True)
"""],stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=dict(os.environ,NPY_DISABLE_CPU_FEATURES='AVX512F,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL,AVX512_SPR'))
 class Proxy:
  def __init__(self):self.changed=0
  def __getattr__(self,name):return getattr(np,name)
  def argsort(self,v,*a,**kw):
   orig=np.argsort(v,*a,**kw)
   if v.dtype!=np.float64 or v.ndim!=1 or kw or a:return orig
   sub.stdin.write(v.tobytes().hex().encode()+b'\n');sub.stdin.flush()
   alt=np.frombuffer(bytes.fromhex(sub.stdout.readline().decode()),dtype='int64')
   assert np.array_equal(v[orig],v[alt])
   self.changed+=int(not np.array_equal(orig,alt))
   return alt
 p=Proxy()
 import solvers.e50_lidar_map as lm
 lm.np=p
 try:return probe(jobs[r]),p.changed
 finally:sub.terminate();sub.wait()
jobs={j[0]:j for j in schedule()}
with ProcessPoolExecutor(4) as pool:
 for f in as_completed([pool.submit(run,(r,1)) for r in [402,164,130,819]]):print(f.result(),flush=True)
