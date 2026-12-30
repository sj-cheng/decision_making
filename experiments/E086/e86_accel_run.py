"""Resume via the existing E86 trainer, enabling acceleration only in this process tree."""
import os,sys,time
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

def main():
    assert os.getenv('E85_FAST_CPU')=='1'
    if sys.argv[1]=='last2':
        import e86_partial as ep
        from e86_accel import enable
        with enable('gpu'):
            print(time.ctime(),'E86 CUDA trajectory sampler',ep.torch.cuda.get_device_name())
            ep.run(int(sys.argv[2]),False)
    elif sys.argv[1]=='rl':
        import e86_rl as rl
        from e86_accel import enable
        import multiprocessing as mp
        assert mp.get_start_method()=='fork'
        with enable('cpu'),rl.ProcessPoolExecutor(len(os.sched_getaffinity(0))) as pool:
            print(time.ctime(),'E86 CPU trajectory bounds and camera geometry reuse')
            rl.run(pool,sys.argv[2:] or rl.ARMS)
    else:raise ValueError(sys.argv)
if __name__=='__main__':main()
