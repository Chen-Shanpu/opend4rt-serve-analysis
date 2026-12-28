from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys,subprocess
def process(args):
 r=subprocess.run([sys.executable,'-B',*args],cwd=Path(__file__).resolve().parent,stdout=subprocess.DEVNULL)
 if r.returncode:raise RuntimeError(args)
 print('Rendered',*args,flush=True)
if __name__=='__main__':
 with ThreadPoolExecutor(3) as pool:
  list(pool.map(process,[['hero_v2.py','--render'],['hero_v2.py','--orbit'],*([['series_v2.py',k,'--render'] for k in ['C1','C2','C3','C4','M2']])]))
