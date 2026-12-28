"""Rebuild scores, both pages and all fitted clouds locally using saved queries."""
import subprocess,sys,os
from pathlib import Path
D=Path(__file__).resolve().parent
def run(*args):
    print(' '.join(args),flush=True)
    subprocess.run([sys.executable,'-B',*args],cwd=D,check=True)
if __name__=='__main__':
    run('run.py')
    for folder,k in [('domestic','605498321'),('macao','M01')]:
        run('probe.py',folder,k)
    run('motion.py')
    run('depth_profile.py')
    for name in ('contact_layer','export_clouds','reprojection','review','viewer'):
        run(name+'.py')
    run('-m','unittest','-q','test_hand4','test_geometry','test_evidence','test_validation')
