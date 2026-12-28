from pathlib import Path
import subprocess,sys
P=Path(__file__).resolve().parent
if __name__=='__main__':
 needed=['mix.m4a','lift.npz','pipeline_C3.npz']
 needed += [f'source/{k}.npz' for k in ('M1','M2','C1','C2','C3','C4')]
 needed += [f'scene/{k}.mp4' for k in ('hero','orbit','C1','C2','C3','C4','M2')]
 needed += [f'replay/{k}.mp4' for k in ('M1','C1','C2','C3','C4')]
 missing=[s for s in needed if not (P/s).is_file()]
 if missing:sys.exit('Local media required (see research/demo/README.md)\n'+'\n'.join(missing))
 subprocess.run([sys.executable,'-B','film.py','render',*sys.argv[1:]],cwd=P,check=True)
 (P/'cutlist.txt').write_text(chr(10).join("file 'cut%d.mp4'"%i for i in range(8))+chr(10),encoding='ascii')
 subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y','-f','concat','-safe','0','-i','cutlist.txt','-i','mix.m4a','-map','0:v','-map','1:a','-c','copy','-t','82.5','-movflags','+faststart','TossScope_Demo_White.mp4'],cwd=P,check=True)
