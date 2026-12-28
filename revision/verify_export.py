"""Read the exported H.264 frames and check analogue positions on screen."""
import numpy as np,cv2,sys,importlib
from pathlib import Path
from textures import cases
B=Path(__file__).resolve().parent
import hero_v2 as h
from style import step,flow
def dotchecks():
 marks={}
 for name in cases:
  if name=='M1':
   s=h; index=0
  else:
   sys.argv=['series_v2.py',name]
   if 'series_v2' in sys.modules:s=importlib.reload(sys.modules['series_v2'])
   else:import series_v2 as s
  c=s.C
  key=list(cases).index(name)
  for fi in (range(975,1500) if name=='M1' else range(1350+150*key+45,1350+150*(key+1))):
   if name=='M1':
    sec=(fi-975)/30
    P,D=s.camera(sec);u=min(1.,max(0,(sec-2.)/3.50)); 
    if sec<2.:continue
    f=flow(sec,13.,13.91)
    x=960-371*f;y=540+23*f;w=1920-742*f;w0=1920;h0=1080
   else:
    t=(fi-1350-150*key)/30
    sec=min(3.2,t-1.)
    P,D=s.camera(sec);u=min(1.,max(0,(sec-.25)/1.90))
    w0=1260;h0=900;x,y=592,563;w=1112+38*flow(t,1.53,4.95)
   clock=c['release_step']+u*(c['apex_step']-c['release_step'])
   height=w*h0/w0
   def screen(points):
    return (P(points)+.5)*[round(w)/w0,round(height)/h0]+[round(x-w/2)-.5,round(y-height/2)-.5]
   probe=s.BC.points['centres']
   moving=np.array([np.interp(clock,c['path_step'],e) for e in c['path'].T])
   for i in range(s.BC.n):
    if c['step_ids'][i]>clock+1e-7:continue
    loc=screen(probe[i]);tip=screen(moving)
    # Include the near-apex exposures, even when they touch the moving ring.
    marks.setdefault(fi,[]).append((name,i,loc))
 return marks
def main():
 marks=dotchecks()
 v=cv2.VideoCapture(str(B/'TossScope_v1.1.mp4'))
 assert v.get(5)==30 and v.get(7)==2475
 shots=[]; errors=[];fails=[];done=set()
 ts=[32.55,35.48,37.27,39.59,41.96,43.97,47.67,52.81,54.58,57.9,63.12,68.25,73.7,76.7,81.63]
 ts=[round(k*30) for k in ts]
 n=0
 while 1:
  ok,frame=v.read()
  if not ok:break
  if n in ts:shots.append(cv2.resize(frame,(394,222),interpolation=cv2.INTER_AREA))
  if n in marks:
   for name,i,loc in marks[n]:
    x,y=np.rint(loc).astype(int)
    b,g,r=frame[y-7:y+8,x-7:x+8].astype('int16').transpose(2,0,1)
    mask=((r-g)>46)&((g-b)>8)&(r>120)
    if not mask.any():fails.append((n,name,i));continue
    yy,xx=np.nonzero(mask)
    distance=np.linalg.norm(loc-[np.mean(xx)-7+x,np.mean(yy)-7+y])
    errors.append(distance)
    done.add((name,i))
  n+=1
 print(n,len(done),len(errors),'marker observations, centroid median and 95% (px)',np.percentile(errors,[50,95]).round(3),'hidden',len(fails),fails[:8])
 assert len(done)==29 and n==2475
 cv2.imwrite(str(B/'verification.jpg'),np.vstack([np.hstack(shots[j:j+3])for j in range(0,len(shots),3)]),[cv2.IMWRITE_JPEG_QUALITY,93])
if __name__=='__main__':main()
