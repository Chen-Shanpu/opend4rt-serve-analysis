import sys
sys.path.insert(0,'.')
from encode4 import encode
from common4 import *
import render4 as gl
from cal.camera4b import project
from scipy.ndimage import distance_transform_edt,map_coordinates
from scipy.interpolate import PchipInterpolator
import json
A=np.asarray
def color(c,a):return tuple(np.rint(mix(WHITE,c,max(0,min(1,a)))).astype(int).tolist())
def text(im,p,txt,a=1,size=31,c=INK,anc='mm',b=False):
 if a>.001:label(im,p,txt,size,color(c,a),anc,b)
def heading(im,txt,a):text(im,(960,76),txt,a,39,INK,'mm',True)
def window(t,a,b,r=.45):return sm(t,a,a+r)*(1-sm(t,b-r,b))
def layer(im,func,a):
 if a<=.001:return
 if a>=.999:func(im);return
 res=im.copy();func(res);im.paste(Image.blend(im,res,a))
def stroke(im,p,c=BLUE,w=5,dash=0):
 line(im,p,WHITE,w+5,dash);line(im,p,c,w,dash)
def ring(im,p,r=19):
 dot(im,p,r+2,None,INK,7);dot(im,p,r,None,WHITE,3)
def point(im,p,open=False,r=8):
 dot(im,p,r+2,WHITE)
 dot(im,p,r,WHITE if open else INK,INK,3)
def createcam(seq):
 p=A(seq)
 interp=PchipInterpolator(p[:,0],p[:,1:],axis=0)
 def get(t):
  a=interp(np.clip(t,p[0,0],p[-1,0]))
  return gl.Cam(*a[:3],a[3:6],*a[6:])
 return get
def preview(fn,ts,name):
 a=[]
 for t in ts:
  im=fn(t).resize((568,320),Image.Resampling.LANCZOS)
  a.append(np.array(im))
 while len(a)%3:a.append(a[-1])
 Image.fromarray(np.vstack([np.hstack(a[j:j+3]) for j in range(0,len(a),3)])).save(name+'.jpg',quality=95)

