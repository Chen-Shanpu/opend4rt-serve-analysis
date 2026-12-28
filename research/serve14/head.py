import sys
sys.path.insert(0,".")
from encode4 import *
def open4(t):
 import cal_part as cc
 if t<95/30:
  im=page()
  paste(im,rgb(round(t*30))[114:450,282:954],(0,60,1920,1020))
  return im
 def transition(i,j,va,vb,ca,cb,s):
  view=mix(va,vb,s)
  l,top,r,b=np.rint(mix(ca,cb,s)).astype(int)
  sc=(r-l)/view[2]
  u=sm(s,.18,.83)
  trans=np.array([[sc,0,sc*(.5-view[0])-.5],[0,sc,sc*(.5-view[1])-.5],[0,0,1.]])
  def cv(k):
   m=trans@mix(cc.from0[i],cc.from0[j],s)@cc.to0[k]
   return cv2.warpAffine(rgb(k),m[:2],(r-l,b-top),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
  res=page()
  res.paste(Image.fromarray(cv2.addWeighted(cv(i),1-u,cv(j),u,0)),(l,top))
  return res
 if t<4.1:
  s=sm(t,95/30,4.10)
  out=transition(94,17,[282,114,672],cc.START_VIEW,[0,60,1920,1020],cc.BOX,s)
  return Image.blend(out,cc.draw(0),sm(t,3.80,4.1))
 if t<=12.1:return cc.draw(t-4.1)
 if t<13.:
  s=sm(t,12.1,13.)
  out=transition(93,17,cc.END_VIEW,[282,114,672],cc.BOX,[0,60,1920,1020],s)
  return Image.blend(cc.draw(8),out,sm(t,12.1,12.4))

encode("d4/head",open4,13)
