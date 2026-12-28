"""Vector analyses and photo overlays for TossScope, no generated imagery."""
from pathlib import Path
import json,sys,zipfile,io
import numpy as np
from PIL import Image
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator
from scope import V,D,OUT,P,read,point,at,orbit,f
F=D.parent/'paper'/'figures'
B,O,G,K,T='#165885','#b45721','#556774','#112a3b','#027972'
cols=[B,O,T,'#6a4885','#537888','#7c523c']
mpl.rcParams.update({'font.family':['Arial','DejaVu Sans'],'font.size':8.5,'axes.labelpad':2.2,
'axes.linewidth':.6,'axes.edgecolor':G,'text.color':K,'axes.labelcolor':K,'xtick.color':G,'ytick.color':G,
'xtick.major.width':.65,'ytick.major.width':.65,'xtick.major.size':2.3,'ytick.major.size':2.3,'xtick.major.pad':2.0,
'ytick.major.pad':2,'axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1.45,'legend.frameon':False,
'pdf.fonttype':42,'pdf.compression':9})
def plot(w=7,h=2.1):return plt.figure(figsize=(w,h))
def save(fig,name):
    fig.savefig(F/(name+'.pdf'),dpi=360,metadata={'Creator':'TossScope','CreationDate':None})
    plt.close(fig)
def txt(fig,x,y,t,c=K,sz=8.6,b=False,ha='center',**kw):
    fig.text(x,y,t,ha=ha,va='center',fontsize=sz,weight='bold' if b else 'normal',color=c,**kw)
def title(f,x,y,t):txt(f,x,y,t,sz=9.5,b=True,ha='left')
def grid(a):
    a.grid(axis='y',lw=.55,color='#dce3e6');a.set_axisbelow(True)
def line(ax,x,y,c,ls='-',mk='o'):
    return ax.plot(x,y,ls,color=c,marker=mk,ms=3.5,mfc='white',mec=c,markeredgewidth=1.1)[0]
BASE=json.loads((P/'projections.json').read_text())['base']
ids=list(BASE)[:6]
sols=[point(r) for r in read(P/'grid.csv') if float(r['dt'])==0]
def sol(k,dv=0):
    return next(s for s in sols if s['case']==k and abs(s['dv']-dv)<1e-7)
def photo(k,fr):
    with zipfile.ZipFile(V/'native_crops.zip') as z:
        cid=BASE[k]['id'];meta=json.loads(z.read('meta.json'))[cid]
        img=Image.open(io.BytesIO(z.read('%s/%02d.png'%(cid,meta['frames'].index(fr))))).convert('RGB')
        return img,np.array(meta['xywh'][:2])
def gallery():
    f=plot(7,1.97)
    title(f,.004,.945,'(a) Ball centers and fitted flight in the reference view')
    txt(f,.98,.945,'●  Centers',O,8.25,True,'right');txt(f,.852,.945,'━  Fit',B,8.25,True,'right')
    title(f,.004,.408,'(b) Source weights by target exposure')
    txt(f,.987,.408,'Off-diagonal mass',G,8.35,False,'right')
    cmap=LinearSegmentedColormap.from_list('source',['#edf4f5','#9dd3c7','#087c76','#072c43'])
    for j,k in enumerate(ids):
        b=BASE[k];ix=np.argmin(np.array(b['uv_obs'])[:,1]);frame=b['frames'][ix];img,o=photo(k,frame)
        left=.0027+j*.1664
        a=f.add_axes([left,.481,.162,.39]);a.imshow(img,interpolation='bilinear',aspect='auto')
        a.set_xlim(-.5,img.width-.5);a.set_ylim(img.height-.5,-.5);a.axis('off')
        r=sol(k)
        xyz=orbit(r,np.linspace(0,r['apex_step']-r['tau0'],50))[0]
        uv=np.array(b['uv'])-o
        a.plot(*uv.T,c='white',lw=1.65)
        a.plot(*uv.T,c=B,lw=.85)
        a.scatter(*(np.array(b['uv_obs'])-o).T,s=6,color=O,lw=.52,edgecolor='white',zorder=4)
        a.text(.05,.085,k+'  F'+str(frame),transform=a.transAxes,color='white',fontsize=8,weight='bold',path_effects=[pe.withStroke(linewidth=1.4,foreground='#283735')])
        w=np.load(V/'tracks'/(b['id']+'.npz'))['src_weights']
        assert np.allclose(w.sum(0),1.)
        a=f.add_axes([left,.028,.091,.324]);a.imshow(w,cmap=cmap,vmin=0,vmax=.75,interpolation='nearest');a.axis('off')
        txt(f,left+.128,.258,str(len(w))+' pts',G,7.6)
        txt(f,left+.128,.125,'%.1f%%'%(100*(1-np.trace(w)/len(w))),T,8.3,True)
    save(f,'gallery')
def phases():
    f=plot(7,2.52)
    table=read(OUT/'surface.csv')
    cmap=LinearSegmentedColormap.from_list('contrast',['#164c78','#619ac3','#b5d7e7','#f9f9f6','#f9d8b4','#dc905b','#a4481c'])
    norm=Normalize(21,39)
    X=[.061,.218,.375,.532,.689,.846]
    for i,k in enumerate(ids):
        data=[r for r in table if r['case']==k and abs(float(r['dv']))<=.3]
        v=np.unique([float(r['dv'])for r in data]);ta=np.unique([float(r['dt'])for r in data])
        z=np.array([float(r['theta']) for r in data]).reshape(len(v),-1)
        assert len(ta)==101 and z.shape==(25,101)
        a=f.add_axes([X[i],.262,.13,.562])
        u=(ta-ta[0])/(ta[-1]-ta[0])
        a.imshow(z.T,origin='lower',extent=[-.3125,.3125,-.005,1.005],cmap=cmap,norm=norm,aspect='auto',interpolation='bilinear')
        y=(0-ta[0])/(ta[-1]-ta[0])
        a.axvline(0,c=G,ls=':',lw=.88);a.axhline(y,c=G,ls=':',lw=.88)
        if z.min()<30:
            a.contour(v,u,z.T,levels=[30.],colors=[K],linewidths=1.6)
        a.plot(0,y,marker='o',ms=4.6,mfc='white',mew=1.15,mec=K,clip_on=False)
        a.set(xlim=(-.3,.3),ylim=(0,1),xticks=[-.3,0,.3],xticklabels=['−.3','0','.3'],yticks=[0,1],yticklabels=['Early','Late'] if not i else [])
        a.tick_params(axis='both',labelsize=7.8)
        for s in a.spines.values():s.set_visible(True);s.set_linewidth(.45)
        txt(f,X[i]+.065,.93,k+'   %.2f°'%BASE[k]['theta0'],K,9.2,True)
        txt(f,X[i]+.065,.129,'%.2f° – %.2f°'%(z.min(),z.max()),G,7.85)
    txt(f,.511,.039,'Longitudinal velocity offset (m/s)',K,8.7)
    save(f,'phase')
def mechanics():
    f=plot(3.35,1.76)
    r=sol('C4')
    b=BASE['C4']
    a=f.add_axes([.124,.226,.356,.538]);c=f.add_axes([.635,.226,.346,.538])
    title(f,.008,.932,'(a) Same orbit');title(f,.56,.932,'(b) Onset shift')
    ta=np.array([b['lower'],b['tau0'],b['upper']])-b['tau0']
    tt=np.linspace(ta[0],r['apex_step']-r['tau0'],80)
    x=orbit(r,tt)[0]
    q=orbit(r,ta)[0]
    def coord(m):return np.c_[np.linalg.norm(m[:,:2]-x[0,:2],axis=1),m[:,2]-x[0,2]]*100
    apex=coord(x)[-1]
    a.plot(*coord(x).T,color=K,lw=1.65)
    for i,col in enumerate([B,G,O]):
        p=coord(q)[i]
        a.plot(*np.stack((p,apex)).T,c=col,ls=['-','--','-'][i],lw=1.05)
        a.scatter(*p,s=13,c=col,zorder=4)
    a.plot(*apex,'o',color=K,ms=3)
    a.set_aspect('equal');a.set(xlabel='Run (cm)',ylabel='Rise (cm)',xticks=[0,10,20],yticks=[0,15,30])
    u=np.linspace(ta[0],ta[-1],60);d=u/r['hz']*1000;theta=at(r,u)
    c.axhline(30,c=G,ls='--',lw=.7)
    c.fill_between(d,30,theta,where=theta<=30,color='#daebf5',interpolate=True)
    c.fill_between(d,30,theta,where=theta>=30,color='#f8e2ce',interpolate=True)
    c.plot(d,theta,c=K)
    for i,col in enumerate([B,G,O]):c.plot(1000*ta[i]/r['hz'],at(r,ta[i])[0],'o',color=col,ms=3.6)
    c.set(xticks=[-15,0,15],yticks=[30,32,34],ylim=(29.,34.3),ylabel='Angle (°)',xlabel='Time (ms)')
    grid(c);save(f,'onset')
def ablation():
    f=plot(3.35,1.66)
    cases=read(D/'ablation/paired.csv')
    t=np.array([[float(r['oof_abs']) for r in cases if r['method']==m]for m in ['mono_edge','no_depth','single','patch','full']])
    c=LinearSegmentedColormap.from_list('choice',['#f4f8fb','#b8d6e6','#3b84ac','#12547b'])
    a=f.add_axes([.271,.052,.722,.694])
    a.imshow(t,aspect='auto',vmin=0,vmax=1.65,cmap=c)
    a.set(xticks=range(6),xticklabels=ids,yticks=range(5),yticklabels=['Ray + hand','No range','Center','Patch','Multi-frame'])
    a.tick_params(length=0,labelsize=7.8)
    a.xaxis.tick_top()
    for sp in a.spines.values():sp.set_visible(False)
    for i in range(5):
        for j in range(6):
            a.text(j,i,'%.2f'%t[i,j],ha='center',va='center',color='white' if t[i,j]>1.04 else K,fontsize=8.2,weight='bold'if i==4 else 'normal')
    a.vlines(np.arange(.5,5.5),-.5,4.5,color='white',lw=1);a.hlines(np.arange(.5,4.5),-.5,5.5,color='white',lw=1)
    txt(f,.56,.931,'Held-match absolute error (°)',K,9.2,True)
    save(f,'ablation')
if __name__=='__main__':gallery();phases();mechanics();ablation()
