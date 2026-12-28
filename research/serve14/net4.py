"""OpenD4RT probe film. Local t in [0,19], same F17 view at either end."""
import sys
from pathlib import Path
from functools import lru_cache
import numpy as np
import cv2
from PIL import Image
D4=Path(__file__).resolve().parent
if str(D4.parent) not in sys.path:sys.path.insert(0,str(D4.parent))
from common4 import page,label,mt,sm,mix,rgb,paste,line,dot,INK,BLUE,SL,LIGHT,WHITE
from take import plane,screen,tile
from scipy.interpolate import PchipInterpolator

A=np.asarray
FRAME=17
CROP=A([282,114,954,450])
BOX=A([0,60,1920,1020])
HEAD=0
BLOCKS=(2,10,20,30,40)
DARK=(16,40,64)
ICE=(230,241,247)

def on(t,a,b,f=.40):
    return sm(t,a,a+f)*(1-sm(t,b-f,b))

def tint(c,a):
    return tuple(np.rint(mix(WHITE,c,a)).astype(int).tolist())

def note(im,x,y,s,a,sz=29,c=INK,b=False):
    if a>.003:label(im,(x,y),s,sz,tint(c,a),'mm',b)

def eq(im,x,y,s,a,sz=36,c=INK):
    if a>.003:mt(im,(x,y),s,sz,tint(c,a),'mm')

def layer(im,a,render):
    if a<=.003:return
    if a>.997:
        render(im)
        return
    copy=im.copy()
    render(copy)
    im.paste(Image.blend(im,copy,float(a)))

def arrow(im,x1,x2,y,a,sz=12):
    if a<.003:return
    c=tint(BLUE,a)
    line(im,[(x1,y),(x2,y)],c,3)
    line(im,[(x2-sz,y-sz*.55),(x2,y),(x2-sz,y+sz*.55)],c,3)

def ring(im,p,r=16):
    dot(im,p,r+2,None,DARK,7)
    dot(im,p,r,None,WHITE,3)

def outline(im,q):
    pts=np.vstack([q,q[0]])
    line(im,pts,DARK,6)
    line(im,pts,WHITE,3)

def ruler(im,x1,x2,y,n,j,a):
    if a<.003:return
    line(im,[(x1,y),(x2,y)],tint(LIGHT,a),2)
    for i,x in enumerate(np.linspace(x1,x2,n)):
        dot(im,(x,y),7 if j==i else 4,tint(BLUE if i<=j else LIGHT,a))

def slab(im,pix,x,y,w,h,a,tilt=0,shadow=.20):
    if a<=.003:return
    if abs(tilt)<.2:
        paste(im,pix,[x-w/2,y-h/2,x+w/2,y+h/2],a)
    else:
        tile(im,pix,plane([x,y],w,h,tilt),a,shadow)

@lru_cache(None)
def source(frame):
    x,y,r,b=CROP
    return np.ascontiguousarray(rgb(int(frame))[y:b,x:r])

@lru_cache(None)
def inputs():
    with np.load(D4/'motion_e.npz',allow_pickle=False) as f:
        inp={k:f[k] for k in f.files}
    ids=inp['frame_ids']
    if not np.array_equal(inp['crop_xyxy'],CROP):
        raise ValueError('Unexpected source rectangle')
    assert len(ids)==32 and ids[14]==FRAME
    return inp

@lru_cache(None)
def probe():
    with np.load(D4/'model/e_probe.npz',allow_pickle=False) as f:
        z={k:f[k] for k in f.files}
    inp=inputs()
    idx=int(z['index'])
    assert idx==14 and int(z['ref'])==idx and int(z['frame_id'])==FRAME
    assert np.allclose(z['uv'],inp['quv'][int(z['qi'])])
    assert np.allclose(z['pixel'],inp['uv'][int(z['qi'])])
    w=z['cross_attention']
    assert np.allclose(w.sum(-1),1,atol=3.e-5)
    assert w.shape==(8,16,4097) and z['Q'].shape==(8,16,80)
    assert np.max(z['max_error'])<.002
    assert np.isfinite(z['xyz_3d']).all()
    start=idx//2*256
    z['slice']=w[:,HEAD,start:start+256].reshape(8,16,16)
    values=np.einsum('ld,lijd->lij',z['Q'][:,HEAD],z['K'])/np.sqrt(z['Q'].shape[-1])
    assert np.max(np.abs(values.reshape(8,256)-z['scores'][:,HEAD,start:start+256]))<.002
    # Check actual decoder bilinear sampling against normalized full-clip RGB.
    uv=z['uv']*255
    offsets=np.arange(-4,5)
    u,v=np.meshgrid(uv[0]+offsets,uv[1]+offsets)
    left,top=u.astype(int),v.astype(int)
    dx,dy=u-left,v-top
    frame=inp['video_rgb'][idx].astype('f')/255
    sample=sum(frame[top+j,left+i]*(np.abs(1-i-dx)*np.abs(1-j-dy))[...,None]
               for i in range(2) for j in range(2))
    patch=z['patch_input'].reshape(3,9,9).transpose(1,2,0)
    assert np.max(abs(sample-patch))<.0002
    z['patch']=np.uint8(np.clip(np.rint(patch*255),0,255))
    return z

def scale(x):
    colors=A([DARK,(37,75,107),(74,119,153),(134,173,198),(188,211,224),ICE])
    return np.uint8(np.stack([np.interp(x,np.linspace(0,1,len(colors)),ch)
                               for ch in colors.T],-1))

def first_pc(tensor):
    # Each color is one token's projection on the first principal component
    # of the L2-normalized slice. Resolve eigenvector sign deterministically.
    feat=tensor.reshape(256,-1).astype('f')
    feat/=np.maximum(1.e-8,np.linalg.norm(feat,axis=1,keepdims=True))
    feat-=feat.mean(0)
    _,vec=np.linalg.eigh(feat@feat.T)
    pc=vec[:,-1]
    if pc[np.argmax(abs(pc))]<0:pc=-pc
    lo,hi=np.percentile(pc,[1.5,98.5])
    return scale(((pc-lo)/(hi-lo+1.e-9)).reshape(16,16))

def enlarge(a):
    return cv2.resize(a,(a.shape[1]*32,a.shape[0]*32),interpolation=cv2.INTER_NEAREST)

@lru_cache(None)
def tensor(name,l=0):
    x=probe()[name]
    if name.startswith('block'):return enlarge(first_pc(x))
    if name in ('K','V'):return enlarge(first_pc(x[l]))
    if name=='patch':return enlarge(x)
    if name in ('Q','weighted'):x=x[l,HEAD].reshape(8,10)
    elif name=='token':x=x[l].reshape(16,80)
    else:x=x.reshape(16,80)
    med=np.median(x)
    img=scale(.5+.49*np.tanh((x-med)/max(1.e-7,np.std(x))))
    return cv2.resize(img,(x.shape[1]*12,x.shape[0]*12),interpolation=cv2.INTER_NEAREST)

@lru_cache(None)
def heat(l):
    w=probe()['slice'][l]
    # Fixed log transfer across layers so small absolute weights stay faint.
    level=np.clip((np.log10(np.maximum(w,1.e-10))+8)/7,0,1)
    a=cv2.resize(level,(1024,512),interpolation=cv2.INTER_NEAREST)
    image=cv2.resize(source(FRAME),(1024,512),interpolation=cv2.INTER_CUBIC)
    overlay=scale(a)
    strength=(.39+.36*a)[...,None]
    return np.uint8(image*(1-strength)+overlay*strength)

@lru_cache(None)
def path(keys):
    return PchipInterpolator([item[0] for item in keys],[item[1:] for item in keys],axis=0)

def ease(t,*keys):
    return path(keys)(np.clip(t,keys[0][0],keys[-1][0]))

def view(t):
    x,y,w,tilt=ease(t,(0.,960,540,1920,0),(.40,960,540,1920,0),
                   (2.06,415,548,715,-19),(4.36,418,541,714,-14),
                   (5.93,421,515,732,0),(9.06,421,515,732,0),
                   (10.99,1377,516,978,0),(17.48,1377,516,978,0),
                   (18.59,960,540,1920,0),(19,960,540,1920,0))
    return x,y,w,tilt

def encode(im,t,x,y,width,tilt):
    f=on(t,.97,5.36,.99)
    if f>.003:
        ids=inputs()['frame_ids']
        for layer_id,idx in reversed(list(enumerate([11,8,5,2],start=1))):
            d=f*layer_id
            tile(im,source(ids[idx]),
                 plane([x+34*d,y-28*d],width-14*d,(width-14*d)/2,tilt),
                 f,.10)
    show=on(t,1.09,5.38,.53)
    note(im,960,76,'OpenD4RT    时空编码',show,39,INK,True)
    note(im,464,850,'单机位输入    32 帧',show*sm(t,1.60,2.04),31)
    note(im,464,909,'每帧缩放至 256 × 256 像素',show*sm(t,1.60,2.04),27,SL)
    if t<1.38:return
    phase=np.clip((t-2.08)/.55,0,4)
    n=min(4,int(phase))
    k=sm(phase,n+.70,n+1)
    for j in range(4,-1,-1):
        amp=sm(t,1.38+.105*j,2.22+.07*j)*(1-sm(t,4.56+.03*j,5.40))
        if amp<.003:continue
        cx,cy=mix([859,475],[1397+39*j,545-22*j],amp)
        size=mix(159,512-18*j,amp)
        name='block%02d'%BLOCKS[j]
        pix=tensor(name)
        if j==0:
            one=tensor('block%02d'%BLOCKS[n])
            two=tensor('block%02d'%BLOCKS[min(4,n+1)])
            pix=cv2.addWeighted(one,1-k,two,k,0)
        slab(im,pix,cx,cy,size,size,amp,18*amp,.27)
    a=on(t,2.02,4.97,.43)
    arrow(im,965,1094,516,a)
    eq(im,1029,453,r'E_\phi',a,43)
    note(im,1469,875,f'编码器第 {BLOCKS[min(4,n+(k>.5))]} 层',a,31)
    note(im,1469,938,'第 8 个时间片的第一主成分',a,27,SL)


def query(im,t,q):
    z=probe()
    a=on(t,5.30,9.47,.50)
    note(im,960,76,'由球心构造查询',a,39,INK,True)
    note(im,421,789,'原片第 17 帧',a,31)
    pos=screen([(z['pixel']+.5-CROP[:2])/(CROP[2:]-CROP[:2])],q)[0]
    xy=(z['uv']*255+.5)/256
    uv=xy+A([[-1,-1],[1,-1],[1,1],[-1,1]])*4.5/256
    small=screen(uv,q)
    move=sm(t,5.54,6.81)
    big=mix(small,plane([1013,475],272,272),move)
    def reveal(tmp):
        if move>.002:
            for u,v in ((1,0),(2,3)):
                line(tmp,[small[u],big[v]],WHITE,5)
                line(tmp,[small[u],big[v]],SL,2)
            tile(tmp,tensor('patch'),big,1,.12)
            outline(tmp,big)
        outline(tmp,small)
        ring(tmp,pos,20)
    layer(im,on(t,5.21,9.44,.43),reveal)
    s=on(t,6.28,9.34,.43)
    note(im,1013,268,'9 × 9 像素图块',s,29)
    eq(im,1013,703,r'(u,v)=(%.4f,\,%.4f)'%tuple(z['uv']),s,30)
    note(im,1555,174,'查询嵌入',s,31)
    cols=[('patch_proj',r'I_{9\times 9}'),('uv_proj','(u,v)'),('t_src_embed','t_s=14'),
          ('t_tgt_embed','t_t=14'),('t_cam_embed','t_c=14')]
    for j,(name,tex) in enumerate(cols):
        h=261+j*98
        b=on(t,6.41+.16*j,9.33,.36)
        eq(im,1340,h,tex,b,32)
        slab(im,tensor(name),1631,h,355,64,b)
    note(im,1549,745,'源帧、目标帧和参考帧均为第 17 帧',on(t,7.15,9.33,.37),26,SL)
    b=on(t,7.45,9.20,.38)
    note(im,421,855,'输入序列从 0 开始编号',b,26,SL)
    eq(im,1009,892,r'\mathrm{LN}(e_I+e_{uv}+e_s+e_t+e_c)\ \to',b,33,SL)
    arrow(im,1198,1245,473,on(t,6.62,9.26,.40),11)

def handoff(im,t):
    s=on(t,7.55,10.94,.39)
    if s<.001:return
    x,y,w,h=ease(t,(7.55,1590,893,414,83),(9.04,1590,893,414,83),
                 (9.70,1079,923,414,83),(10.21,413,874,344,94),
                 (10.81,151,418,184,168),(10.95,151,418,184,168))
    slab(im,tensor('out_norm'),x,y,w,h,s)
    pos=sm(t,9.35,10.51)
    eq(im,x-(w/2+52)*(1-sm(pos,.45,1)),y-(h/2+41)*sm(pos,0,.53),r'q_0',s,38)

def mass_text(value):
    if value<1.e-6:return '< 0.0001%'
    return (f'{100*value:.4f}%' if value<.001 else f'{100*value:.2f}%')

def decoder(im,t,q):
    z=probe()
    heading=on(t,9.82,16.50,.48)
    note(im,960,76,'交叉注意力',heading,39,INK,True)
    # Each stop replays one of the eight measured decoder cross-attention layers.
    # Brief cross-dissolves between successive grids are display transitions only.
    ix=np.clip((t-10.92)/.65,0,7)
    j=min(int(ix),7)
    blend=sm(ix,j+.79,j+1)
    nxt=min(j+1,7)
    active=nxt if blend>.5 else j
    strength=on(t,10.78,16.47,.47)
    if strength>.001:
        note(im,413,175,f'解码器第 {active+1} 层',strength,31)
        ruler(im,169,657,236,8,active,strength)
        for i,(key,x) in enumerate([('Q',151),('K',413),('V',675)]):
            n=on(t,10.76+i*.105,16.47,.42)
            eq(im,x,302,key,n,38)
            f=tensor(key,j)
            if blend>0:f=cv2.addWeighted(f,1-blend,tensor(key,nxt),blend,0)
            slab(im,f,x,438,191,169 if key=='Q' else 191,n,-6,.10)
        eq(im,414,646,r'A=\mathrm{softmax}\!\left(\frac{QK^\mathsf{T}}{\sqrt{80}}\right),\qquad h=AV',strength,42)
        note(im,413,796,'当前时间片的注意力权重总和',strength,29,SL)
        note(im,413,882,mass_text(float(z['slice'][active].sum())),strength,48,INK)
        arrow(im,796,857,505,strength)
        note(im,1377,187,'第 8 个时间片    第 1 个注意力头',strength,30)
        note(im,1377,847,'方框标出最高权重网格，圆圈标出球心',strength,28,SL)
        img=heat(j)
        if blend>0:img=cv2.addWeighted(img,1-blend,heat(nxt),blend,0)
        rect=(*q[0],*q[2])
        paste(im,img,rect,strength)
        y,x=np.unravel_index(np.argmax(z['slice'][active]),(16,16))
        grid=screen(A([[x,y],[x+1,y],[x+1,y+1],[x,y+1]])/16,q)
        layer(im,strength*(1-4*blend*(1-blend)),lambda tmp:outline(tmp,grid))
    pos=screen([(z['pixel']+.5-CROP[:2])/(CROP[2:]-CROP[:2])],q)[0]
    layer(im,on(t,10.80,18.34,.47),lambda tmp:ring(tmp,pos,15))
    # Read the query-specific prediction in the network camera frame.
    s=on(t,16.47,17.70,.27)
    if s>.002:
        p=z['xyz_3d'].reshape(3)
        note(im,402,385,'球心的三维查询结果',s,33,INK,True)
        eq(im,402,511,r'\mathbf{p}=(%.3f,\, %.3f,\, %.3f)'%tuple(p),s,36)
        note(im,402,628,'第 17 帧相机坐标系    模型单位',s,26,SL)
        arrow(im,690,776,511,s)

def draw(t):
    im=page()
    if t<=.40 or t>=18.59:
        paste(im,source(FRAME),BOX)
        return im
    x,y,w,tilt=view(t)
    if t<5.40:encode(im,t,x,y,w,tilt)
    q=plane([x,y],w,w*.5,tilt)
    slab(im,source(FRAME),x,y,w,w*.5,1,tilt,.20)
    if 5.2<t<9.5:query(im,t,q)
    if 7.55<t<10.96:handoff(im,t)
    if 9.72<t<18.34:decoder(im,t,q)
    return im
