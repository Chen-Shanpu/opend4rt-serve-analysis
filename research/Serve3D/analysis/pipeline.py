"""Regenerate TossScope's overview with Python 3, NumPy, Pillow, ReportLab,
and Matplotlib (fonts and depth colors). All geometry and labels remain editable.
    python -B pipeline.py             # use the compact C3 evidence
    python -B pipeline.py --refresh   # resample the V5 archive and profile/grid.csv
The optional --refresh needs the original V5 folder and profile/grid.csv, profile/projections.json, scope/profiles.csv, and the three C3 frame images in assets/.
The official angle is not used for the fit or the diagram. The reference layout is normalized to the 504-point paper width.
"""
import argparse
import csv
import json
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image
from matplotlib.font_manager import FontProperties, findfont
from reportlab.lib.colors import HexColor, Color
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

DIR=Path(__file__).resolve().parent
ARCHIVE=DIR.parents[1]/"TTR_endline_v5"
ASSET=DIR/"pipeline_C3.npz"
OUTPUT=DIR.parent/"paper"/"figures"/"pipeline.pdf"
W,H=1080.,437.
PRINT_SCALE=504./W
CASE="602895134"
REF=184
PALM=179

def extract(v5):
    """Keep native crop pixels, model inputs and numbers. Do not re-render photos."""
    def read(p):
        return json.loads((v5/p).read_text(encoding="utf8"))
    z=np.load(v5/f"clouds/{CASE}.npz")
    r=np.load(v5/f"raw/{CASE}.npz")
    t=np.load(v5/f"tracks/{CASE}.npz")
    tr=read(f"tracks/{CASE}.json")
    frame_ids=r["frames"]
    f=np.where(frame_ids==REF)[0][0]
    n=np.where(frame_ids==PALM)[0][0]
    j=np.where(r["qi"]==f)[0][0]
    train=r["anchor"][:,5]==0
    assert train.sum()==112 and frame_ids[r["ref"]]==REF
    assert r["ball"].shape==(12,9,32,7) and r["hand"].shape==(7,2,5,7)
    np.testing.assert_array_equal(z["point_frames"],frame_ids[r["qi"]])
    with ZipFile(v5/"native_crops.zip") as src:
        meta=json.loads(src.read("meta.json"))[CASE]
        np.testing.assert_array_equal(frame_ids,meta["frames"])
        origin=np.array(meta["xywh"][:2])
        def photo(i):
            return np.array(Image.open(BytesIO(src.read(f"{CASE}/{i:02d}.png"))).convert("RGB"))
        rgb=photo(n)
        top=photo(f)
    def uv(key):
        b=r["crop"]
        return (r[key]*255+.5)*(b[2:]-b[:2])/256-.5+b[:2]-origin
    taps=uv("ball_norm")
    palm=uv("hand_norm")[list(r["hand_idx"]).index(n),1]
    np.testing.assert_allclose(taps[:,0]+origin,read(f"cases/{CASE}.json")["uv"],atol=1e-5)
    hand=tr["observed_release"]["contour"]
    assert hand["accepted"] and hand["source"]=="palm"
    fit=hand["fit"]
    assert abs(fit["step"]-z["raw_release_step"])<1e-6
    assert np.allclose(t["weights"].sum(1),t["src_weights"])
    np.testing.assert_allclose(t["src_weights"].sum(0),1.)
    s=(t["weights"]*t["registered_depth_m"]).sum((0,1))
    np.testing.assert_allclose(s+t["offset_front_m"],t["depth_m"])
    with (DIR/"profile/grid.csv").open(encoding="utf-8-sig") as file:
        rows=[dict(row,nid=i) for i,row in enumerate(csv.DictReader(file))
              if row["case"]=="C3" and float(row["dt"])==0.
              and abs(float(row["dv"]))<=.300001 and int(row["ok"])==1]
    rows=sorted(rows,key=lambda x:float(x["dv"]))
    prof=np.array([[float(row[k]) for k in ("dv","theta","dist_px","vy","tau","dcost")] for row in rows])
    assert len(prof)==25 and np.allclose(prof[:,0], np.arange(-12,13)/40)
    np.testing.assert_allclose(prof[:,4],z["release_step"])
    h=np.where(prof[:,0]==0.)[0][0]
    np.testing.assert_allclose(prof[h,1],z["angle"],atol=.00001)
    # Evaluate both endpoints along each fixed-time orbit.
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(v5))
    from toss import integrate
    def reanchor(row):
        start=float(row["tau"])
        span=read(f"cases/{CASE}.json")["contact_span"]
        lo=fit["step"]-.5*span
        hi=min(0.,fit["step"]+.5*span)
        rv=np.array([float(row["v"+ax]) for ax in "xyz"])
        begin=np.array([float(row["release_"+ax]) for ax in "xyz"])
        apex=np.array([float(row["apex_"+ax]) for ax in "xyz"])
        when=np.r_[[lo,start,hi], np.linspace(lo,float(row["apex_step"]),61)]
        positions=begin+integrate((when-start)/float(row["hz"]),rv,.13)[0]
        np.testing.assert_allclose(positions[-1],apex,atol=1.e-6)
        vec=apex-positions[:3]
        angles=np.degrees(np.arctan2(np.linalg.norm(vec[:,:2],axis=1),vec[:,2]))
        assert abs(angles[1]-float(row["theta"]))<1.e-4
        # Preserve the local section for reproducibility of the early overview.
        # Current panels use same-coordinate XYZ fitted curves.
        h=(float(row["apex_step"])-start)/float(row["hz"])
        orbit=integrate(np.linspace(0,2*h,101),rv,.13)[0]
        x=orbit[:,:2]@rv[:2]/np.linalg.norm(rv[:2])
        return positions,angles,np.c_[x,orbit[:,2]]
    witness=np.flatnonzero(np.isclose(prof[:,0],.20))[0]
    XYZ,intervals,orbits=map(np.asarray,zip(*(reanchor(row) for row in rows)))
    slide,theta=XYZ[witness],intervals[witness]
    assert theta[0]<30<theta[1]<theta[2]
    pr=json.loads((DIR/"profile/projections.json").read_text(encoding="utf8"))
    d_tabs=np.array([pr["uv_pred"][x["nid"]] for x in rows])
    u=np.asarray(pr["base"]["C3"]["uv"])
    np.testing.assert_allclose(np.sqrt(((d_tabs-u)**2).sum(2).mean(1)),prof[:,2],atol=1.e-6)
    with (DIR/"scope/profiles.csv").open(encoding="utf8") as source:
        archive={float(row["dv"]):[float(row[key]) for key in ("lo","at_ref","hi")]
                 for row in csv.DictReader(source) if row["case"]=="C3"}
    np.testing.assert_allclose(intervals,[archive[q] for q in prof[:,0]],atol=1.e-6)
    np.testing.assert_allclose([intervals.min(),intervals.max()],[17.07951797,36.392504],atol=1.e-6)
    assert prof[:,2].max()<=.30
    inputs=[]
    for ii in (179,184,189):
        im=Image.open(DIR/f"assets/C3_frame{ii}.png").convert("RGB")
        assert im.size==(1556,720)
        frame=np.array(im.crop(tuple(r["crop"])))
        assert frame.shape==(336,672,3)
        # Confirm that these are the same exposures as the archived native crops.
        if ii in (PALM,REF):
            xx,yy,b,height=meta["xywh"]
            np.testing.assert_array_equal(np.array(im)[yy:yy+height,xx:xx+b],rgb if ii==PALM else top)
        inputs.append(frame)
    cfg=read(f"cases/{CASE}.json")
    K,R,T=[np.array(cfg[s]) for s in ("K","R","T")]
    def project(xyz):
        y=(np.asarray(xyz)@R.T+T)@K.T
        return y[:,:2]/y[:,2:]
    controls=r["anchor"][train,2:5]
    np.testing.assert_allclose(project(controls),r["anchor"][train,:2],atol=.001)
    base=np.array([-.03,-.34,0])
    triad=project(np.vstack([base,base+np.diag([.46,.92,.25])]))
    def frame_9x9():
        # Display the actual local RGB support in model coordinates.
        v=np.load(v5/f"inputs/{CASE}.npz")["video_rgb"][f]
        x,y=np.rint(255*r["ball_norm"][j,0]).astype(int)
        return v[y-4:y+5,x-4:x+5]
    res=dict(clip_id=CASE,frames=frame_ids,full=np.array(inputs),photo=rgb,zoom=top,origin=origin,
             input_xy=r["crop"][:2],axes=triad,
             p_frame=PALM,ref=REF,p_idx=n,ref_idx=f,col=j,track_frames=z["point_frames"],
             ball=taps,palm=palm,patch=frame_9x9(),controls=controls,
             table_uv=r["anchor"][train,:2],table_b=np.array(tr["registration"]["frame_offsets"]),
             weights=t["src_weights"],point_weights=t["weights"][:,:,j],
             front_delta=t["offset_front_m"][j],depth=t["depth_m"][j],
             gap=np.array(hand["gap_m"]),steps=np.array(hand["steps"]),
             b=fit["base"][0],v=fit["slope"][0],tau=fit["step"],tau0=z["release_step"],
             release=z["release"],apex=z["apex"],angle=z["angle"],path=z["path"],
             fitted=z["fitted"],path_step=z["path_step"],profile=prof,slide=slide,angles=theta,
             witness=witness,intervals=intervals,nom_uv=u,test_uv=d_tabs[witness],
             orbits=orbits,bounds=[fit["step"]-.5,min(0.,fit["step"]+.5)])
    # Compare the same exposure indices. The last exposure is two action
    # steps after F189. Interpolated lines and discrete markers are separate.
    dt=np.array(cfg["times"],float)-cfg["times"][0]
    np.testing.assert_array_equal(dt,z["step_ids"])
    def xyz(row,steps):
        v=np.array([float(row["v"+axis]) for axis in "xyz"])
        start=np.array([float(row["release_"+axis]) for axis in "xyz"])
        return start+integrate((steps-float(row["tau"]))/float(row["hz"]),v,.13)[0]
    expo=np.stack([xyz(rows[i],dt) for i in (h,witness)])
    curve=np.stack([xyz(rows[i],z["path_step"]) for i in (h,witness)])
    np.testing.assert_allclose(expo[0],z["fitted"],atol=2.e-6)
    np.testing.assert_allclose(curve[0],z["path"],atol=2.e-6)
    np.testing.assert_allclose(project(expo[0]),u,atol=2.e-6)
    np.testing.assert_allclose(project(expo[1]),d_tabs[witness],atol=2.e-6)
    # Same rigid camera rotation about the nominal release as twins.aux.
    # The second view is a counterfactual projection, never an observation.
    pivot=z["release"]
    deg=30
    t=-np.deg2rad(deg)
    c,s=np.cos(t),np.sin(t)
    rot=np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])
    def aux(x):
        return project((x-pivot)@rot+pivot)
    q=np.array([[fn(path) for path in expo] for fn in (project,aux)])
    qc=np.array([[fn(path) for path in curve] for fn in (project,aux)])
    rms=np.sqrt(np.mean(np.sum((q[:,0]-q[:,1])**2,axis=2),axis=1))
    np.testing.assert_allclose(rms,[prof[witness,2],4.920707],atol=2.e-6)
    cam=-T@R
    depth=r["scene"][[n,f,n+10],:,2].reshape(3,64,128)
    np.testing.assert_array_equal(frame_ids[[n,f,n+10]],[179,184,189])
    np.testing.assert_allclose(intervals[h],[23.39691,24.307829,26.96152],atol=2.e-6)
    assert abs(np.linalg.norm(q[1,0,-1]-q[1,1,-1])-8.4157)<1.e-4
    res.update(exposures=expo,curves=curve,cams=np.stack([cam,(cam-pivot)@rot.T+pivot]),
               uv=q,projected=qc,rms=rms,deg=deg,depths=depth,xyz=XYZ,
               labels=np.stack([z["apex"],slide[-1]]))
    # The source for the track thumbnail is the central query at F184.
    # Return to native pixels with the same centre convention as align4.uv.
    decoded=r["ball"][j,0,r["qi"],3:5].astype(float)
    xy=(decoded*255+.5)*(r["crop"][2:]-r["crop"][:2])/256+r["crop"][:2]-.5
    np.testing.assert_allclose(xy[[0,-1]],[[870.92,163.42],[912.72,173.75]],atol=.01)
    assert int(frame_ids[r["qi"][j]])==184
    m=np.load(v5/f"inputs/{CASE}.npz")
    np.testing.assert_array_equal(m["frame_ids"],frame_ids)
    np.testing.assert_array_equal(m["crop_xyxy"],r["crop"])
    # Two sets of six frames out of the actual encoded input sequence.
    stack=m["video_rgb"][np.r_[0:6,26:32]]
    assert stack.shape==(12,256,256,3)
    res.update(decoded_xy=xy,film=stack,table_xy=controls[:,:2])

    # Geometry and the actual two hand landmarks on either side of separation.
    which=np.array([3,6])
    idx=r["hand_idx"][which]
    np.testing.assert_array_equal(frame_ids[idx],[178,181])
    gap_xy=uv("hand_norm")[which,:,0,:]+origin
    np.testing.assert_allclose(gap_xy,[[[867,198],[869,204]],[[875.4325943,154.76683],[868,194]]],atol=.01)
    geom=r["scene"][idx].reshape(2,64,128,3)
    with ZipFile(v5/"native_crops.zip") as src:
        c_rgb=np.stack([photo(i) for i in idx])
    res.update(contact_rgb=c_rgb,contact_xyz=geom,contact_uv=gap_xy,contact_frames=frame_ids[idx],contact_gap=res["gap"][which],
               world_scene=z["scene"][f].reshape(64,128,3),cam_K=K,cam_R=R,cam_T=T)
    np.savez_compressed(ASSET,**res)

# Design coordinates in the 1080 by 437 reference coordinate system.
# All type, outlines and geometry are native PDF objects. Only actual
# image samples and decoder depth maps use raster storage.
BLUE='203B57'
SKY='DCE9F5'
PEACH='F9E9DD'
MINT='DCF0EC'
GREEN='076861'
LINE='248C82'
JADE='67C1B5'
PINE='0B7971'
VIOLET='7952AE'
OCEAN='376CA0'
PALE='90B8DA'
CORAL='E17D50'
SALMON='F4B996'
GRAY='EAEDF0'
EDGE='C3CBD1'
DARK='485567'
BLACK='142333'
WHITE='FFFFFF'

def fonts():
    for name,fam,w,it in [('R','Arial','normal','normal'),('B','Arial','bold','normal'),
                           ('I','Arial','normal','italic'),('BI','Arial','bold','italic'),
                           ('M','Times New Roman','bold','italic'),('T','Times New Roman','normal','italic')]:
        fallback="Serif" if fam.startswith("Times") else "Sans"
        fp=FontProperties(family=[fam,"Liberation "+fallback,"DejaVu "+fallback],weight=w,style=it)
        pdfmetrics.registerFont(TTFont(name,findfont(fp)))

def col(c):
    return HexColor('#'+c) if isinstance(c,str) else c
def mix(c,d,v):
    x,y=col(c),col(d)
    return Color(*((1-v)*np.array(x.rgb())+v*np.array(y.rgb())))
def text(x,y,s,size=14,f='B',c=BLUE,align=.5,limit=None,rot=0):
    width=pdfmetrics.stringWidth(s,f,size)
    k=1. if limit is None or width<limit else limit/width
    p.saveState()
    p.translate(x,H-y)
    p.rotate(rot)
    p.scale(k,1)
    p.setFont(f,size)
    p.setFillColor(col(c))
    p.drawString(-align*width,0,s)
    p.restoreState()
def style(edge,fill,w,dash=None):
    if edge:p.setStrokeColor(col(edge))
    if fill:p.setFillColor(col(fill))
    p.setLineWidth(w)
    p.setDash(dash or [])
def path(xy,c=BLACK,w=1.3,fill=None,dash=None):
    v=np.asarray(xy,float)
    z=p.beginPath()
    z.moveTo(v[0,0],H-v[0,1])
    for x,y in v[1:]:z.lineTo(x,H-y)
    if fill:z.close()
    style(c,fill,w,dash)
    p.drawPath(z,stroke=int(bool(c)),fill=int(bool(fill)))
def rect(x,y,b,h,fill,edge=None,w=1.25,r=0,dash=None):
    style(edge,fill,w,dash)
    p.roundRect(x,H-y-h,b,h,r,stroke=int(bool(edge)),fill=int(bool(fill)))
def dot(x,y,r,fill,edge=None,w=1):
    style(edge,fill,w)
    p.circle(x,H-y,r,stroke=int(bool(edge)),fill=int(bool(fill)))
def arrow(x,y,u,v,c=BLACK,w=1.65,h=8,b=7,dash=None):
    f=np.array([u,v],float);d=f-[x,y];d/=np.linalg.norm(d)
    n=np.array([-d[1],d[0]])*b*.5
    root=f-h*d
    path([[x,y],f-.66*h*d],c,w,dash=dash)
    path([f,root+n,f-.77*h*d,root-n],None,0,c)
def picture(im,x,y,b,h):
    if isinstance(im,np.ndarray):im=Image.fromarray(im)
    p.drawImage(ImageReader(im),x,H-y-h,b,h)
def dots(x,y,d=5.3,c=BLACK):
    for dx in [-d,0,d]:dot(x+dx,y,1.23,c)
def strip(x,y,colors,size=15.5):
    for off,t in zip([0,22.6,66,88.6],colors):
        rect(x+off+1.1,y+1.15,size,size,'DFDFDF')
        rect(x+off,y,size,size,t)
    dots(x+52.1,y+10.3)
def label(x,y,b,s,form='box'):
    h=20.6
    if form in ('up','down'):
        d=14
        upper=d if form=='up' else 0
        lower=d-upper
        path([[x+upper,y],[x+b-upper,y],[x+b-lower,y+h],[x+lower,y+h]],'C3CBD1',1.1,GRAY)
    else:
        rect(x,y,b,h,'FFE8B6' if form=='gold' else GRAY,'DEB662' if form=='gold' else 'C3CBD1',1.12,3.4)
    text(x+b*.5,y+15.15,s,13.85,limit=b-(31 if form in ('up','down') else 9))
def grid(x,y,n,m,colors,cell=16.5,gap=2.0,r=2.85,edge='A5ACB1'):
    for i in range(m):
        for j in range(n):
            c=colors[i][j]
            rect(x+j*(cell+gap),y+i*(cell+gap),cell,cell,c,edge if c else None,.77,r)
def green_plane(x,y,w,h,sk,A):
    n,m=A.shape
    def at(i,j):return (x+i*w/m+sk*(1-j/n),y+j*h/n)
    path(np.array([at(0,0),at(m,0),at(m,n),at(0,n)])+[1.1,1.2],None,0,'C3CBD1')
    for j in range(n):
        for i in range(m):
            v=A[j,i]
            tone=mix('C6E9E1',JADE,min(1,1.5*v)) if v<.67 else mix(JADE,PINE,(v-.67)/.33)
            path([at(i,j),at(i+1,j),at(i+1,j+1),at(i,j+1)],WHITE,1.,tone)



def guided_field(g,src,box):
    """Depth-aware colour interpolation at the resolution of the RGB crop.
    This display layer does not feed back into any query or trajectory."""
    x,y,w,h=box
    image_xy=np.array([x,y])-a['origin']
    u,v=image_xy.astype(int)
    assert u>=0 and v>=0 and u+w<=src.shape[1] and v+h<=src.shape[0]
    guide=src[v:v+h,u:u+w].astype(float)
    Y,X=np.mgrid[:h,:w]
    xy=np.stack([X+x,Y+y],-1)
    ij=(xy-a['input_xy']+.5)/5.25-.5
    pred=np.zeros((h,w,3));tot=np.zeros((h,w))
    for i0 in range(-1,3):
        for j0 in range(-1,3):
            q=ij.astype(int)+[i0,j0]
            z=np.rint(a['input_xy']+(q+.5)*5.25-.5-a['origin']).astype(int)
            xx,yy=np.moveaxis(z,-1,0)
            mask=(xx>=0)&(xx<src.shape[1])&(yy>=0)&(yy<src.shape[0])
            color=src[yy.clip(0,src.shape[0]-1),xx.clip(0,src.shape[1]-1)]
            err=((color-guide)**2).sum(-1)
            wt=np.exp(-((q-ij)**2).sum(-1)/1.18-np.minimum(9,err/3000))*mask
            pred+=wt[...,None]*g[q[...,1],q[...,0]]
            tot+=wt
    data=pred/tot[...,None]
    # Modulate brightness with registered image luminance, preserving the
    # actual shape of the hand and torso at the printed thumbnail size.
    y0=guide@np.array([.2126,.7152,.0722])
    intensity=.55+.47*np.clip(y0/135.,.0,1.18)
    return np.uint8(np.clip(data*intensity[...,None],0,255))

def contact_view():
    # Registered source positions. The channels encode the model's Y, Z,
    # and negative X coordinates at a common scale in both source frames.
    grid=a['contact_xyz']
    box=(778,115,231,135)
    lo=np.array(box[:2])
    px=(lo-a['input_xy'])/5.25
    pw=np.array(box[2:])/5.25
    g=grid[:,int(px[1]):int(px[1]+pw[1])+1,int(px[0]):int(px[0]+pw[0])+1]
    lower,upper=np.quantile(g,[.01,.99],axis=(0,1,2))
    f=np.clip((grid-lower)/(upper-lower),0,1)
    x_,y_,z_=np.moveaxis(f,-1,0)
    heat=np.stack([.10+.86*y_,.09+.86*z_,.14+.82*(1.-x_)],-1)
    for j,x in enumerate([579.5,691.5]):
        im=guided_field(heat[j]*255,a['contact_rgb'][j],box)
        picture(im,x,43.5,77,45)
        coords=np.array([x,43.5])+(a['contact_uv'][j]-lo+.5)/3.
        path(coords,BLUE,1.75)
        path(coords,WHITE,.90)
        for q,c in zip(coords[::-1],['5BCDF3','FFF087']):
            dot(*q,2.20,BLUE)
            dot(*q,1.67,c,WHITE,.64)
    dots(674.,65.)

def distance_view():
    # The same F184 calibrated optical depth field under both fitted
    # reprojections. Both use the same original C3 broadcast camera.
    from matplotlib import colormaps
    width,height=78.,45.
    box=(827,115,182,105)
    src=np.array(box[:2])
    dz=(a['world_scene']@a['cam_R'].T+a['cam_T'])[...,2]
    # Common metric depth-to-colour mapping on the two panels.
    z=((dz-31.8)/9.1).clip(0,1)
    rgb=colormaps['Spectral'](.17+.82*z,bytes=True)[:,:,:3].copy()
    im=guided_field(rgb,a['zoom'],box)
    for j,x in enumerate([847.,960.]):
        picture(im,x,43.5,width,height)
        def screen(q):return (q-src+.5)*(width/box[2])+np.array([x,43.5])
        path(screen(a['projected'][0,j]),WHITE,2.35)
        c=['214263','9E3919'][j]
        path(screen(a['projected'][0,j]),c,1.34)
        for p0 in screen(a['uv'][0,j]):dot(*p0,1.09,WHITE,c,.41)
        dot(*screen(a['projected'][0,j,0]),1.79,'FBE782',BLUE,.6)
    dots(941.85,65.)



def outputs():
    # Two depth fields and one raw track, followed by independent tests for
    # the onset and initial depth velocity. The tests share one nominal fit.
    for x,w,bg,title,sub in [
        (15.4,236.3,SKY,'Scene Depth','128 × 64 queries per frame'),
        (265.6,235.8,PEACH,'Ball Trajectory','F184 query · 12 exposures'),
        (547.,254.,MINT,'Release Timing','Ball–palm gap · F178 and F181'),
        (814.7,254.2,MINT,'Velocity Refit',None)]:
        rect(x,8,w,86.4,bg,'C4CCD2',1.26,6.5)
        text(x+w/2,26.,title,16.4,'B',BLUE)
        if sub is None:sub=f"Fixed release · {a['angle']:.2f}° → {a['angles'][1]:.2f}°"
        text(x+w/2,39.7,sub,11.9,'B',BLACK)
    from matplotlib import colormaps
    d=a['depths']
    lo,hi=np.quantile(d,[.01,.99])
    for j,x in [(0,37.5),(2,151.2)]:
        rgb=colormaps['Spectral'](.07+.90*np.clip((d[j]-lo)/(hi-lo),0,1),bytes=True)[:,:,:3].copy()
        picture(rgb,x,45,79,39.5)
    dots(133.8,65.1)
    # Native view and an isotropically enlarged trace of the same decoded
    # 2D coordinates. Do not replace this track with the input annotations.
    src=np.array([788,111]); dims=np.array([231,135])
    x0,y0=src-a['input_xy']
    image=a['full'][1][y0:y0+dims[1],x0:x0+dims[0]]
    picture(image,314.6,43.5,77,45)
    uv=a['decoded_xy']
    q=(uv-src+.5)/3.+[314.6,43.5]
    path(q,WHITE,1.9)
    path(q,'E47842',1.1)
    for v in q:dot(*v,.76,'EC814C',WHITE,.25)
    rect(406.8,43.5,45.4,45,WHITE,'A3A3A3',.92)
    c=uv.min(0);e=uv.max(0)-c
    thumb=(uv-c-e*.5)*(36.7/max(e))+[429.5,66.]
    path(thumb,'C8673D',1.1)
    for j,v in enumerate(thumb):
        dot(*v,1.69,mix('FAB580','B64221',j/11),WHITE,.48)
    contact_view()
    distance_view()
    for x,y,w,s,xx,kind in [(64.4,104.5,129.2,'Depth Readout',129.,'down'),
                            (328.6,104.5,109.2,'Track Readout',383.2,'box'),
                            (610.3,104.5,127.2,'Release Fit',674.,'box'),
                            (877.7,104.5,127.6,'Velocity Fit',941.5,'box')]:
        label(x,y,w,s,kind)
        arrow(xx,y-1.,xx,95.)
    for x in (129.,383.2):
        arrow(x,138.1,x,126.)
    strip(77.1,139.6,[OCEAN]*4)
    strip(331.4,139.6,[CORAL]*4)
    text(807.5,108.4,'time / depth',12.,'BI',GREEN)
    # Branches are both evaluated. No selector switch or gradient flow.
    path([[808.,134.8],[808.,126.8],[773.9,114.8]],BLACK,1.65)
    path([[808.,126.8],[842.,114.8]],BLACK,1.65)
    dot(808.,126.8,3.1,BLACK)
    arrow(773.9,114.8,738.2,114.8)
    arrow(842.,114.8,877.,114.8)
    for x in [773.9,842.]:dot(x,114.8,2.46,WHITE,BLACK,1.3)
    green_plane(751.5,138,32,19,10,np.array([[.4,1,0,.4],[.3,.5,.9,.1],[.9,.1,.5,.3]]))
    green_plane(822.6,138,32,19,10,np.array([[.2,.7,.4,0],[.5,.1,.9,.3],[1,.5,.3,.1]]))
    dots(808.,147.2)



def snowflake(x,y):
    for t in np.arange(6)*np.pi/3:
        d=np.array([np.sin(t),np.cos(t)])
        n=np.array([-d[1],d[0]])
        o=np.array([x,y])
        path([o,o+6.4*d],'3AADE9',1.33)
        for sign in [-1,1]:path([o+d*3.05,o+d*5.1+sign*1.97*n],'3AADE9',1.12)

def attention_icon(x,y,wm,hm,top,left,vals):
    # Schematic tiles denote the key/query axes, not measured attention.
    tx=x+18.8
    path([[x+1.5,y+1.5],[x+15.9,y+15.9]],'5A5A5A',1.07)
    text(x+12.8,y+8.6,'K',10.3,'I','545454')
    text(x+5.0,y+16.4,'Q',10.3,'I','545454')
    for j,c in enumerate(top):rect(tx+1.8+j*18.6,y+2.55,12.8,12.85,c,r=2.7)
    for i,c in enumerate(left):rect(x+1.5,y+21.05+18.6*i,12.8,12.8,c,r=2.7)
    grid(tx,y+19.1,wm,hm,vals,16.3,2.3)
def core():
    rect(8.75,164.55,1062.3,122.7,WHITE,BLUE,3.1,10.55)
    rect(458.3,149.35,154.5,29.8,BLUE,r=4.6)
    text(535.65,172.15,'TossScope',21.7,'B',WHITE)
    # Soft blue/peach transition in the frozen point-query backbone.
    p.saveState()
    g=p.beginPath()
    g.roundRect(20,H-275.92,449.55,93.08,4.45)
    p.clipPath(g,stroke=0,fill=0)
    p.linearGradient(20,0,469.55,0,[col(SKY),col(SKY),col(PEACH),col(PEACH)],[0,.33,.69,1])
    p.restoreState()
    rect(20,182.84,449.55,93.08,None,'747780',1.28,4.45)
    rect(555.85,182.84,503.98,93.08,MINT,LINE,1.43,4.25,[4.55,4.22])
    text(117.4,202.15,'Video Encoder',17.9)
    text(391.4,202.15,'Point Decoder',17.9)
    cell='B2B9BD'
    attention_icon(48.1,207.,3,2,[PALE,OCEAN,PALE],[PALE,OCEAN],[[cell]*3,[cell]*3])
    attention_icon(329.4,207.,3,2,[PALE,OCEAN,PALE],[SALMON,CORAL],[[cell]*3,[cell]*3])
    snowflake(134.7,233.65)
    text(143.2,237.7,'OpenD4RT',11.45,'I','4A4A4A',0)
    text(128,257.3,'video memory',11.45,'I','4A4A4A',0)
    text(407.8,246.8,'queries',11.45,'I','4A4A4A',0)
    text(460,271.3,'×8',16.1,'B',BLUE,1)
    # Both displayed network readouts start at the point decoder.
    path([[383.3,182.6],[383.3,173.6],[129.,173.6]],BLUE,1.23)
    for xv in (129.,383.3):arrow(xv,174.,xv,157.2,BLUE,1.35,6.,5.8)
    dot(383.3,173.6,2.06,BLUE)
    # K,V flow only from shared video memory to the point decoder.
    text(218.4,217.2,'K',13.6,'M',BLUE)
    text(218.4,231.55,'V',13.6,'M',BLUE)
    arrow(228.3,213.,302.9,213.,BLUE,3.1,10.65,10.25)
    arrow(228.3,227.35,302.9,227.35,BLUE,3.1,10.65,10.25)
    text(265.6,250.3,'Cross',15.)
    text(265.6,266.9,'Attention',15.)
    rect(465.65,231.05,7.85,7.85,VIOLET)
    rect(465.65,249.45,7.85,7.85,LINE)
    # Both feeds go towards the metric estimator. No feedback to OpenD4RT.
    arrow(474.4,235.,654.7,235.,VIOLET,2.22,8.3,7.7,[5.35,3.95])
    arrow(474.4,253.4,654.7,253.4,LINE,2.4,8.,7.85)
    text(607.2,225.8,'depth + scores',12.5,'BI',VIOLET)
    text(606.,269.,'image tracks',12.5,'BI',GREEN)
    rect(655.55,225.43,259.,38.12,WHITE,LINE,1.08,3.45)
    text(674.,249.9,'Ball centers',14.25,'B',GREEN,0)
    text(759.3,249.9,'m',17.9,'M',GREEN,0)
    text(772.9,253.65,'i',12.4,'T',GREEN,0)
    text(783.1,250.,'+',14.15,'B',GREEN,0)
    text(797.,249.9,'release time',14.25,'B',GREEN,0)
    text(885.,250.,'τ',18.4,'M',GREEN,0)
    text(893.2,253.8,'0',11.7,'R',GREEN,0)
    rect(762.35,195.3,91.1,18.9,WHITE,LINE,1.12,3.1)
    text(807.9,209.15,'3D fit',13.65,'B',GREEN)
    arrow(807.9,224.6,807.9,215.,LINE,1.36,6.35,6.6)
    arrow(807.9,194.55,807.9,183.6,LINE,1.36,6.35,6.6)
    arrow(674.,275.,674.,264.1,LINE,1.36,6.35,6.6)
    text(1046.,212.6,'Flight Solver',17.3,'B',GREEN,1)
    text(1046.,232.15,'gravity + drag',12.3,'B',GREEN,1)
    text(1046.,247.05,'velocity sweep',12.3,'B',GREEN,1)
    text(1051.,271.3,'×'+str(len(a['profile'])),16.1,'B',GREEN,1)



def source_images():
    # Full-resolution square network inputs restored to the display aspect
    # ratio used by the encoder. Two short stacks from opposite clip ends.
    for j,x in enumerate((43.,144.7)):
        for idx,fr in enumerate(a['film'][j*6:(j+1)*6]):
            X,Y=x+2.27*idx,358.1+2.32*idx
            rect(X-.35,Y-.35,64.2,33.2,WHITE,'A5AAA8',.56)
            picture(fr,X+.6,Y+.6,62.3,31.15)
    dots(129.4,382.)
def landmarks():
    # C3 F179. Each leader terminates at a source location in the
    # unwarped image. Insets show tap offsets in their own local units.
    x,y=301.4,359.
    uv=a['ball'][0];pm=a['palm']
    src=np.array([63,24]); w,h=182,118
    im=a['photo'][src[1]:src[1]+h,src[0]:src[0]+w]
    scale=44./h
    picture(im,x,y,scale*w,44)
    for v,c in [(uv,CORAL),(pm,OCEAN)]:
        point=[x,y]+(v[0]-src+.5)*scale
        dot(*point,1.95,c,WHITE,.82)
    text(379.7,385.65,'+',14.9,'B',DARK)
    for cen,v,c in [(np.array([402.55,381.1]),uv,CORAL),(np.array([450.,388.3]),pm,OCEAN)]:
        offsets=v-v[0]
        if len(v)==9:
            dot(*cen,16.6,'FFF7F1',CORAL,1.27)
            for q in cen+offsets/np.linalg.norm(offsets[1])*10.15:dot(*q,2.36,c,WHITE,.47)
        else:
            rect(430.2,359.2,36.3,43.6,'FAFBFC','B8BBC4',.89,3.)
            path([[433.5,388.7],[443.2,388.7],[451.,388.3],[459.2,387.5],[462.5,385.7]],'DE8B5B',2.1)
            for q in cen+offsets/np.linalg.norm(offsets[1])*10.85:dot(*q,2.14,c,WHITE,.39)
            dot(451.4,368.8,4.5,'FFE8D8',CORAL,1.12)
            path([[451,376],[451,381.2]],DARK,1.05,dash=[1.,1.55])
    path([[422.1,381.25],[426.8,381.25]],DARK,1.6)
    path([[424.45,378.9],[424.45,383.6]],DARK,1.6)
def table_anchors():
    # Table coordinates stay fixed over time. Cell shading represents
    # the count of actual controls, not a predicted attention mask.
    xy=a['table_xy']
    counts=np.histogram2d(xy[:,0],xy[:,1],bins=(3,4),range=([-.7625,.7625],[-1.37,1.37]))[0]
    assert int(counts.sum())==112
    for x in (574.6,681.3):
        green_plane(x,326.,69.,45.,24.9,counts/counts.max())
        for xx,yy in xy:
            u,v=(yy+1.37)/2.74,(xx+.7625)/1.525
            dot(x+u*69+24.9*(1-v),326.+v*45,.79,'07564F',WHITE,.22)
    dots(673.6,349.1)
    arrow(572,385.9,779.3,385.9,'43688B',1.4,8.5,8.2)
    arrow(779.3,385.9,572,385.9,'B6C1D6',1.,8.5,8.2)
    for xc,j in ((621.,0),(726.,-1)):
        path([[xc,380.4],[xc,391.5]],'7798B4',1.18)
        text(xc,404.3,'F'+str(a['frames'][j]),11.8,'R','4B6B8C')
    dots(672.7,400.5,4.1,'557A9E')
def weights():
    # Source-by-target aggregation after query decoding. No attention
    # tensor is implied by this measured contribution matrix.
    wt=a['weights']
    origin=np.array([831.4,327.7]); step=5.75
    for (i,j),v in np.ndenumerate(wt):
        tone='DFE4E7' if v<=0 else ('087A72' if i==j else '83CBBE')
        rect(*(origin+[j*step,i*step]),step-.43,step-.43,tone,r=.36)
    j=int(a['col'])
    rect(origin[0]+j*step-.28,origin[1]-.4,step+.04,12*step+.4,None,CORAL,1.45)
    text(866,324.5,'Target',10.65,'R',DARK)
    text(825.,362.5,'Source',10.65,'R',DARK,rot=90)
    text(913.,336.5,'Target F'+str(a['ref']),12.45,'B',BLUE,0)
    for row,(tone,name,prob) in enumerate([('087A72','Same frame',wt[j,j]),('83CBBE','Other frames',1.-wt[j,j])]):
        y=355.2+row*18.6
        rect(913.,y-10.4,11.,11.,tone,r=1.7)
        text(929.,y,name,11.55,'R','414141',0)
        text(1053.,y,f'{100*prob:.1f}%',11.8,'B',BLUE,1)
    rect(913.,382.8,11.,11.,'DFE4E7',r=1.7)
    text(929.,392.7,'Zero weight',11.55,'R','414141',0)
def inputs():
    strip(77.3,296.4,[PALE,PALE,OCEAN,OCEAN])
    strip(308.6,296.4,[SALMON,CORAL,CORAL,CORAL])
    text(185.3,309.8,'32 frames',12.75,'BI',DARK,0,72)
    label(64.2,323.6,129.9,'Patch Embed','up')
    label(206.3,323.6,118.3,'Query Times','gold')
    label(333.45,323.6,100.,'Point Embed')
    arrow(129,322.35,129,314.25)
    arrow(383.55,322.35,383.55,314.25)
    arrow(265.45,322.75,265.45,289.7)
    arrow(129.,352.6,129.,344.7)
    arrow(383.55,352.6,383.55,344.7)
    arrow(674.,310.97,674.,289.6)
    rect(29.2,353.0,199.65,56.7,WHITE,'627282',1.33,6.65)
    rect(292.7,353.0,181.35,56.7,WHITE,'627282',1.33,6.65)
    rect(555.75,312.05,236.4,97.65,WHITE,'627282',1.33,6.65)
    rect(805.7,312.05,258.8,97.65,'F5F7F8',EDGE,1.15,7.45)
    source_images()
    landmarks()
    table_anchors()
    weights()
    for x,lab,lim in [(129.,'Monocular Video',218),(383.4,'Ball + Palm Queries',228),
                       (674.,'112 Static Table Anchors',238),(935.1,'Cross-Frame Weights',260)]:
        text(x,427.,lab,14.5,'B',BLUE,limit=lim)



def draw():
    global p,a
    a=np.load(ASSET)
    # Confirm the caption against the same run used by the figure.
    np.testing.assert_array_equal(a["contact_frames"], [178,181])
    np.testing.assert_allclose(a["contact_gap"]*1000,[30.8,223.5],atol=.05)
    j=int(a["col"])
    assert round(100*(1-a["weights"][j,j]),1)==72.6
    assert np.isclose(a["profile"][int(a["witness"]),0],.20)
    np.testing.assert_allclose([a["angle"],a["angles"][1]],[24.31,30.15],atol=.005)
    assert round(float(a["rms"][0]),3)==.026
    fonts()
    OUTPUT.parent.mkdir(exist_ok=True,parents=True)
    p=Canvas(str(OUTPUT),pagesize=(W*PRINT_SCALE,H*PRINT_SCALE),pageCompression=1,invariant=True,initialFontName="R")
    p.setTitle("TossScope | 3D toss reconstruction and release timing")
    p.setAuthor("Anonymous authors")
    p.setLineCap(0)
    p.setLineJoin(1)
    p.scale(PRINT_SCALE,PRINT_SCALE)
    outputs()
    core()
    inputs()
    p.showPage()
    p.save()
    print("Wrote",OUTPUT.name)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh",action="store_true")
    parser.add_argument("--v5",type=Path,default=ARCHIVE)
    args=parser.parse_args()
    if args.refresh or not ASSET.exists():extract(args.v5)
    draw()

