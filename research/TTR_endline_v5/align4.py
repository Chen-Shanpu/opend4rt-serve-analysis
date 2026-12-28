"""Metric 4-D reconstruction. Point units are metres in the table frame.
No scores, labels or release times are used for registration or tracking.
"""
import numpy as np
from scipy.special import expit
from scipy.optimize import least_squares
def mad(a,axis=None):
    return 1.4826*np.median(np.abs(a-np.median(a,axis=axis,keepdims=True)),axis=axis)

def ray(uv,K):
    uv=np.asarray(uv)
    return np.concatenate([uv,np.ones_like(uv[...,:1])],-1)@np.linalg.inv(K).T

def weighted_median(x,w):
    idx=np.argsort(x,axis=0)
    v=np.take_along_axis(x,idx,axis=0)
    wt=np.take_along_axis(np.broadcast_to(w,x.shape),idx,axis=0)
    ix=(np.cumsum(wt,axis=0)<.5*wt.sum(0)).sum(0)
    return np.take_along_axis(v,ix[None],axis=0)[0]

class Align:
    """Transfer the robust transverse scale from the static control cloud.
    Apply a residual calibration on the visible static tabletop only.
    """
    def __init__(self,x,z):
        self.K,self.R,self.T=(np.asarray(x[i],float) for i in ('K','R','T'))
        self.box=z['crop'];self.wh=self.box[2:]-self.box[:2]
        a=z['anchor']; self.frame=z['frames']
        good=a[:,5]==0
        use=z['table'][..., :3].astype(float)
        true=a[:,2:5]@self.R.T+self.T
        tx=true[good,2]-self.T[2]
        y=use[:,good,2];ym=np.median(y,axis=0)
        beta=np.polyfit(tx,ym,1)
        scale=max(mad(ym-np.polyval(beta,tx)),1e-5)
        fit=least_squares(lambda p:np.polyval(p,tx)-ym,beta,loss='soft_l1',f_scale=scale)
        self.axial=float(fit.x[0])
        # Long-lens clips can have a near-zero axial gain. Never divide the
        # dynamics by that small number. Use a joint 3-D regression along the
        # two physical table directions to recover the metric width scale.
        basis=np.c_[a[good,2:4],np.ones(good.sum())]
        def robust(B,q):
            p=np.linalg.lstsq(B,q,rcond=None)[0]
            scale=max(1.e-5,mad(B@p-q))
            return least_squares(lambda v:B@v-q,p,loss='soft_l1',f_scale=scale).x
        spatial=np.column_stack([robust(basis,v) for v in np.median(use[:,good],0).T])
        self.s=float(np.linalg.norm(spatial[0]))
        if self.s<=.001:raise ValueError('Too little transverse structure')
        self.b=np.median(y-basis[:,:2]@spatial[:2,2],axis=1)
        # Recover the residual field on static table texture in camera-ray
        # coordinates. A quadratic surface retains D4RT local deviations.
        f=np.arange(len(use))[:,None]
        coarse=self.depth(use[...,2],f)
        rr=ray(a[:,:2],self.K)
        plane_error=true[:,2]-np.median(coarse,0)
        self.field_error=mad(plane_error[good])
        features=self.features(rr)
        self.residual=robust(features[good],plane_error[good])
        cz=coarse+features@self.residual
        # Separate calibration of the predicted XYZ direction for tracking diagnostics.
        # A ray lookup is available for every decoded grid, palm or source query.
        self.direction=[]
        for c in (0,1):
            net=np.median(use[:,good,c]/use[:,good,2],0)
            tgt=true[good,c]/true[good,2]
            coeff=np.polyfit(net,tgt,1)
            noise=max(mad(np.polyval(coeff,net)-tgt),1.e-6)
            self.direction.append(least_squares(lambda p:np.polyval(p,net)-tgt,coeff,loss='soft_l1',f_scale=noise).x)
        tab=self.world(ray(a[:,:2],self.K)[None]*cz[...,None])
        hold=~good;err=tab[:,hold]-a[None,hold,2:5]
        rawdepth=(use[:,hold,2]-np.median(self.b))/self.s+self.T[2]
        norm=np.linalg.norm(err,axis=-1)
        self.noise=float(np.median(np.std(cz[:,good],axis=0)))
        self.info=dict(train=int(good.sum()),holdout=int(hold.sum()),net_per_m=self.s,
            axial_slope=self.axial,spatial_fit=spatial,surface_correction=self.residual,
            axial_uncertainty_m=self.field_error,
            uncorrected_holdout_median_m=np.median(abs(coarse[:,hold]-true[hold,2])),
            frame_offsets=self.b,depth_swing_m=float(np.ptp(self.b)/self.s),
            temporal_std_before_m=float(np.median(np.std(rawdepth,axis=0))),
            temporal_std_after_m=float(np.median(np.std(cz[:,hold],axis=0))),
            holdout_median_m=float(np.median(norm)),holdout_rmse_m=float(np.sqrt(np.mean(norm**2))),
            holdout_p90_m=float(np.percentile(norm,90)),train_temporal_sd_m=self.noise,
            direction_coeffs=np.array(self.direction))
        self.table_points=tab

    def depth(self,z,frame):
        return self.T[2]+(np.asarray(z,float)-self.b[frame])/self.s
    def features(self,r):
        u,v=np.moveaxis(r[...,:2]*self.T[2],-1,0)
        return np.stack([np.ones_like(u),u,v,u*v,u*u,v*v],-1)
    def world(self,c):return (c-self.T)@self.R
    def uv(self,q):return (q*255+.5)*self.wh/256+self.box[:2]-.5
    def metric(self,uv,z,frame):
        return self.world(ray(uv,self.K)*self.depth(z,frame)[...,None])
    def xyz_direction(self,xyz):
        return np.stack([np.polyval(self.direction[c],xyz[...,c]/xyz[...,2])for c in (0,1)],-1)
    def full(self,z,video):
        grid=z['grid']
        from scipy.spatial import Delaunay
        rays=ray(self.uv(grid),self.K)
        cz=self.depth(z['scene'][...,2],np.arange(len(self.frame))[:,None])
        i,j=np.rint(grid*255).astype(int).T
        rgb=video[:,j,i]
        # Photo-consistency excludes moving players, sleeves and balls.
        # Do not force the table's residual correction onto objects above it.
        a=z['anchor'];support=Delaunay(a[a[:,5]==0,:2])
        static=(support.find_simplex(self.uv(grid))>=0)&(np.ptp(rgb,axis=0).max(-1)<=20)
        static&=(np.ptp(rgb,axis=-1).max(0)<=25)&(rgb.min((0,2))>=20)&(rgb.max((0,2))<=105)
        cz[:,static]+=(self.features(rays[static])@self.residual)[None,:]
        pc=self.world(rays[None]*cz[...,None])
        assert np.isfinite(pc).all()
        self.static=static
        return pc.astype('f'),rgb

def tracks(x,z,A,mode='full'):
    """Robust multi-source / multi-point consensus. Keep target identity by time.
    All circular samples from a given source share one vote. A query that loses
    the ball is downweighted by its target offset, 3-D direction and visibility.
    """
    q=z['qi']
    raw=z['ball'][:,:,q,:].astype(float)  # source, local offset, destination, channel
    u=np.asarray(x['uv'],float)
    r=float(z['radius_px'])
    l=len(q); n=len(raw[0])
    dst=np.arange(l)
    pix=A.uv(raw[...,3:5])
    err=np.linalg.norm(pix-u[None,None],axis=3)
    # A second direction from the full XYZ output, independent of its UV head.
    img=A.xyz_direction(raw[...,:3])
    de=np.linalg.norm((img-ray(u,A.K)[None,None,:,:2])*np.diag(A.K)[:2],axis=-1)
    precision=expit(raw[...,5])*np.clip(np.exp(.35*(raw[...,6]-np.median(raw[...,6]))),.3,2)
    same=dst[:,None,None]==dst[None,None,:]
    w=precision/(1+(err/(1.3*r+1.))**2)/(1+(de/(6*r+4))**2)
    w=np.where(same,np.maximum(.35,w),w)
    w=np.where((err<=max(4*r,6.))|same,w,0)
    # Suppress an off-frame vote when the reverse track misses the source.
    # The same-time query of each target gives the UV head's local offset.
    # The observed optical diameter plus one pixel accounts for motion blur.
    self_uv=pix[dst,:,dst].mean(1)
    jump=np.linalg.norm(pix-self_uv[None,None],axis=-1)
    backward=np.median(jump,axis=1).T[:,None,:]
    reciprocal=((backward<=2*r+1)&(jump<=2*r+1))|same
    ungated=w.copy()
    w=w*reciprocal
    if mode=='single':
        w=w*same*(np.arange(n)[None,:,None]==0)
    if mode=='patch':w=w*same
    # Target depth is common to all source queries tracking this ball. Use a
    # soft redescending loss on the ray component of the registered points.
    depth=A.depth(raw[...,2],q[None,None,:])
    dep=depth.reshape(-1,l);weights=w.reshape(-1,l)
    mid=weighted_median(dep,weights)
    scale=np.maximum(.04,1.4826*weighted_median(np.abs(dep-mid),weights))
    for _ in range(4):
        robust=weights/(1+((dep-mid)/(2.5*scale))**2)
        robust/=robust.sum(0,keepdims=True)
        mid=np.sum(dep*robust,axis=0)
    # Subtract mean offset of the sampled visible hemisphere by moving from
    # the front face toward the centre along the ray. Use the measured radius.
    rays=ray(u,A.K); norm=np.linalg.norm(rays,axis=1)
    dz=.020*np.sqrt(np.maximum(0,1-(np.linalg.norm(z['offsets'],axis=-1)/r)**2))
    surf=(robust.reshape(l,n,l)*dz[None,:,None]).sum((0,1))/norm
    optical=mid+surf
    points=A.world(rays*optical[:,None])
    cw=robust.reshape(l,n,l)
    other=(cw*(~same)).sum((0,1))
    per_source=cw.sum(1)
    # Calibrated 3-D cross-query track, before centering using the source ray.
    p3=np.concatenate([img,np.ones_like(img[...,:1])],-1)*depth[...,None]
    independent=A.world(np.sum(cw[...,None]*p3,axis=(0,1)))
    return dict(points=points,network_centroid=independent,depth_m=optical,spread_m=scale,
        off_frame_weight=other,src_weights=per_source,observed_sources=(per_source>1.e-3).sum(0),
        raw_error_px=err,registered_depth_m=depth,weights=cw,offset_front_m=surf,
        reverse_gate=reciprocal,accepted_prior=ungated>0,
        raw_single_m=depth[dst,0,dst],time_ids=q)

