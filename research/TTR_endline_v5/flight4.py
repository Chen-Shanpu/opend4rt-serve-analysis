"""Recover release evidence and a drag-constrained arc in the registered cloud."""
import numpy as np
from scipy.optimize import least_squares,brentq
from align4 import mad
from hand4 import onset,_fit
from toss import integrate

def release(x,z,A,rows,contour):
    h=z['hand']
    uv=A.uv(z['hand_norm'])
    idx=z['hand_idx']
    xyz=A.metric(uv,h[...,2],idx[:,None,None])
    cen=np.median(xyz,axis=2)
    cen[~z['hand_valid'],0]=np.nan
    bracket=float(x['release_step']-x['times'][0])
    qc=onset(rows,cen[:,0],cen[:,1],bracket)
    detail=contour['detail']
    edge=None
    if qc['mode']=='fallback_v3':
        qc['mode']='bracket_midpoint'
    # At a severe depth discontinuity, resolve only the vertical component
    # perpendicular to the viewing direction. This projected world-up component
    # is identifiable even when the hand and ball have correlated range error.
    if detail:
        ii=[list(A.frame).index(r['frame']) for r in detail]
        uv2=np.array([[r['cap_uv'],[r['edge_anchor'][0],r['edge_y']]] for r in detail])
        e=A.metric(uv2,z['edge'][...,2],np.array(ii)[:,None])
        t=np.array([r['step']for r in detail],float)
    else:
        # With no additional edge observations, use paired 3-D palm samples
        # only. Missing times are never filled or counted as contact evidence.
        ii=np.isfinite(cen).all((1,2))
        t=np.asarray([r['step']for r in rows],float)[ii]
        e=cen[ii]
    if (t<0).sum()>=2 and len(t)>=5 and (t>0).sum()>=1:
        rel=e[:,0]-e[:,1]
        origin=-A.T@A.R
        sight=e.mean(1)-origin
        sight/=np.linalg.norm(sight,axis=1,keepdims=True)
        up=np.array([0.,0.,1.])-sight*sight[:,2:]
        up/=np.linalg.norm(up,axis=1,keepdims=True)
        gap=np.sum(rel*up,axis=1)
        chk=_fit(t,gap[:,None])
        # All seven points contribute. Check the six-point fit as a separate
        # diagnostic. Keep unsmoothed distances for inspection.
        short=_fit(t[:-1],gap[:-1,None])
        common_profile=max(chk['profile'][0],short['profile'][0])<=min(chk['profile'][1],short['profile'][1])
        valid=(not chk['endpoint'] and not short['endpoint'] and chk['slope'][0]>0 and
               chk['rms_m']<.012 and chk['rms_m']*4<gap[-1]-gap[0] and
               common_profile and abs(short['step']-chk['step'])<1.)
        edge=dict(source='edge' if detail else 'palm',points=e,steps=t,gap_m=gap,fit=chk,short=short,accepted=valid)
        if valid and qc['mode']!='3d_hinge':
            qc.update(mode='cloud_transverse',step=chk['step'],changed=True)
    return dict(decision=qc,hand_cloud=cen,contour=edge)

def fit3(x,tracks,A,t0,*,prior=.45,noise_px=.30,drag=.13,
         gain=1.,use_depth=True,fixed_rate=None,ignored=-1,shift_y=0.):
    """Weighted total least squares in 3D. No angle targets or 2-D residuals.

    Orthogonal residual components use the target frame's estimated radial
    and transverse uncertainty. Fit the launch position, initial 3D velocity
    and timebase, plus a correlated depth offset for the ball. Positive Z is up.
    """
    times=np.asarray(x['times'],float); times=times-times[0]-t0
    observed=tracks['points'].copy()
    origin=-A.T@A.R
    rays=observed-origin
    norm=np.linalg.norm(rays,axis=1)
    rays/=norm[:,None]
    keep=np.arange(len(times))!=ignored
    # Transverse image location precision is propagated to metric units.
    transverse=noise_px*norm/A.K[0,0]
    z=tracks['depth_m']; sigma0=mad(np.diff(z,2))/np.sqrt(6)
    sigma=np.sqrt(np.maximum(.04,tracks['spread_m'])**2+max(.03,sigma0,A.noise)**2)
    # Profile out the common offset. The static surface constrains a scale
    # and a shift for that surface, not a known bias for a tiny moving ball.
    # Axial distortion on the control cloud is a spatially correlated error.
    # Transfer the control residual per metre to the span of this moving
    # object. Compute the span orthogonal to the mean ray, independent of
    # the instantaneous radial noise and the reference angles.
    axis=np.mean(rays,axis=0); axis=axis/np.linalg.norm(axis)
    tangent=observed-np.outer(observed@axis,axis)
    spread=np.max(np.linalg.norm(tangent[keep]-np.median(tangent[keep],axis=0),axis=1))
    # The two independently measured metric gains disagree. Treat the angular
    # and axial scale mismatch as another range error over the object's span.
    axial_err=abs(1.-A.axial/A.s)*spread
    extra=np.hypot(A.field_error*spread/1.37,axial_err)
    sigma=np.hypot(sigma,extra)
    yref=(1 if x['server_end']=='far' else -1)*1.52+shift_y
    hz=float(fixed_rate or x['nominal_hz'])
    # Initialization only. Final positions are free parameters.
    plane=origin+(yref-origin[1])/rays[:,1:2]*rays
    poly=np.polyfit(times[keep]/hz,plane[keep],2)
    vinit=np.clip(poly[1],[-4,-4,.35],[4,4,6])
    offset=np.median(np.sum((plane-observed)*rays,axis=1))
    pinit=np.r_[poly[2],vinit,hz,np.clip(offset,-9,9) if use_depth else 0.]
    def residual(p):
        pos,v,h,bias=p[:3],p[3:6],p[6],p[7]
        curve=pos+integrate(times/h,v,drag)[0]
        diff=curve-observed
        along=np.einsum('ij,ij->i',diff,rays)
        across=diff-rays*along[:,None]
        # A separate radial term never compares a pixel to a pixel.
        # Equal transverse noise applies to the two independent ray tangents.
        core=across/transverse[:,None]
        depth=(along-bias)/sigma
        depth=np.sign(depth)*np.sqrt(np.log1p(depth*depth))
        factors=[core[keep].ravel(),[v[1]/prior,(pos[1]-yref)/.18]]
        if not use_depth:factors.append([bias])
        # The same 32-frame memory and many of the same source points are
        # shared by every depth estimate. Count one correlated depth track,
        # not N independent measurements of a common range profile.
        if use_depth:factors.append(gain*depth[keep]/np.sqrt(keep.sum()))
        if fixed_rate:factors.append([(h-fixed_rate)/.0001])
        return np.concatenate(factors)
    lower=[-5,-4,-2,-8,-6,.15,12,-10]
    upper=[5,4,5,8,6,9,100,10]
    sol=least_squares(residual,pinit,bounds=(lower,upper),x_scale='jac',ftol=2e-10,xtol=2e-10,gtol=2e-10)
    if (not sol.success) or np.any(sol.active_mask):raise ValueError('Unstable 3D fit')
    p=sol.x;v=p[3:6];t=times/p[6]
    peak=brentq(lambda sec:integrate([sec],v,drag)[1][0,2],0.,float(t[-1]))
    if peak<t[0]:raise ValueError('Missing ascent')
    path_t=np.r_[np.linspace(0,peak,51),np.linspace(peak,t[-1],51)[1:]]
    path=p[:3]+integrate(path_t,v,drag)[0]
    curve=p[:3]+integrate(t,v,drag)[0]
    disp=path[50]-path[0];angle=np.degrees(np.arctan2(np.linalg.norm(disp[:2]),disp[2]))
    # Check the fitted cloud against the original footage only after solving.
    cam=(curve@A.R.T+A.T)@A.K.T
    uv_hat=cam[:,:2]/cam[:,2:]
    rms=np.sqrt(np.mean(np.sum((uv_hat[keep]-np.asarray(x['uv'])[keep])**2,axis=1)))
    return dict(angle=angle,release=path[0],apex=path[50],release_step=t0,
        apex_step=peak*p[6]+t0,velocity=v,hz=p[6],bias_m=p[7],depth_sd_m=sigma,
        fitted=curve,path=path,path_step=path_t*p[6]+t0,uv_rms_px=rms,uv_pred=uv_hat,
        height_m=disp[2],horizontal_m=np.linalg.norm(disp[:2]),
        miss_m=np.linalg.norm(observed-curve,axis=1),cost=sol.cost,
        registered=observed+p[7]*rays,spatial_error_m=extra,axial_error_m=axial_err)

