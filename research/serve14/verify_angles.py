"""Independent free 3D ballistic fit, in the reference camera frame."""
from measured import *
from scipy.optimize import least_squares
def solve(keep):
    # F17 optical depth sets an arbitrary distance unit. Both velocity components
    # in the horizontal plane are free, with no angular target.
    z=R@H
    def path(x,t):
        a=np.array([x[0],x[1],1.])
        t=np.asarray(t)[...,None]
        return a+t*x[2:5]-.5*t*t*x[5]*z
    def fun(x):
        return (pp(path(x,n[keep]))-obs[keep]).ravel()
    x0=np.r_[q[2,:2],q[1],-2*q[0]@z]
    result=least_squares(fun,x0,jac="cs",ftol=1e-13,xtol=1e-13,gtol=1e-12,x_scale="jac")
    assert result.success
    x=result.x; t=x[2:5]@z/x[5]
    w=(path(x,t)-path(x,r))@R
    return np.degrees(np.arctan2(np.linalg.norm(w[:2]),w[2])),np.linalg.norm(pp(path(x,n))-obs,axis=1)
def main():
    with (OUT/'sensitivity.csv').open('w',encoding='utf-8-sig',newline='') as f:
        cw=csv.writer(f)
        cw.writerow(['原始点数','去除原片帧号','三维拟合角_deg','被去除帧的回投误差_px'])
        for fit,mask in zip(fits,[np.ones_like(clear),clear]):
            base,E=solve(mask)
            print('independent camera fit',mask.sum(),base,fit.angle)
            assert abs(base-fit.angle)<.0001
            cw.writerow([mask.sum(),'无',round(base,5),''])
            for i in np.where(mask)[0]:
                angle,err=solve(mask&(fr!=fr[i]))
                cw.writerow([mask.sum(),fr[i],round(angle,5),round(err[i],5)])
if __name__=='__main__':main()
