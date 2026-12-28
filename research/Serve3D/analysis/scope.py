"""TossScope. Profile v_y at one common reference step, then reanchor each orbit.
Only dt=0 fits enter the construction. Other timings in grid.csv are controls.
No broadcast reference angles or per-clip thresholds are read."""
from pathlib import Path
import sys,csv,json
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
D=Path(__file__).resolve().parent
V=D.parents[1]/'TTR_endline_v5'
sys.path.insert(0,str(V))
from toss import integrate
P=D/'profile'
OUT=D/'scope'
def read(p):
    with open(p,encoding='utf-8-sig') as fp:
        return list(csv.DictReader(fp))
def save(name,rows):
    OUT.mkdir(exist_ok=True)
    with open(OUT/(name+'.csv'),'w',newline='',encoding='utf8') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def f(d,k):return float(d[k])
def ang(x):
    return np.degrees(np.arctan2(np.linalg.norm(x[...,:2],axis=-1),x[...,2]))
def orbit(row,step):
    t=np.atleast_1d(step)/row['hz']
    dp,vel=integrate(t,np.array([row['v'+k]for k in 'xyz']),.13)
    return dp+np.array([row['release_'+k]for k in 'xyz']),vel
def at(row,step):
    return ang(np.array([row['apex_'+k] for k in 'xyz'])-orbit(row,step)[0])
def point(row):
    return {k:(v if k in ['case','id','error'] else float(v)) for k,v in row.items()}
def stats():
    j=json.loads((P/'projections.json').read_text())
    grid=read(P/'grid.csv')
    static=[point(r) for r in grid if r['dt'] in ['0.0','0'] and r['ok']=='1']
    assert len(static)==9*37
    fields=[]; audit=[]; summary=[]; pairs=[]; sm=[]
    for k,b in j['base'].items():
        pool=[r for r in static if r['case']==k]
        base=next(r for r in pool if r['dv']==0)
        tau,lo,hi,h,nom=[b[s] for s in ['tau0','lower','upper','hz0','theta0']]
        a,bx=lo-tau,hi-tau
        support=np.linspace(a,bx,101)
        th=[]
        for r in pool:
            x=np.unique(np.r_[support,0,.25*np.arange(-2,3)[(np.arange(-2,3)*.25>=a)&(np.arange(-2,3)*.25<=bx)]])
            y=at(r,x)
            assert np.min(np.diff(y)[np.diff(x)>1.e-9])>0
            assert abs(at(r,0)[0]-r['theta'])<1e-6
            z=brentq(lambda dt:at(r,dt)[0]-30,a,bx) if y[0]<=30<=y[-1] else None
            p,v=orbit(r,[a,bx])
            assert np.min(v[:,2])>0
            last=(r['apex_step']-tau)/r['hz']
            orig=orbit(r,np.linspace(0,last,17)*r['hz'])[0]
            err=max(np.max(np.linalg.norm(orig-(p[t]+integrate(np.linspace(0,last,17)-u/r['hz'],v[t],.13)[0]),axis=1)) for t,u in enumerate((a,bx)))
            records=dict(case=k,dv=r['dv'],lo=y[0],at_ref=r['theta'],hi=y[-1],nominal=nom,tau0=tau,low_step=lo,high_step=hi,critical_ms=1000*z/r['hz'] if z is not None else '',D=r['dist_px'],dcost=r['dcost'],semigroup_error_m=err)
            th.append(records)
            fields.extend(dict(case=k,dv=r['dv'],dt=i,tau=i+tau,theta=u) for i,u in zip(support,at(r,support)))
        audit.extend(th)
        for d in [0,.15,.30,.45]:
            for e in [0,.003,.01,.03,.10,.30]:
                for timing,vals in [('fixed',[0.]),('half',[max(-.5,a),min(.5,bx)]),('full',[a,bx])]:
                    group=[r for r in pool if abs(r['dv'])<=d+1e-7 and r['dist_px']<=e+1e-7]
                    joint=np.array([at(r,vals) for r in group])
                    l,m=joint.min(),joint.max()
                    lab=dict(case=k,budget=d,epsilon=e,mode=timing,theta0=nom,lo=l,hi=m,cross=int(l<=30<m),n=len(group),width=m-l)
                    summary.append(lab)
        for r in pool:
            for threshold in [0.,.5,1.]:
                if abs(r['theta']-30)<threshold or (r['theta']>30)==(nom>30):continue
                N=len(b['uv'])
                norm=np.sqrt(N)*r['dist_px']
                pairs.append(dict(case=k,buffer=threshold,dv=r['dv'],D=r['dist_px'],theta=r['theta'],theta0=nom,n=N,fair_error=ndtr(-norm/.50)))
        for d in [.15,.30,.45]:
            subs=[r for r in th if abs(r['dv'])<=d+1e-6]
            aa=next(r for r in subs if r['dv']==0)
            tlo,thi=aa['lo'],aa['hi']
            vlo,vhi=min(r['at_ref'] for r in subs),max(r['at_ref']for r in subs)
            mlo,mhi=min(r['lo'] for r in subs),max(r['hi']for r in subs)
            common=dict(case=k,budget=d,nom=nom,tlo=tlo,thi=thi,vlo=vlo,vhi=vhi,lo=mlo,hi=mhi,T=int(tlo<=30<thi),V=int(vlo<=30<vhi),J=int(mlo<=30<mhi),dt_ms=aa['critical_ms'])
            full=next(r for r in read(P/'summary.csv') if r['case']==k and r['mode']=='support' and f(r,'limit')==d)
            sm.append(dict(**common,refit_lo=full['lo'],refit_hi=full['hi'],refit_maxdiff=max(abs(f(full,'lo')-mlo),abs(f(full,'hi')-mhi))))
            if d==.30:print(k,'T,V,J:',common['T'],common['V'],common['J'],'  ',*[round(v,3)for v in [nom,tlo,thi,vlo,vhi,mlo,mhi]],'ms:',common['dt_ms'])
    for p,q in [('surface',fields),('profiles',audit),('envelopes',summary),('pairs',pairs),('decisions',sm)]:save(p,q)
    main=lambda r:r['case'][0] in 'CM'
    print('Max 3D error',max(x['semigroup_error_m'] for x in audit))
    for d in [.15,.30,.45]:
        subset=[x for x in sm if main(x)and x['budget']==d]
        print(d, 'counts T,V,J',*[sum(r[c]for r in subset)for c in 'TVJ'],'max deviation from re-fit',max(u['refit_maxdiff']for u in subset))
    for k in ('C1','C2','C3'):
        print(k,min([p for p in pairs if p['case']==k and not p['buffer']],key=lambda x:abs(x['dv'])))
if __name__=='__main__': stats()
