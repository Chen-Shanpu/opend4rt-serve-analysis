"""Recompute six development-set shots from archived numerical D4RT queries."""
import csv, json, sys
import numpy as np
from reconstruct import IDS,D,convert,write,read,digest,load_case
from timing import train,observe,predict,VARIANTS,MAIN
from ray_holdout import estimate

def dump_csv(file,rows):
    with (D/file).open('w',newline='',encoding='utf-8-sig')as out:
        w=csv.DictWriter(out,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def score(pred,labels,match):
    keys=list(pred)
    x=np.array([pred[k] for k in keys])
    y=np.array([labels[k] for k in keys])
    d=x-y
    z=np.abs(d)
    group=np.array([match[k] for k in keys])
    return dict(n=len(x),mae=z.mean(),maximum=z.max(),rmse=np.sqrt((d*d).mean()),
        match_mae=np.mean([z[group==g].mean() for g in sorted(set(group))]),
        median=np.median(z),under_one=int((z<1.).sum()),same_side=int(((x>30)==(y>30)).sum()))

def select(data,ids):
    return {k:data[k] for k in ids}

def pack(keys,obs,y,match,method):
    return train(select(obs,keys),select(y,keys),select(match,keys),method)

def evaluate(obs,y,match,group,cases):
    result={m:{} for m in (*VARIANTS,'nested')}
    folds={}
    actual={}
    for g in sorted(set(group.values())):
        test=[k for k in IDS if group[k]==g]
        dev=[k for k in IDS if k not in test]
        assert set(match[k]for k in test).isdisjoint(match[k]for k in dev)
        params={}
        inner_error={}
        for m in VARIANTS:
            # Choose parameters without giving the solver any withheld reading.
            weights=pack(dev,obs,y,match,m)
            params[m]=weights
            for k in test:
                c=obs[k]
                result[m][k]=c.angle(weights.get(c.mode,0),m)
                if m==MAIN:
                    x,z,A,h,r=cases[k]
                    sol,dt=predict(x,A,h,r,weights,c)
                    assert abs(sol['angle']-result[m][k])<.001
                    result[m][k]=sol['angle']
                    actual[k]=(sol,dt)
            # Nested audit: choose the variant by inner match validation.
            errors=[]
            for inner in sorted(set(match[k]for k in dev)):
                fit=[k for k in dev if match[k]!=inner]
                check=[k for k in dev if match[k]==inner]
                w=pack(fit,obs,y,match,m)
                errors.append(np.mean([abs(obs[k].angle(w.get(obs[k].mode,0),m)-y[k])for k in check]))
            inner_error[m]=np.mean(errors)
        best=min(inner_error,key=inner_error.get)
        for k in test:result['nested'][k]=result[best][k]
        folds[g]=dict(train=dev,holdout=test,params=params,nested_inner_match_mae=inner_error,choice=best)
    return result,folds,actual

def save_case(k,case,c,flight,delta):
    x,z,A,h,r=case
    key=D/f'clouds/{k}.npz'
    # Scene, table controls and person masks are cached. Never put modified
    # display-only hands back in the solver. Always replace all ballistic data.
    with np.load(key) as file:cloud=dict(file)
    np.testing.assert_allclose(cloud['points'],r['points'],atol=1.e-5)
    for field in ('path','path_step','registered','fitted','release','apex','angle','release_step','apex_step'):
        cloud[field]=flight[field]
    cloud.update(raw_release_step=c.t,raw_angle=c.base['angle'],time_adjustment=delta)
    np.savez_compressed(key,**cloud)
    out=estimate(x,z,A,flight['release_step'])
    np.savez_compressed(D/f'ray_check/{k}.npz',**out,uv=x['uv'],points=r['points'],
             network_centroid=r['network_centroid'],registered=flight['registered'],fitted=flight['fitted'])
    write(f'tracks/{k}.json',dict(id=k,registration=A.info,observed_release=h,
        calibration=dict(mode=c.mode,scale=c.scale,delta=delta),uncalibrated=c.base,
        flight=flight,frames=x['frames'],uv_holdout_rms=out['uv_rms_px']))
    np.savez_compressed(D/f'tracks/{k}.npz',**r)
    return out['uv_error_px']

def main():
    for folder in ('ray_check','tracks'):(D/folder).mkdir(exist_ok=True)
    cases={k:load_case(k) for k in IDS}
    obs={k:observe(x,A,h,r)for k,(x,z,A,h,r)in cases.items()}
    # Labels become available only after the optical response curves are built.
    ref={v['id']:v for v in csv.DictReader((D/'reference.csv').read_text('utf-8-sig').splitlines())if v['split']=='TTR'}
    assert ref.keys()==cases.keys()
    y={k:float(v['ttr'])for k,v in ref.items()}
    match={k:v['match_id']for k,v in ref.items()}
    event={k:'Macao' if match[k]=='lin' else 'Chengdu' for k in IDS}
    report={}
    all_results=[]
    for name,group in [('match',match),('event',event)]:
        scores,folds,flights=evaluate(obs,y,match,group,cases)
        metrics={m:score(v,y,match)for m,v in scores.items()}
        report[name]=dict(metrics=metrics,folds=folds)
        if name=='match':main_flights=flights
        else:event_flights=flights
        for m,v in scores.items():
            print(name,m,'MAE %.5f Max %.5f'%(metrics[m]['mae'],metrics[m]['maximum']),flush=True)
            for k in IDS:
                all_results.append(dict(split=name,variant=m,id=k,match=match[k],test_group=group[k],
                    prediction=v[k],TTR=y[k],abs_error=abs(v[k]-y[k])))
    dump_csv('variants.csv',all_results)
    write('validation.json',report)
    rows=[]
    errors=[]
    for k in IDS:
        c=obs[k]
        sol,delta=main_flights[k]
        angle=sol['angle']
        pix=save_case(k,cases[k],c,sol,delta)
        errors.extend(pix.tolist())
        rows.append(dict(id=k,player=ref[k]['server'],score=ref[k]['score'],match=match[k],event=event[k],
          TTR=y[k],v4=c.base['angle'],v5=angle,error=angle-y[k],abs_error=abs(angle-y[k]),
          same_side=bool((angle>30)==(y[k]>30)),event_holdout=event_flights[k][0]['angle'],
          event_abs_error=abs(event_flights[k][0]['angle']-y[k]),mode=c.mode,quality=c.scale,
          raw_release=c.t,effective_release=sol['release_step'],adjustment_steps=delta,
          adjustment_ms=1000*delta/sol['hz'],apex_step=sol['apex_step'],height_m=sol['height_m'],
          horizontal_m=sol['horizontal_m'],fit_px=sol['uv_rms_px'],holdout_px=np.sqrt(np.mean(pix**2))))
        print(k,'%.4f %+.4f'%(angle,angle-y[k]),flush=True)
    dump_csv('comparison.csv',rows)
    write('metrics.json',dict(main=MAIN,by_match=report['match']['metrics'][MAIN],by_event=report['event']['metrics'][MAIN],
        nested_by_match=report['match']['metrics']['nested'],baseline=report['match']['metrics']['v4'],
        held_exposures=len(errors),held_pixel_rms=np.sqrt(np.mean(np.square(errors))),held_pixel_max=max(errors)))
    # Freeze only after producing all cross-fitted predictions.
    write('frozen.json',dict(method=MAIN,fit_ids=IDS,params=pack(IDS,obs,y,match,MAIN),
        solver={s:digest(D/s)for s in ('timing.py','flight4.py','align4.py','toss.py','hand4.py')},
        usage='New matches only. Do not score the six development examples with this file.'))

if __name__=='__main__':main()
