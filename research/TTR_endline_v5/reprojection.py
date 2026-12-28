"""Project the stored physical solution into the exact RGB exposure."""
import json, csv
from pathlib import Path
import numpy as np
def evidence_for_viewer(root,k,native,frames):
    meta=json.loads(native.read('meta.json'))[k]
    assert frames==meta['frames']
    case=json.loads((root/'cases'/f'{k}.json').read_text('utf8'))
    K,R,T=[np.array(case[n]) for n in ('K','R','T')]
    optical=json.loads((root/'exposure.json').read_text('utf8'))[k]
    duplicate=[a['frame'] for a in optical if a['duplicate']]
    def project(q):
        a=(q@R.T+T)@K.T
        return a[:,:2]/a[:,2:]
    with np.load(root/'clouds'/f'{k}.npz') as c,np.load(root/'ray_check'/f'{k}.npz')as loo:
        np.testing.assert_array_equal(c['point_frames'],case['frames'])
        np.testing.assert_array_equal(c['point_frames'],loo['frames'])
        np.testing.assert_allclose(c['fitted'],loo['fitted'],atol=1.e-5)
        assert not np.any(np.diag(loo['train_mask']))
        predicted=project(c['fitted'])
        obs=np.array(case['uv'])
        np.testing.assert_allclose(project(c['points']),obs,atol=1.e-5)
        err=np.linalg.norm(predicted-obs,axis=1)
        steps=c['step_ids'].tolist()
        hand=json.loads((root/'palm4.json').read_text('utf8'))[k]
        begin=max([a['frame']for a in hand if a['step']<float(c['release_step'])-1]or [hand[0]['frame']])
        net=np.linalg.norm(c['registered']-c['fitted'],axis=1)
        return dict(proof=dict(box=meta['xywh'],duplicate=duplicate,uv=obs.tolist(),pix=err.tolist(),begin=begin,
            path=project(c['path']).tolist(),fitted=predicted.tolist(),steps=steps,
            apex=float(c['apex_step']),start=float(c['release_step']),
            cv=loo['uv_pred'].tolist(),cvErr=loo['uv_error_px'].tolist(),
            rms=float(np.mean(err**2)**.5),cvRms=float(loo['uv_rms_px']),dist=net.tolist()),
            predicted=loo['predicted'].tolist())
if __name__=='__main__':
    import zipfile
    d=Path(__file__).resolve().parent
    rows=[]
    with zipfile.ZipFile(d/'native_crops.zip') as f:
        for file in sorted((d/'clouds').glob('*.npz')):
            k=file.stem
            with np.load(file)as c:
                p=evidence_for_viewer(d,k,f,c['frames'].tolist())['proof']
                for i,t in enumerate(c['point_frames']):
                    rows.append([k,int(t),p['steps'][i],*p['uv'][i],*p['fitted'][i],p['pix'][i],*p['cv'][i],p['cvErr'][i],p['dist'][i]])
    with (d/'reprojection.csv').open('w',newline='',encoding='utf-8-sig')as o:
        w=csv.writer(o)
        w.writerow('id,frame,step,ball_x,ball_y,fit_x,fit_y,err_px,held_x,held_y,held_err_px,shared_shift_residual_m'.split(','))
        w.writerows(rows)
    for i in [7,10,11]:
        v=np.array([row[i]for row in rows]);print(len(v),i,np.sqrt(np.mean(v*v)),np.max(v))
