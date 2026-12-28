"""Project both fits into the underlying moving pixels for direct inspection."""
from pathlib import Path
import base64,json
import numpy as np
from reconstruct import D,read
from toss import integrate
from run import dump_csv
B=D/'macao'

def encoded(p):
    kind='jpeg' if p.suffix=='.jpg' else 'png'
    return 'data:image/'+kind+';base64,'+base64.b64encode(p.read_bytes()).decode()

def build():
    geo=np.load(B/'geometry.npz')
    src=read('macao/centers.json')
    x=read('macao/cases/M01.json')
    ev=read('macao/evidence/evidence.json')['W2full']
    angle=ev['review_deg']
    stamp=read('macao/evidence/times.json')
    result=read('macao/result.json')
    f=result['flight']
    original=read('macao/M01_prediction.json')['flight']
    K,R,T=[geo[k]for k in ['K','R','T']]
    clip={r['frame']:r for r in src['rows']}
    times=dict(zip(x['frames'],x['times']))
    packets=[]
    report=[]
    for j,warp in zip(geo['frame_ids'].tolist(),geo['homographies']):
        def project(xyz):
            q=((np.array(xyz)@R.T+T)@K.T)@np.linalg.inv(warp).T
            return (q[...,:2]/q[...,2:]).round(4).tolist()
        row=clip.get(j,{})
        step=times.get(row.get('duplicate_of') or j,j-15)
        data=dict(frame=j,source_time=stamp[j],step=step,used=j in x['frames'],
          dup=row.get('duplicate_of'),obs=row.get('uv'),r=row.get('radius_px',7.),
          image=encoded(B/'evidence'/f'{j:03d}.png'))
        for key,solution in [('fit',f),('old',original)]:
            sec=(step-solution['release_step'])/solution['hz']
            point=np.array(solution['release'])+integrate([sec],solution['velocity'],.13)[0][0]
            data[key]=dict(uv=project(point)if sec>=0 else None,path=project(solution['path']))
        if data['used']:
            d=np.subtract(data['fit']['uv'],data['obs'])
            data['err']=float(np.linalg.norm(d))
            report.append(dict(frame=j,time_s=stamp[j],step=step,u=data['obs'][0],v=data['obs'][1],
                fit_u=data['fit']['uv'][0],fit_v=data['fit']['uv'][1],delta_px=data['err']))
        packets.append(data)
    dump_csv('macao/native_projection.csv',report)
    payload=dict(frames=packets,angle=round(f['angle'],4),before=round(original['angle'],4),ttr=angle,
      shift=f['release_step']+15,peak=f['apex_step'],rms=float(np.sqrt(np.mean([row['delta_px']**2 for row in report]))),
      panel=encoded(B/'evidence/panel.png'),score=encoded(B/'evidence/score.jpg'))
    (B/'check.html').write_text((D/'review_template.html').read_text('utf8').replace('__DATA__',json.dumps(payload,separators=(',',':'))),'utf8')
    print('moving camera original coordinates',len(report),payload['rms'])

if __name__=='__main__':build()
