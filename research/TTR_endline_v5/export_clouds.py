"""Portable RGB PLY and CSV. Retain the distinction between observations and fit."""
import csv
from reconstruct import IDS,D,read
import numpy as np

def export(k):
    t=read(f'tracks/{k}.json'); f=t['flight']
    a=np.load(D/f'clouds/{k}.npz')
    times=np.array(a['step_ids'],float)
    obs=int(np.argmin(abs(times-f['apex_step'])))
    exposure=a['point_frames'][obs]
    idx=int(np.where(a['frames']==exposure)[0][0])
    scene=a['scene'][idx]; rgb=a['rgb'][idx]
    p=a['path']
    # One vertex per sample. All actual times are stored separately.
    blocks=[(scene,rgb,0), (a['points'],[162,84,44],1),(a['registered'],[2,135,118],2),
            (p,[34,82,156],3),(p[[0]],[245,176,44],4),(p[[50]],[207,45,42],5)]
    dt=np.dtype([('xyz','<f4',3),('rgb','u1',3),('kind','u1')])
    b=np.empty(sum(len(s)for s,c,j in blocks),dt)
    start=0
    for xyz,color,kind in blocks:
        r=b[start:start+len(xyz)]
        r['xyz']=xyz;r['rgb']=color;r['kind']=kind;start+=len(xyz)
    header=('ply\nformat binary_little_endian 1.0\ncomment metres, origin table centre, Z up\n'
            f'comment scene from original frame {exposure}, nearest observation to apex\n'
            'comment kind 0 scene 1 network 2 offset_corrected 3 fit 4 release 5 apex\n'
            f'element vertex {len(b)}\nproperty float x\nproperty float y\nproperty float z\n'
            'property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar kind\nend_header\n')
    (D/f'export/{k}.ply').write_bytes(header.encode('ascii')+b.tobytes())
    with (D/f'export/{k}.csv').open('w',encoding='utf-8-sig',newline='')as out:
        w=csv.writer(out)
        w.writerow(['kind','frame','step','seconds_after_release','x_m','y_m','z_m'])
        for name in ('points','registered','fitted'):
            for frame,step,xyz in zip(a['point_frames'],times,a[name]):
                w.writerow([name,frame,step,(step-f['release_step'])/f['hz'],*xyz])
        for i,(step,xyz)in enumerate(zip(a['path_step'],p)):
            kind='release' if i==0 else 'apex' if i==50 else 'path'
            w.writerow([kind,'',step,(step-f['release_step'])/f['hz'],*xyz])
    print(k,int(exposure),len(b))
if __name__=='__main__':
    (D/'export').mkdir(exist_ok=True)
    for k in IDS:export(k)

