from pathlib import Path
import cv2,json,numpy as np
D=Path(__file__).resolve().parent
data=json.loads((D.parent/'data4.json').read_text())
ids=np.array([0,2,3,4,5,6,8,9,10,12,13,14,15,16,17,19,20,21,22,23,24,26,28,29,30,31,32,33,34,35,36,37])
assert len(ids)==32 and ids[14]==17
all_images=[cv2.imread(str(D.parent/f'frames/{i:03}.png'))[:,:,::-1].copy() for i in ids]
uv=np.array(data['raw']); qi=np.array([list(ids).index(x) for x in data['frames']])
for k,box in dict(e=[282,114,954,450],l=[382,184,718,408],m=[442,222,626,374],s=[474,248,570,344]).items():
 x,y,u,v=box;w=u-x;h=v-y
 arr=np.stack([cv2.resize(i[y:v,x:u],(256,256),interpolation=cv2.INTER_AREA if w>=256 and h>=256 else cv2.INTER_CUBIC) for i in all_images])
 norm=((uv+.5-box[:2])*256/[w,h]-.5)/255
 assert norm.min()>0 and norm.max()<1
 np.savez_compressed(D/f'motion_{k}.npz',frame_ids=ids,pts_s=ids/30.,video_rgb=arr,crop_xyxy=box,native_aspect_ratio=w/h,uv=uv,quv=norm,qi=qi)
 print(k,qi,box,arr.shape)
old=D.parent.parent/'e8'/'model'
q=(old/'q_e.py').read_text().replace("('e',105,14)","('e',17,14)")
(D/'q_e.py').write_text(q)
code=(old/'motion_e.py').read_text().replace("[('e',320,412,14)]","[(tag,512,256,14) for tag in ('s','m','l','e')]")
code=code.replace("  for i in range(32):\n   r=query(uv,i,i,ref)","  print('temporal',k,flush=True)\n  if k!='e':continue\n  for i in range(32):\n   r=query(uv,i,i,ref)")
(D/'motion_e.py').write_text(code)
(D/'run_e.py').write_text((old/'run_e.py').read_text())

