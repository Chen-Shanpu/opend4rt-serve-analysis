from pathlib import Path
import numpy as np, json,cv2,subprocess,hashlib
from PIL import Image
D=Path(__file__).resolve().parent.parent.parent
O=D.parent.parent/'outputs'/'serve4b_4d'
dst=O/'OpenD4RT_四维点云与回抛轨迹.mp4'
def probe(p):
 return json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_chapters','-show_format','-show_data_hash','sha256','-of','json',p]))
seg=['d4/head','d4/net','d4/one/cloud14','hand','d4/stage/finale']
streams=[probe(x+'.mp4')['streams'][0] for x in seg]
sizes=[int(a['nb_frames']) for a in streams]
print('video segments',sizes,flush=True)
assert sizes==[390,570,582,315,693]
assert len(set(a['extradata_hash'] for a in streams))==1
s=np.cumsum([0]+sizes)
ch=[(0,'原速发球'),(123,'画面稳定'),(217,'相机标定'),(390,'OpenD4RT 时空编码'),(546,'构造球心查询'),(682,'交叉注意力'),(960,'逐帧重建动态场景'),(1307,'14 帧局部点云'),(1542,'定位离手时刻'),(1857,'动态点云与球心定位'),(2122,'点云中的 14 点拟合'),(2204,'回溯离手点'),(2300,'抛球轨迹回放'),(2390,'正侧面测角'),(s[-1],'')]
meta=';FFMETADATA1\ntitle=OpenD4RT_四维点云与回抛轨迹\n'
for (a,n),(b,_) in zip(ch,ch[1:]):
 meta+=f'[CHAPTER]\nTIMEBASE=1/30\nSTART={a}\nEND={b}\ntitle={n}\n'
Path('d4/stage/chapters.txt').write_text(meta,encoding='utf8')
Path('d4/stage/segments.txt').write_text(''.join(f"file '../../{x}.mp4'\nduration {n/30:.9f}\n" for x,n in zip(seg,sizes)))
subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-f','concat','-safe','0','-i','d4/stage/segments.txt','-i','d4/stage/chapters.txt','-i','input.mp4','-map','0:v:0','-map','2:a:0','-map_metadata','1','-map_chapters','1','-c:v','copy','-af','afade=t=out:st=2.95:d=0.175,apad=whole_dur=85.0','-c:a','aac','-b:a','144k','-movflags','+faststart',dst],check=True)
pr=probe(dst)
v=pr['streams'][0]
print(v['nb_frames'],v['duration'],v['avg_frame_rate'],v['width'],v['height'],len(pr['chapters']),dst.stat().st_size,flush=True)
assert (int(v['nb_frames']),v['avg_frame_rate'],v['width'],v['height'],len(pr['chapters']))==(2550,'30/1',1920,1080,len(ch)-1)
assert abs(float(v['duration'])-85.0)<.001
cap=cv2.VideoCapture('input.mp4')
proc=subprocess.Popen(['ffmpeg','-v','error','-xerror','-i',dst,'-vf','scale=576:324:flags=area','-fps_mode','passthrough','-f','rawvideo','-pix_fmt','bgr24','pipe:1'],stdout=subprocess.PIPE)
delta=[];errors=[];frames=[];sel=[0,17,37,112,276,426,519,592,758,871,1038,1156,1230,1358,1450,1521,1596,1759,1832,1904,1970,2016,2072,2142,2201,2251,2300,2341,2405,2521]
for i in range(s[-1]):
 buf=proc.stdout.read(576*324*3)
 assert len(buf)==576*324*3
 a=np.frombuffer(buf,np.uint8).reshape(324,576,3)
 assert a.std()>3
 delta.append(0 if not i else cv2.absdiff(a,last).mean())
 if i<=94:
  ok,img=cap.read();assert ok
  ref=cv2.resize(img[114:450,282:954],(576,288),interpolation=cv2.INTER_AREA)
  errors.append(cv2.absdiff(ref,a[18:306]).mean())
 if i in sel:frames.append(cv2.resize(a,(400,225),interpolation=cv2.INTER_AREA))
 if i in [2240,2514]:cv2.imwrite('d4/stage/s'+str(i)+'.png',a)
 last=a
assert not proc.stdout.read() and proc.wait()==0
cap.release()
delta=np.array(delta)
print('full decode OK. opening MAE',np.mean(errors),np.max(errors),'seams',delta[s[1:-1]],'top deltas',[(i,round(delta[i],2)) for i in np.argsort(-delta[95:])[:12]+95])
print('flashes',[i for i in range(96,s[-1]-2) if min(delta[i],delta[i+1])>max(4*(delta[i-1]+delta[i+2]),5)])
assert np.max(errors)<5
cv2.imwrite('d4/stage/video_proof.jpg',np.vstack([np.hstack(frames[i:i+5]) for i in range(0,30,5)]),[1,95])
Path('d4/stage/quality.json').write_text(json.dumps(dict(n=int(s[-1]),chapter_count=len(pr['chapters']),max_orig_error=max(errors),MAE=np.mean(errors),boundary_delta=delta[s[1:-1]].tolist(),sha256=hashlib.sha256(dst.read_bytes()).hexdigest()),indent=2))

