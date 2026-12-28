from pathlib import Path
import numpy as np,csv,shutil,zipfile,io,subprocess,json,hashlib
P=Path(__file__).resolve().parent
O=P.parents[3]/'outputs'/'serve4b_4d'
v=O/'点云中的14点拟合与测角.mp4'
shutil.copyfile(P/'finale.mp4',v)
assert hashlib.sha256(v.read_bytes()).digest()==hashlib.sha256((P/'finale.mp4').read_bytes()).digest()
a=dict(np.load(P/'scene.npz'))
cam=a['basis'];K=a['reference_K']
def project(pt):
 t=(pt*a['rise']@cam.T+a['start'])@K.T
 return t[:,:2]/t[:,2:]
def table():
 i=io.StringIO()
 w=csv.writer(i)
 w.writerow(['原片帧号','动作步','原片u','原片v','观测射线位置X','观测射线位置Y','观测射线位置Z','拟合X','拟合Y','拟合Z','回投偏差_px'])
 er=np.linalg.norm(a['stabilized']-project(a['anchors']),axis=1)
 assert abs(np.sqrt(np.mean(er**2))-.311714864)<1.e-6
 assert np.max(abs(a['stabilized']-project(a['observed'])))<1.e-7
 for j,k in enumerate(a['query']):
  w.writerow([a['frames'][k],a['n'][j],*a['raw'][j],*a['observed'][j],*a['anchors'][j],er[j]])
 return i.getvalue().encode('utf-8-sig')
def ply():
 k=np.flatnonzero(a['frames']==17)[0]
 points=a['xyz'][k].reshape(-1,3)
 color=a['rgb'][k].reshape(-1,3)
 # Distinct layer for the track. Scene samples are untouched.
 tot=len(points)+len(a['path'])
 header=f"""ply
format binary_little_endian 1.0
comment F17 calibrated OpenD4RT surface and fitted 14-query flight
comment layer 0 registered RGB points, layer 1 trajectory
comment Origin release. Units of one toss rise, Z up
element vertex {tot}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
property uchar layer
end_header
"""
 d=np.empty(tot,dtype=[('p','<f4',(3,)),('c','u1',(3,)),('layer','u1')])
 d['p'][:len(points)]=points;d['c'][:len(points)]=color;d['layer'][:len(points)]=0
 d['p'][len(points):]=a['path'];d['c'][len(points):]=[12,89,141];d['layer'][len(points):]=1
 assert np.allclose(d['p'][len(points):],a['path'])
 return header.encode()+d.tobytes()
note="""# 4D 点云与三维回抛轨迹

scene.npz 的 32 帧场景和 14 点拟合轨迹共用相机配准后的坐标系。离手点是原点，X 轴向右，Y 轴沿水平视线远离相机，Z 轴竖直向上。单位为离手至最高点的上升高度。F17.ply 提供第 17 帧与整条轨迹的合并预览。layer=0 是场景，layer=1 是轨迹。

- xyz 和 rgb 按帧、行、列、通道排列。frames 为从 0 起的原片帧号。
- path 和 steps 是拟合曲线及相对第 17 帧的动作步。anchors 是 14 个观测时刻的曲线位置。observed 保留各自原片定位射线，纵深由重力模型约束。mask 标出按轨迹深度配准的球心采样区。
- 用第 9、10 帧掌区点云确定离手位置。在原生点云坐标中，以 14 条相机观测射线的重投影误差为目标求解自由飞行轨迹。发球人附近的点云与标定射线用于确定尺度。其余场景点保留模型光轴深度并按标定射线配准。
- 从离手点到最高点的三维连线相对竖直方向偏转 42.20°。14 点重投影均方根误差 0.31 像素，反映对单机位观测的拟合程度。纵深受相机标定和运动假设影响。
- 成片为平滑回放插值了相邻帧的三维点位置，拟合仅使用原始 14 个观测时刻。交互页保留 32 个时间切片。

在 Python 中使用 numpy.load('scene.npz') 读取。令 v = peak 后用 numpy.degrees(numpy.arctan2(numpy.linalg.norm(v[:2]),v[2])) 复核角度。
"""
f=O/'配准点云与14点轨迹.zip'
with zipfile.ZipFile(f,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
 z.writestr('说明.md',note)
 z.writestr('14点.csv',table())
 z.writestr('F17.ply',ply())
 z.write(P/'scene.npz','scene.npz')
 z.write(P/'audit/in_cloud.json','in_cloud.json')
with zipfile.ZipFile(f) as z:
 assert z.testzip()==None
 print(z.namelist(),f.stat().st_size,v.stat().st_size)

