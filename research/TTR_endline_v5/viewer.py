"""从 clouds/*.npz 和 reference.csv 打包离线查看器。运行 python -B viewer.py。"""
import argparse
import base64
import csv
import json
import math
import zipfile
from pathlib import Path

import numpy as np


def overview(scene, original, people, surface):
    """Frame all players and the table over the entire clip at one common scale."""
    if people is None:
        return {}
    subject = people > 0
    if surface is not None:
        subject |= surface > 0
    xyz = scene[subject]
    if original is not None:
        xyz = np.concatenate((xyz, original[subject]))
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    if len(xyz) == 0:
        return {}
    result = {}
    for name, az, el in (("all", .59, .42), ("top", 0., math.pi / 2)):
        c, s = math.cos(az), math.sin(az)
        u, v = math.sin(el), math.cos(el)
        projected = xyz @ np.array([[c, s, 0], [-s*u, c*u, v]]).T
        extremal = np.r_[projected.argmin(axis=0), projected.argmax(axis=0)]
        result[name] = dict(az=az, el=el, points=xyz[extremal].tolist())
    return result


def collect(file, reference, textures=None, native=None):
    """球心与端点保留原精度。仅场景云按每帧每轴做 16 位线性编码。"""
    with np.load(file, allow_pickle=False) as z:
        scene, colors = z["scene"], z["rgb"]
        original = z["uncorrected_scene"] if "uncorrected_scene" in z else None
        people = z["person_id"] if "person_id" in z else None
        floor = z["floor_mask"] if "floor_mask" in z else None
        rear = z["rear_mask"] if "rear_mask" in z else None
        surface = z["surface_mask"] if "surface_mask" in z else None
        shoes = z["shoe_counts"].reshape(-1).tolist() if "shoe_counts" in z else None
        frames = z["frames"].astype(int).tolist()
        observed_at = z["point_frames"].astype(int).tolist()
        extras = {k: z[k].astype(float).tolist() for k in ("points", "registered", "fitted", "path", "release", "apex")}
        angle = float(z["angle"].item())
        extras.update(rawAngle=float(z["raw_angle"]),dtime=float(z["time_adjustment"]))
    if scene.ndim != 3 or scene.shape[2] != 3 or colors.shape != scene.shape:
        raise ValueError(f"{file.name} 的 scene 和 rgb 应为 T × N × 3")
    if original is not None and original.shape != scene.shape:
        raise ValueError(f"{file.name} 的原始场景与校正场景形状不同")
    if any(layer is not None and layer.shape != scene.shape[:2] for layer in (people, floor, rear, surface)):
        raise ValueError(f"{file.name} 的场景掩码与点数不一致")
    if len(frames) != len(scene) or not frames or colors.dtype != np.uint8:
        raise ValueError(f"{file.name} 的帧数或 RGB 编码异常")
    if any(len(observed_at) != len(extras[key]) for key in ("points", "registered", "fitted")) or not extras["path"]:
        raise ValueError(f"{file.name} 的球心和帧号不对应或缺少轨迹")
    # The original calibrated camera is only used for a viewing preset.
    # Rotations and all overlays use exactly the same metric XYZ as the files.
    camera = None
    case = file.parent.parent / "cases" / (file.stem + ".json")
    if case.exists():
        cal = json.loads(case.read_text(encoding="utf-8-sig"))
        rot, trans = np.asarray(cal["R"]), np.asarray(cal["T"])
        campts = (scene if original is None else original)[0] @ rot.T + trans
        campts = campts[np.isfinite(campts).all(axis=1) & (campts[:, 2] > 0)]
        projected = campts[:, :2] / campts[:, 2:] * trans[2]
        lo, hi = projected.min(0), projected.max(0)
        camera = dict(R=cal["R"], T=cal["T"], span=(hi - lo).tolist(),
                      offset=((lo + hi) * .5).tolist())
        grid_file = file.parent.parent / "raw" / (file.stem + ".npz")
        if grid_file.exists() and scene.shape[1] == 128 * 64 and np.isfinite(scene).all():
            with np.load(grid_file) as raw:
                crop = raw["crop"].astype(float)
                grid = raw["grid"]
            v, u = np.mgrid[:64, :128]
            np.testing.assert_allclose((grid * 255 + .5) / 256,
                                       np.c_[(u.ravel()+.5)/128, (v.ravel()+.5)/64], atol=1e-6)
            K = np.array(cal["K"])
            xy = np.array([[0.,0.],[1.,0.],[0.,1.]]) * (crop[2:]-crop[:2]) + crop[:2] - .5
            rays = np.c_[xy, np.ones(3)] @ np.linalg.inv(K).T @ rot
            camera.update(eye=(-trans @ rot).tolist(),ray0=rays[0].tolist(),
                          du=(rays[1]-rays[0]).tolist(),dv=(rays[2]-rays[0]).tolist())
    evidence = {}
    if native:
        from reprojection import evidence_for_viewer
        evidence = evidence_for_viewer(file.parent.parent, file.stem, native, frames)
    arm_path=file.parent.parent/'contact'/(file.stem+'.npz')
    if arm_path.exists():
        with np.load(arm_path) as data:
            np.testing.assert_array_equal(data['frames'],frames)
            arm=np.c_[data['frame_index'],data['grid_index'],data['player'],data['xyz']]
    else:arm=None
    packets = []
    for t, (frame, xyz, rgb) in enumerate(zip(frames, scene, colors)):
        valid = np.isfinite(xyz).all(axis=1)
        xyz = xyz[valid].astype(float)
        old = xyz if original is None else original[t, valid].astype(float)
        if not np.isfinite(old).all():
            raise ValueError(f"{file.name} 的第 {frame} 帧存在无效原始坐标")
        # Share quantization bounds, so toggling the scene never moves unchanged points.
        both = np.vstack((xyz, old))
        minimum = both.min(axis=0) if len(xyz) else np.zeros(3)
        step = np.ptp(both, axis=0) / 65535 if len(xyz) else np.zeros(3)
        codes, prior = np.split(np.rint((both - minimum) / np.where(step > 0, step, 1)).astype("<u2"), 2)
        stream = codes.tobytes() + rgb[valid].tobytes()
        packet = dict(f=frame, lo=minimum.tolist(), step=step.tolist(),
                      n=len(xyz), raw=base64.b64encode(stream).decode("ascii"))
        if native:
            packet['native'] = base64.b64encode(native.read(f"{file.stem}/{t:02}.png")).decode('ascii')
        if arm is not None:
            rows=arm[arm[:,0]==t,1:]
            if len(rows): packet['arm']=rows.tolist()
        if camera and 'ray0' in camera:
            if people is not None:
                labels = np.ascontiguousarray(people[t,valid], dtype=np.uint8)
                assert labels.max() <= 15
                packed_ids = labels[::2] | (labels[1::2] << 4)
                packet["ids"] = base64.b64encode(packed_ids).decode("ascii")
            if textures:
                data = textures.read(f"{file.stem}/{t:02}.webp")
                packet["photo"] = base64.b64encode(data).decode("ascii")
        # Bit planes mark people, floor, table and barriers. Keep flags
        # separate from coordinate deltas, as the table may have static points.
        flags = np.zeros(len(xyz), dtype=np.uint8)
        if people is not None:
            flags[people[t, valid] > 0] |= 1
        if floor is not None:
            flags[floor[t, valid] > 0] |= 2
        if surface is not None:
            flags[surface[t, valid] > 0] |= 4
        if rear is not None:
            flags[rear[t, valid] > 0] |= 8
        if flags.any():
            masks = np.packbits(flags[None, :] & np.array([[1], [2], [4], [8]], "u1"),
                                axis=1, bitorder="little")
            packet["flags"] = base64.b64encode(masks.tobytes()).decode("ascii")
        index = np.flatnonzero(np.any(prior != codes, axis=1))
        if len(index) and (index[-1] > 65535 or 8 * len(index) >= prior.nbytes):
            packet["prior"] = base64.b64encode(prior.tobytes()).decode("ascii")
        elif len(index):
            records = np.empty((len(index), 8), dtype=np.uint8)
            records[:, :2] = index.astype("<u2").view("u1").reshape(-1, 2)
            records[:, 2:] = prior[index].view("u1").reshape(-1, 6)
            packet["delta"] = base64.b64encode(records.tobytes()).decode("ascii")
        packets.append(packet)
    return dict(
        id=file.stem, name=reference.get("server") or file.stem,
        score=reference.get("score", ""), split=reference.get("split", ""),
        ref=float(reference["ttr"]) if reference.get("ttr") else None,
        canRestore=original is not None, hasFloor=floor is not None, hasBackground=floor is not None or rear is not None,
        shoes=shoes, overview=overview(scene, original, people, surface),
        camera=camera, angle=angle, frames=packets, pointFrames=observed_at, **extras, **evidence,
    )


def build(source=Path("."), out=Path("viewer.html")):
    lookup = {}
    csv_path = source / "reference.csv"
    if csv_path.exists():
        with csv_path.open(encoding="utf-8-sig", newline="") as handle:
            lookup = {row["id"]: row for row in csv.DictReader(handle)}
    files = {p.stem: p for p in sorted((source / "clouds").glob("*.npz"))}
    if not files:
        raise SystemExit("未找到 clouds/*.npz，保留已有网页。")
    order = [k for k in lookup if k in files] + sorted(files.keys() - lookup.keys())
    from contextlib import ExitStack
    zip_path = source / 'viewer_textures.zip'
    helpers = Path(__file__).with_name("density.js").read_text("utf8")
    helpers += '\n' + Path(__file__).with_name("proof.js").read_text("utf8")
    with ExitStack() as stack:
        textures = stack.enter_context(zipfile.ZipFile(zip_path)) if zip_path.exists() else None
        proof_path = source / "native_crops.zip"
        native = stack.enter_context(zipfile.ZipFile(proof_path)) if proof_path.exists() else None
        out_file = stack.enter_context(out.open("w", encoding="utf-8", newline="\n"))
        out_file.write(HEAD)
        for i, key in enumerate(order):
            data = collect(files[key], lookup.get(key, {}), textures, native)
            blob = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            out_file.write((",\n" if i else "") + blob.replace("<", "\\u003c"))
        out_file.write(TAIL.replace("/* DENSITY */", helpers))
    print(f"{out}  ·  {len(files)} 个回合  ·  {out.stat().st_size / 1048576:.2f} MiB")


HEAD = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light">
<title>回抛角校准 · OpenD4RT v5</title>
<style>
:root{--text:#192c3b;--navy:#174d7a;--muted:#5e6e7b;--rule:#dce3e7;--teal:#007f74;--gold:#b36610;--pale:#f5f8fa;--mono:"Cascadia Mono",Consolas,monospace}
*{box-sizing:border-box}body{margin:0;background:white;color:var(--text);font:14px/1.52 "Segoe UI","Microsoft YaHei","PingFang SC","Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
button,select,input{font:inherit;cursor:pointer;color:inherit}button,select{border:1px solid var(--rule);border-radius:5px;background:white;min-height:34px;padding:5px 12px;transition:background .15s}
button:hover,select:hover{background:#eff4f7;border-color:#a7b6c2}button:disabled{opacity:.4;cursor:default}input{margin:0;accent-color:var(--navy)}
:focus-visible{outline:2px solid #1a7ab2;outline-offset:3px}
button[aria-pressed=true]{background:var(--navy);border-color:var(--navy);color:white}
header,nav,.row,.switch,.check,.ctrl,.legend,.metrics,.intro{display:flex;align-items:center}
main{width:min(1570px,100%);margin:auto;padding:0 clamp(13px,2.6vw,46px)}
header{justify-content:space-between;padding:20px 0 18px;gap:16px;flex-wrap:wrap}
.intro{gap:16px}h1{font-size:clamp(20px,1.72vw,28px);line-height:1.35;font-weight:650;margin:0;letter-spacing:.03em}
.brand{color:var(--muted);border-left:1px solid var(--rule);padding-left:16px;line-height:1.15}
.switch{gap:7px}.switch select{min-width:225px;font-size:15px;font-weight:600;padding-right:8px}
.switch button,.step{padding:4px 9px}svg{display:block;fill:none;stroke:currentColor;stroke-width:1.7;stroke-linejoin:round;stroke-linecap:round}
.layout{display:grid;grid-template-columns:minmax(0,1fr) clamp(307px,24vw,368px);border-block:1px solid var(--rule)}
.left{min-width:0;display:flex;flex-direction:column;padding-right:22px}
nav{justify-content:space-between;flex-wrap:wrap;gap:10px;padding:13px 0}
.views{display:flex;gap:5px;flex-wrap:wrap}
.reset{display:flex;align-items:center;gap:6px;color:var(--muted);border-color:transparent}
.stage{position:relative;min-height:355px;height:clamp(355px,calc(100svh - 325px),880px);flex:1 1 auto;overflow:hidden;background:#f6f8fa;isolation:isolate}
.stage canvas{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
#over{cursor:grab;touch-action:none;pointer-events:auto}#over:active{cursor:grabbing}
.stat{position:absolute;left:14px;top:12px;background:#fffffff2;border:1px solid var(--rule);border-radius:4px;padding:4px 10px;font-size:13px;pointer-events:none;max-width:calc(100% - 28px)}
.stat b{font:600 14px var(--mono);color:var(--navy)}.stat span{color:var(--muted);margin-left:10px}
.legend{gap:9px 14px;flex-wrap:wrap;padding:13px 0 15px;font-size:13px}.check{cursor:pointer;gap:7px;user-select:none}
.check input{width:15px;height:15px}.key{height:3px;width:17px;background:var(--navy);display:inline-block;vertical-align:middle}
.key.dot,.key.now{width:10px;height:10px;border-radius:50%;background:white;border:2px solid var(--teal)}
.key.now{background:#f9b14b;border-color:#874400}.key.cloud{background:radial-gradient(#718393 1.4px,transparent 1.65px);background-size:5px 5px;width:16px;height:11px}
.fade{margin-left:auto;display:flex;gap:8px;align-items:center;color:var(--muted)}.fade input{width:90px}
.ctrl{gap:8px;padding:15px 0 17px;border-top:1px solid var(--rule)}#play{font-size:14px;color:var(--navy);min-width:63px;font-weight:600}
.scrub{position:relative;flex:1;min-width:50px;margin:0 8px;height:35px;display:flex;align-items:center}
.scrub input{width:100%;position:relative;z-index:2}.ticks{position:absolute;inset:0 8px;pointer-events:none}.ticks i{height:5px;width:2px;bottom:0;background:var(--teal);position:absolute}
#pos{font:14px var(--mono);white-space:nowrap}.rate{font-size:12px;min-height:31px;padding:3px}
.side{border-left:1px solid var(--rule);padding:20px 0 18px 23px;min-width:0;display:flex;flex-direction:column}
.side h2,.coordtitle{font-size:15px;margin:0;font-weight:600}.metrics{margin:8px 0 5px;align-items:flex-end;justify-content:space-between;gap:6px}
.metrics em{display:block;color:var(--muted);font-size:13px;font-style:normal}.metrics strong{font-size:clamp(17px,1.5vw,23px);font-weight:600;line-height:1.65}
.metrics .large{font-size:clamp(31px,2.65vw,42px);line-height:1.13;letter-spacing:-.035em;font-weight:620;color:var(--navy)}
#plane{display:block;width:100%;height:clamp(143px,calc(100svh - 687px),275px);margin-block:8px}
.measure{font-size:13px;display:flex;justify-content:space-around;gap:5px;color:var(--muted)}.measure b{font-weight:600;color:var(--text);margin-left:3px}
hr{border:none;border-top:1px solid var(--rule);width:100%;margin:13px 0}
.coordtitle{display:flex;justify-content:space-between;align-items:baseline}.unit,.desc,footer{font-size:13px;font-weight:400;color:var(--muted)}
table{border-collapse:collapse;width:100%;font:14px/1.4 var(--mono);text-align:right;margin:6px 0 5px;white-space:nowrap}
td,th{padding:3px 1px}th{font-weight:500;color:var(--muted)}td:first-child,th:first-child{text-align:left;font:13px/1.5 "Segoe UI","Microsoft YaHei",sans-serif}
#cur td{color:var(--teal);font-weight:600}#raw td{color:#884773}#fit td{color:var(--navy)}
#fit td:first-child,#cur td:first-child,#raw td:first-child{font-weight:600}
#frameHeader{font:600 13px var(--mono);color:var(--navy)}
.key.raw,.key.fitted{width:10px;height:10px;background:#fff;border:2px solid #884773}
.key.fitted{transform:rotate(45deg);border-color:var(--navy);background:#d0e2f2}
#dist{min-height:21px;font-size:13px;margin:2px 0 4px;color:var(--muted)}
#dist b{color:var(--text);font-weight:600}
#guide,.sceneLine{margin:1px 0 6px;font-size:12px;color:var(--muted)}
.sceneLine{display:flex;gap:11px;align-items:center;border-top:1px solid var(--rule);padding-top:8px}
.sceneLine .check{white-space:nowrap;color:var(--ink)}
.sceneLine select{font-size:13px;min-height:29px;padding:3px 6px;font-weight:600;color:var(--navy)}
#sceneNote{display:grid;align-items:center;min-width:0}
#sceneNote::before,#sceneStatus{grid-area:1 / 1}
#sceneNote::before{content:attr(data-reserve);visibility:hidden}
[hidden]{display:none!important}
@media(max-width:600px){.sceneLine{flex-wrap:wrap;gap:6px 14px}#sceneNote{width:100%}}
#over{outline-offset:-2px}#reset{padding-inline:6px}
#plane{margin:4px 0}.modeTag{font-size:12px;color:var(--muted);font-weight:400;margin-left:9px}
@media(min-width:886px) and (max-height:796px){header{padding:13px 0}.side{padding-top:13px}.side hr{margin:9px 0}.legend{padding:9px 0}.ctrl{padding:9px 0 12px}.stage{height:clamp(345px,calc(100svh - 303px),550px)}footer{padding:8px 0}}
.desc{margin:0;line-height:1.72}.desc+.desc{margin-top:7px}
footer{display:flex;gap:8px;justify-content:space-between;flex-wrap:wrap;padding:12px 0}
#caseid{font-family:var(--mono)}
@media(max-width:1050px){.legend{gap:11px}.fade input{width:68px}.side{padding-left:15px}.left{padding-right:14px}.ctrl{gap:5px}.brand{font-size:13px}}
@media(max-width:885px){.layout{display:block}.side{border:0;border-top:1px solid var(--rule);padding:16px 0;display:grid;grid-template-columns:1fr 1fr;gap:24px}.side>hr{display:none}.left{padding-right:0}.stage{height:clamp(330px,48svh,620px);min-height:300px}.brand{display:none}.legend{gap:10px}#plane{height:175px}.switch select{min-width:205px}}
@media(max-width:638px){header{padding:13px 0;gap:11px}.intro,.switch{width:100%;justify-content:space-between}.brand{display:block;border:0;padding:0;font-size:12px}.switch select{flex:1;min-width:0}
nav{gap:3px;padding:10px 0}.views{gap:2px}nav button{font-size:12px;min-height:33px;padding:4px 5px}#reset{padding-inline:4px}.reset{gap:0}.reset span{display:none}.legend{gap:10px 12px}
.ctrl{flex-wrap:wrap;padding:9px 0}.scrub{flex-basis:100%;order:-1}.fade{margin-left:0}.rate{margin-left:auto}.side{display:block}.side>hr{display:block}.metrics{justify-content:start;gap:9vw}#plane{height:200px}td,th{font-size:15px}.stat{top:8px;left:8px}footer{padding-bottom:26px}}
.proof{margin-top:8px;border-top:1px solid var(--rule);padding-top:9px}
.proofHead{display:flex;align-items:center;justify-content:space-between;font-weight:600;font-size:13px;gap:4px}
.proofHead button{font-size:12px;min-height:24px;padding:2px 6px;color:var(--navy)}
#detail{display:block;width:100%;height:clamp(122px,19vh,192px);margin:6px 0;background:#f6f8fa}
#pix{font:12px/1.5 "Segoe UI","Microsoft YaHei",sans-serif;color:var(--muted);min-height:18px}
.legend{gap:7px 11px}.sceneLine{gap:8px}.views{gap:3px}.views button{padding-inline:9px}
.key.now{background:transparent}.guideDot{font-size:12px;color:var(--muted)}
#proofPanel{display:none;position:absolute;inset:0;width:100%;height:100%;background:#f6f8fa}
.evidenceOn #proofPanel{display:block}.evidenceOn .stat{display:none}
@media(min-width:886px){.side{padding-top:14px;padding-bottom:9px}.side hr{margin:8px 0}.side #plane{height:clamp(132px,18vh,203px)}#dist{margin:1px 0;min-height:18px}}
@media(max-width:1100px){.views button{padding-inline:5px}.sceneLine{flex-wrap:wrap}.sceneLine #sceneNote{width:100%}}
@media(max-width:638px){.views button{padding-inline:4px}.views{gap:3px}#detail{height:200px}}
</style>
</head>
<body>
<main>
<header>
 <div class="intro"><h1>发球轨迹与回抛角</h1><span class="brand">OpenD4RT v5 · 按比赛留出</span></div>
 <div class="switch">
  <button id="prior" aria-label="上一球"><svg width="16" height="16"><path d="M11 2L5 8l6 6"/></svg></button>
  <select id="cases" aria-label="选择发球回合"></select>
  <button id="next" aria-label="下一球"><svg width="16" height="16"><path d="M5 2l6 6-6 6"/></svg></button>
 </div>
</header>
<div class="layout">
 <section class="left" aria-label="点云和轨迹">
 <nav aria-label="三维视角">
  <div class="views"><button data-view="all">三维全景</button><button data-view="source" id="sourceView">底线机位</button><button id="proofView">原片核对</button><button data-view="close">球路放大</button><button data-view="true">测角平面</button><button data-view="top">俯视</button></div>
  <button class="reset" id="reset" title="重置视角" aria-label="重置视角"><svg width="17" height="17" viewBox="0 0 20 20"><path d="M3 3v6h6M3 8a7 7 0 1 1 .5 5"/></svg><span>重置</span></button>
 </nav>
 <div class="stage" id="stage">
   <canvas id="base"></canvas><canvas id="cloud"></canvas><canvas id="dense"></canvas>
   <canvas id="over" tabindex="0" aria-label="拖动旋转，滚轮缩放，按住 Shift 拖动平移，双击切换全景与球路"></canvas>
   <div class="stat"><b id="frame"></b><span id="info"></span></div>
   <canvas id="proofPanel" aria-label="当前原始画面与同帧轨迹投影对比"></canvas>
 </div>
 <div class="legend" aria-label="图层控制">
   <label class="check"><input type="checkbox" id="showCloud" checked>点云</label>
   <label class="check"><input type="checkbox" id="showPath" checked><i class="key"></i>拟合轨迹</label>
   <label class="check" title="registered · 只补偿整段共同偏差，仍有逐帧测距误差"><input type="checkbox" id="showPoints"><i class="key dot"></i>整段平移点</label>
   <label class="check" title="points · 多源深度在原片球心视线上的位置"><input type="checkbox" id="showRaw"><i class="key raw"></i>网络测距点</label>
   <label class="check" title="每次排除一个球心作为跟踪源和目标，使用其余球心预测这一帧"><input type="checkbox" id="showFitted"><i class="key fitted"></i>留一预测</label>
   <label class="check"><input type="checkbox" id="showTable" checked>球台轮廓</label>
   <label class="fade">不透明度<input type="range" min="0" max="100" value="94" id="fade"></label>
 </div>
 <div class="sceneLine" id="sceneLine" hidden>
   <select id="density" aria-label="显示密度" title="加密仅用于显示，原采样点和弹道保持不变">
     <option value="4" selected>加密显示 ×16</option>
     <option value="2">加密显示 ×4</option>
     <option value="1">原采样点</option>
   </select>
   <select id="sceneMode" aria-label="场景几何">
     <option value="corrected">校正场景</option>
     <option value="original">原始场景</option>
     <option id="floorOption" value="floor">仅还原地胶</option>
   </select>
   <label class="check" id="floorControl" title="显示地胶和远端挡板的采样点"><input id="showFloor" type="checkbox">场地背景</label>
   <label class="check" id="armControl" title="按离手点纵深约束手掌，不改变球路。关闭即可对照。"><input id="contact" type="checkbox" checked>掌球约束</label>
   <span id="sceneNote"><span id="sceneStatus"></span></span>
 </div>
 <div id="guide"></div>
 <div class="ctrl">
  <button id="play" title="从离手前播放至最后一个独立球心">播放</button>
  <label class="check guideDot"><input id="flightOnly" type="checkbox" checked>仅抛球</label>
  <button class="step" id="back" title="上一帧 ←" aria-label="上一帧"><svg width="16" height="16"><path d="M3 3v10M13 3L6 8l7 5z"/></svg></button>
  <button class="step" id="fwd" title="下一帧 →" aria-label="下一帧"><svg width="16" height="16"><path d="M13 3v10M3 3l7 5-7 5z"/></svg></button>
  <div class="scrub"><div class="ticks" id="ticks"></div><input id="slider" type="range" min="0" step="1" value="0" aria-label="选择点云帧"></div>
  <output id="pos" for="slider"></output>
  <select id="speed" class="rate" aria-label="回放速度"><option value="2">2 帧/秒</option><option value="6" selected>6 帧/秒</option><option value="12">12 帧/秒</option><option value="24">24 帧/秒</option></select>
 </div>
 </section>
 <aside class="side">
  <div>
    <h2>校准起点至最高点<span class="modeTag">等比例竖直剖面</span></h2>
    <div class="metrics"><div><em>校准后</em><strong class="large" id="angle"></strong></div><div><em id="origin">TTR</em><strong id="ref"></strong></div><div><em>绝对差</em><strong id="diff"></strong></div></div>
    <div id="baseAngle" style="font-size:13px;line-height:1.6;color:var(--muted)"></div>
    <canvas id="plane" aria-label="沿水平位移方向的竖直剖面，等比例显示回抛角"></canvas>
    <div class="measure"><span>水平位移 <b id="run"></b></span><span>上升高度 <b id="rise"></b></span></div>
  </div>
  <hr>
  <div>
    <h2 class="coordtitle">三维坐标<span class="unit"><span id="frameHeader"></span>　单位 m</span></h2>
    <table><thead><tr><th>位置</th><th>X</th><th>Y</th><th>Z</th></tr></thead>
     <tbody><tr id="from"></tr><tr id="to"></tr></tbody>
     <tbody style="border-top:1px solid #dce3e7"><tr id="cur"></tr><tr id="raw"></tr><tr id="fit"></tr></tbody>
    </table>
    <p id="dist"></p>
    <div class="proof" id="proofBox">
      <div class="proofHead">同帧原片<span id="nativeFrame"></span><button id="enlarge">放大核对</button></div>
      <canvas id="detail" aria-label="与当前点云严格同步的原片裁剪"></canvas>
      <div id="pix"></div>
    </div>
  </div>
 </aside>
</div>
<footer><span>拖动旋转 · 滚轮或双指缩放 · Shift 拖动平移 · ← → 逐帧 · 空格播放</span><span id="caseid"></span></footer>
</main>
<script>
"use strict";
const dataset = [
"""
TAIL = r"""
];

const $ = id => document.getElementById(id);
const navy='#174d7a',ink='#263b49',slate='#566d7b',teal='#007f74',gold='#a45805',white='#fff';
const TAU=2*Math.PI,clamp=(x,a,b)=>Math.max(a,Math.min(b,x)),deg=x=>x==null?'—':x.toFixed(2)+'°';
const diff=(p,q)=>p.map((v,i)=>v-q[i]),add=(p,q)=>p.map((v,i)=>v+q[i]),mul=(p,s)=>p.map(v=>s*v);
const dot=(p,q)=>p[0]*q[0]+p[1]*q[1]+p[2]*q[2];
const base=$('base').getContext('2d'),topLayer=$('over').getContext('2d'),paper=$('plane').getContext('2d');
let D,F,active,delta,run,axis,origin,cam,zoom,pan,az,el,mode='all',preset='all',moving=0,raf=0;
let w,h,dpr,S,R,U,N,visible=[],perspective=0,offset=[0,0],shift=[0,0],tableShift=0;
const layers=[
 {id:'showRaw',key:'points',color:'#884773',label:'网络测距点'},
 {id:'showFitted',key:'predicted',color:navy,label:'留一预测'},
 {id:'showPoints',key:'registered',color:teal,label:'整段平移点'}
];
const enabled=()=>layers.filter(l=>$(l.id).checked&&D[l.key]);
const displayed=()=>enabled().flatMap(l=>D[l.key]);
const table=[[-.7625,-1.37,0],[.7625,-1.37,0],[.7625,1.37,0],[-.7625,1.37,0]];
let cached;
function decode(frame){
 const geometry=D.canRestore?$('sceneMode').value:'corrected';
 const floor=D.hasBackground&&!(preset==='source'||$('showFloor').checked) ? 'hide' : 'show';
 const arm=!!(geometry!=='original'&&frame.arm&&$('contact').checked);
 if(cached&&cached.frame===frame&&cached.geometry===geometry&&cached.floor===floor&&cached.arm===arm)return cached;
 const bytes=Uint8Array.from(atob(frame.raw),ch=>ch.charCodeAt(0));
 const a=new DataView(bytes.buffer),p=new Float32Array(3*frame.n);
 for(let i=0;i<p.length;i++) p[i]=frame.lo[i%3]+frame.step[i%3]*a.getUint16(i*2,true);
 const flags=new Uint8Array(frame.n);
 if(frame.flags){
   const packed=atob(frame.flags),stride=Math.ceil(frame.n/8);
   for(let bit=0;bit<4;bit++)for(let i=0;i<frame.n;i++){
     if(packed.charCodeAt(stride*bit+(i>>3))&(1<<(i&7)))flags[i]|=1<<bit;
   }
 }
 if(geometry!=='corrected'&&(frame.delta||frame.prior)){
   const size=frame.delta?8:6;
   const d=new DataView(Uint8Array.from(atob(frame.delta||frame.prior),ch=>ch.charCodeAt(0)).buffer);
   for(let i=0;i<d.byteLength;i+=size){
     const j=frame.delta?d.getUint16(i,true):i/6;
     if(geometry==='original'||(geometry==='floor'&&(flags[j]&2))){
       for(let k=0;k<3;k++)p[3*j+k]=frame.lo[k]+frame.step[k]*d.getUint16(i+size-6+2*k,true);
     }
   }
 }
 const members=new Uint8Array(frame.n);
 if(arm)for(const [i,member,x,y,z]of frame.arm){
   p[3*i]=x;p[3*i+1]=y;p[3*i+2]=z;flags[i]=1;members[i]=member;
 }
 const rgb=bytes.subarray(6*frame.n);
 const grid={xyz:floor==='hide'?p.slice():p,rgb:floor==='hide'?rgb.slice():rgb,
             flags:floor==='hide'?flags.slice():flags};
 let n=frame.n;
 if(floor==='hide'){
   n=0;
   for(let j=0;j<frame.n;j++){
     if(flags[j]&10)continue;
     for(let k=0;k<3;k++){p[3*n+k]=p[3*j+k];rgb[3*n+k]=rgb[3*j+k]}
     flags[n++]=flags[j];
   }
 }
 return cached={frame,geometry,flags,floor,n,xyz:p.subarray(0,3*n),rgb:rgb.subarray(0,3*n),grid,arm,members};
}
/* DENSITY */
// Shared CPU/GPU projection. Use the calibrated perspective only for the original camera.
function spatial(){
 const c=$('cloud'),gl=c.getContext('webgl',{alpha:true,antialias:true,preserveDrawingBuffer:true});
 let buf;
 if(!gl){
   const ctx=c.getContext('2d');
   return function(frame,r){
     buf=decode(frame);
     ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
     let xy=[],a=buf.xyz,b=buf.rgb;
     for(let i=0;i<a.length;i+=3){
       const q=a.subarray(i,i+3),p=diff(q,cam),[x,y]=screen(q);
       if(x>-r && y>-r && x<w+r && y<h+r)xy.push([x,y,dot(p,N),i]);
     }
     xy.sort((x,y)=>x[2]-y[2]);
     for(const [x,y,z,i] of xy)circle(ctx,[x,y],r,'rgb('+b[i]+','+b[i+1]+','+b[i+2]+')');
   }
 }
 const prog=gl.createProgram();
 function shader(kind,source){
   const sh=gl.createShader(kind);gl.shaderSource(sh,source);gl.compileShader(sh);
   if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS))throw new Error(gl.getShaderInfoLog(sh));
   gl.attachShader(prog,sh);
 }
 shader(gl.VERTEX_SHADER,'attribute vec3 xyz,rgb;uniform vec3 eye,rightAxis,upAxis,normal,foreshorten;uniform vec2 move;uniform float sz;varying lowp vec3 col;void main(){vec3 p=xyz-eye;float k=1.-dot(foreshorten,p);gl_Position=vec4(vec2(dot(rightAxis,p),dot(upAxis,p))+move*k,-dot(normal,p),k);gl_PointSize=sz;col=rgb;}');
 shader(gl.FRAGMENT_SHADER,'precision mediump float;varying lowp vec3 col;void main(){float d=length(gl_PointCoord-.5);if(d>.5)discard;float a=1.-smoothstep(.36,.51,d);gl_FragColor=vec4(col*a,a);}');
 gl.linkProgram(prog);if(!gl.getProgramParameter(prog,gl.LINK_STATUS))throw new Error(gl.getProgramInfoLog(prog));
 gl.useProgram(prog);gl.clearColor(0,0,0,0);gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LEQUAL);
 gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
 const loc=k=>gl.getUniformLocation(prog,k),attrib={};
 for(const name of ['xyz','rgb']){
   const a=gl.getAttribLocation(prog,name);attrib[name]=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,attrib[name]);
   gl.enableVertexAttribArray(a);gl.vertexAttribPointer(a,3,name==='xyz'?gl.FLOAT:gl.UNSIGNED_BYTE,name==='rgb',0,0);
 }
 return function(frame,r){
   const current=decode(frame);
   if(current!==buf){
     buf=current;
     for(const name of ['xyz','rgb']){gl.bindBuffer(gl.ARRAY_BUFFER,attrib[name]);gl.bufferData(gl.ARRAY_BUFFER,buf[name],gl.DYNAMIC_DRAW)}
   }
   const depth=1+frame.lo.reduce((a,v,i)=>a+Math.abs(v-cam[i])+65535*frame.step[i],0);
   gl.viewport(0,0,c.width,c.height);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
   gl.uniform3fv(loc('eye'),cam);gl.uniform3fv(loc('rightAxis'),mul(R,2*S/w));gl.uniform3fv(loc('upAxis'),mul(U,2*S/h));
   gl.uniform3fv(loc('normal'),mul(N,.5/depth));gl.uniform3fv(loc('foreshorten'),mul(N,perspective));gl.uniform2f(loc('move'),2*shift[0]/w,-2*shift[1]/h);
   gl.uniform1f(loc('sz'),r*2*dpr);gl.drawArrays(gl.POINTS,0,buf.n);
 };
}
const drawCloud=spatial();
function line(ctx,points,color,width=1,dash=[]){
 if(points.length<2)return;
 ctx.beginPath();for(const [x,y] of points)ctx.lineTo(x,y);
 ctx.lineWidth=width;ctx.strokeStyle=color;ctx.setLineDash(dash);ctx.stroke();ctx.setLineDash([]);
}
function circle(ctx,p,r,fill,edge,width=1.5){
 ctx.beginPath();ctx.arc(p[0],p[1],r,0,TAU);ctx.fillStyle=fill;ctx.fill();
 if(edge){ctx.strokeStyle=edge;ctx.lineWidth=width;ctx.stroke()}
}
function text(ctx,str,p,color=ink,size=13,align='center',bold=false){
 ctx.font=(bold?'600 ':'')+size+'px "Segoe UI","Microsoft YaHei",sans-serif';
 ctx.textAlign=align;ctx.textBaseline='middle';ctx.strokeStyle='#ffffffed';ctx.lineWidth=3.7;
 ctx.strokeText(str,...p);ctx.fillStyle=color;ctx.fillText(str,...p);
}
function planeSize(ctx){
 const a=ctx.canvas,W=a.clientWidth,H=a.clientHeight;
 if(a.width!==Math.round(W*dpr)||a.height!==Math.round(H*dpr)){a.width=Math.round(W*dpr);a.height=Math.round(H*dpr)}
 ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,W,H);ctx.lineJoin=ctx.lineCap='round';
 return [W,H];
}
function bounds(objects){
 const x=objects.map(p=>p[0]),y=objects.map(p=>p[1]);
 return [Math.min(...x),Math.max(...x),Math.min(...y),Math.max(...y)];
}
function annotate(){
 const [W,H]=planeSize(paper),p=paper, A=D.release,B=D.apex;
 const coords=q=>[dot(diff(q,A),axis),q[2]-A[2]];
 const [l,r,b,t]=bounds([...D.path,...displayed(),A,B].map(coords));
 const sc=Math.min((W-85)/(r-l||1e-6),(H-43)/(t-b||1e-6));
 const xy=([x,y])=>[W/2+sc*(x-(l+r)/2),H/2-sc*(y-(b+t)/2)];
 const screen=q=>xy(coords(q)),a=screen(A),u=screen(B),v=[a[0],u[1]];
 const rad=clamp((a[1]-u[1])*.45,16,58),alpha=Math.atan2(run,delta[2]);
 const arc=Array.from({length:30},(_,i)=>[a[0]+rad*Math.sin(alpha*i/29),a[1]-rad*Math.cos(alpha*i/29)]);
 p.beginPath();p.moveTo(...a);for(const q of arc)p.lineTo(...q);p.closePath();p.fillStyle='#deebf4';p.fill();
 line(p,[[a[0],a[1]+7],[a[0],u[1]-8]],slate,1.4,[4,4]);line(p,[v,u],'#94a6b2',1.1,[3,4]);
 line(p,[a,u],slate,1.3);line(p,arc,navy,1.7);
 if($('showPath').checked)line(p,D.path.map(screen),navy,2.2);

 text(p,'θ',[a[0]-11,a[1]-rad],navy,16);
 for(const [q,label] of [[a,'离手'],[u,'最高点']])circle(p,q,4.3,navy,white,1.3);
 points(p,screen,2.6);
 text(p,'离手',[a[0]-10,a[1]],ink,12,'right');
 text(p,'最高点',[u[0],u[1]-13],ink,12);
}

function orient(){
 if(mode==='source'){
   const r=D.camera.R;
   // Start with the measured orientation, then orbit continuously about the view centre.
   const turn=([x,y,z])=>[x*Math.cos(az)-y*Math.sin(az),x*Math.sin(az)+y*Math.cos(az),z];
   R=turn(r[0]);const up=mul(turn(r[1]),-1),normal=mul(turn(r[2]),-1);
   U=add(mul(up,Math.cos(el)),mul(normal,Math.sin(el)));
   N=add(mul(up,-Math.sin(el)),mul(normal,Math.cos(el)));
   return;
 }
 R=[Math.cos(az),Math.sin(az),0];U=[-R[1]*Math.sin(el),R[0]*Math.sin(el),Math.cos(el)];
 N=[R[1]*Math.cos(el),-R[0]*Math.cos(el),Math.sin(el)];
}
function plain(p){const d=diff(p,cam),k=1-dot(d,N)*perspective;return [dot(d,R)/k,dot(d,U)/k]}
function screen(p){const [x,y]=plain(p);return [x*S+w/2+shift[0],-y*S+h/2+shift[1]]}
function view(which){
 if(which==='source'&&!D.camera)which='all';
 mode=preset=which;zoom=1;pan=[0,0];offset=[0,0];perspective=0;
 if(which==='source'){
   const T=D.camera.T;
   az=0;el=0;orient();perspective=1/T[2];
   cam=add(mul(R,-T[0]),mul(U,T[1]));
   origin=D.camera.span.slice();offset=D.camera.offset.slice();
 }else{
   const front=Math.atan2(axis[1],axis[0]),overview=D.overview[which];
   az=overview?overview.az:which==='true'?front:which==='top'?0:which==='all'?.59:front+.47;
   el=overview?overview.el:which==='true'?0:which==='top'?Math.PI/2:which==='all'?.42:.26;
   orient();
   visible=[...D.path,...displayed(),D.release,D.apex];
   if(which==='all'||which==='top'){
      visible.push(...table,...table.map(p=>add(p,[0,0,.62])));
      if(overview){
        // Common bounds from all frames and both reconstruction variants.
        visible.push(...overview.points);
      }else{
        const a=decode(F).xyz,samples=[];
        for(let i=0;i<a.length;i+=6)samples.push(a.subarray(i,i+3));
        if(samples.length)for(const unit of [R,U]){
          samples.sort((a,b)=>dot(a,unit)-dot(b,unit));
          visible.push(samples[Math.floor(samples.length*.01)],samples[Math.floor(samples.length*.99)]);
        }
      }
   }
   const mid=[0,1,2].map(i=>(Math.min(...visible.map(p=>p[i]))+Math.max(...visible.map(p=>p[i])))/2);
   cam=mid;const [l,r,b,t]=bounds(visible.map(plain));cam=add(add(cam,mul(R,(l+r)/2)),mul(U,(b+t)/2));
   const [L,H,B,T]=bounds(visible.map(plain));origin=[H-L,T-B];
   tableShift=dot(cam,R);
 }
 refresh();
}
function mark(ctx,q,layer,r,on){
 const [x,y]=q;
 if(layer.key==='points')r*=1.12;
 if(layer.key==='predicted')r*=1.14;
 const radius=r+(on?1.7:0);
 ctx.beginPath();
 if(layer.key==='registered')ctx.arc(x,y,radius,0,TAU);
 else if(layer.key==='points')ctx.rect(x-radius,y-radius,radius*2,radius*2);
 else{ctx.moveTo(x,y-radius-1);ctx.lineTo(x+radius+1,y);ctx.lineTo(x,y+radius+1);ctx.lineTo(x-radius-1,y);ctx.closePath()}
 ctx.strokeStyle=white;ctx.lineWidth=on?4:3.4;ctx.stroke();
 ctx.fillStyle=on?'#ffc057':layer.key==='fitted'?'#d0e2f2':white;ctx.fill();
 ctx.strokeStyle=layer.color;ctx.lineWidth=on?2:1.65;ctx.stroke();
}
function points(ctx,proj,r){
 const shown=enabled();
 if(active>=0&&$('showPoints').checked&&$('showRaw').checked){
   const seg=[proj(D.points[active]),proj(D.registered[active])];
   line(ctx,seg,white,2.7);line(ctx,seg,'#704f6e',1.2,[4,4]);
 }
 for(const l of shown)for(let i=0;i<D[l.key].length;i++)if(i!==active){
   mark(ctx,proj(D[l.key][i]),l,r,false);
 }
 if(active>=0)for(const l of shown)mark(ctx,proj(D[l.key][active]),l,r,true);
}
// Compare the wireframe against the actual projected samples. A shared CPU
// depth buffer keeps the WebGL and 2D fallback renderers in agreement.
let nearest;
function sceneDepth(radius){
 if(!nearest||nearest.length!==w*h)nearest=new Float32Array(w*h);
 nearest.fill(-Infinity);
 const {xyz:a,flags}=decode(F),cx=w/2+shift[0],cy=h/2+shift[1];
 const pitch=D.camera?D.camera.span[0]/Math.sqrt(2*Math.max(1,F.n)):0;
 const above=perspective ? cam[2]+N[2]/perspective>=0 : N[2]>=0;
 for(let i=0;i<a.length;i+=3){
   // From above, a point at or below the top cannot be on the segment
   // from the eye to a line at z >= 0. Allow for 16-bit scene quantization.
   if(above&&a[i+2]<=F.step[2])continue;
   const x=a[i]-cam[0],y=a[i+1]-cam[1],z=a[i+2]-cam[2];
   const depth=x*N[0]+y*N[1]+z*N[2],k=1-perspective*depth;
   if(k<=0)continue;
   const u=cx+(x*R[0]+y*R[1]+z*R[2])*S/k,v=cy-(x*U[0]+y*U[1]+z*U[2])*S/k;
   const f=flags[i/3],human=(f&1)!==0;
   // A person's samples cover approximately one image-grid cell. Include its
   // corners to avoid flickering gaps, without joining unrelated body parts.
   const r=human?Math.max(radius,Math.min(15,.82*pitch*S/k)):radius;
   if(u+r<0||v+r<0||u-r>=w||v-r>=h)continue;
   // The reference lines lie on the table surface. A small bias prevents
   // coplanar samples from fragmenting those lines.
   const d=depth-(human ? .004 : (f&4) ? .065 : .027);
   for(let j=Math.max(0,Math.ceil(v-r-.5)),end=Math.min(h-1,Math.floor(v+r-.5));j<=end;j++){
     const dx=Math.sqrt(Math.max(0,r*r-(j+.5-v)**2));
     const l=j*w+Math.max(0,Math.ceil(u-dx-.5)),right=j*w+Math.min(w-1,Math.floor(u+dx-.5));
     for(let q=l;q<=right;q++)if(nearest[q]<d)nearest[q]=d;
   }
 }
 return nearest;
}
function court(radius){
 const p=topLayer,depth=radius>0?sceneDepth(radius):null;
 const visibleAt=(x,y,z)=>!depth||x<0||x>=w||y<0||y>=h||depth[Math.floor(x)+w*Math.floor(y)]<=z;
 function wire(vertices,color,width,dash=[],halo=false){
   p.beginPath();
   for(let i=1;i<vertices.length;i++){
     const a=vertices[i-1],b=vertices[i],[x,y]=screen(a),[u,v]=screen(b);
     const za=dot(diff(a,cam),N),zb=dot(diff(b,cam),N);
     const ka=1-za*perspective,kb=1-zb*perspective;
     const n=depth?clamp(Math.ceil(Math.hypot(u-x,v-y)*1.5),1,24000):1;
     let drawing=false;
     for(let j=0;j<n;j++){
       // Perspective-correct depth at the midpoint of this subpixel interval.
       const t=(j+.5)/n,f=t*ka/((1-t)*kb+t*ka);
       const show=visibleAt(x+t*(u-x),y+t*(v-y),za+f*(zb-za));
       if(show!==drawing){
         if(show)p.moveTo(x+j*(u-x)/n,y+j*(v-y)/n);
         else p.lineTo(x+j*(u-x)/n,y+j*(v-y)/n);
         drawing=show;
       }
     }
     if(drawing)p.lineTo(u,v);
   }
   if(halo){p.strokeStyle='#ffffffcc';p.lineWidth=3;p.stroke()}
   p.strokeStyle=color;p.lineWidth=width;p.setLineDash(dash);p.stroke();p.setLineDash([]);
 }
 wire([...table,table[0]],'#627989',1.45,[],true);
 wire([[0,-1.37,0],[0,1.37,0]],'#a7b3be',1);
 wire([[-.7625,0,0],[.7625,0,0]],'#9faeb7',1,[3,4]);
 wire([[-.7625,0,0],[-.7625,0,.1525],[.7625,0,.1525],[.7625,0,0]],'#8b9eaa',1.25);
 for(const q of table){
   const xy=screen(q);
   if(visibleAt(...xy,dot(diff(q,cam),N)))circle(p,xy,2.5,'#758692',white,1);
 }
}
function compass(){
 const p=topLayer,x=55,y=h-54;
 const axes=['X','Y','Z'].map((label,i)=>({label,x:R[i],y:-U[i],z:N[i]})).sort((a,b)=>a.z-b.z);
 for(const a of axes){
   if(Math.hypot(a.x,a.y)<.1)continue;
   const color=a.label==='Z'?navy:'#526572';
   line(p,[[x,y],[x+a.x*29,y+a.y*29]],white,4);
   line(p,[[x,y],[x+a.x*29,y+a.y*29]],color,1.7);
   text(p,a.label,[x+a.x*40,y+a.y*40],color,12,'center',true);
 }
 circle(p,[x,y],3.3,ink,white,1);
 const scale=Math.min(94,w*.2)/S,exp=10**Math.floor(Math.log10(scale)),m=([5,2,1].find(a=>a<=scale/exp)||1)*exp;
 const L=w-m*S-20,Y=h-22;
 line(p,[[L,Y-5],[L,Y],[w-20,Y],[w-20,Y-5]],white,5);
 line(p,[[L,Y-5],[L,Y],[w-20,Y],[w-20,Y-5]],slate,1.7);
 text(p,m>=1?m+' m':m>=.01?Math.round(m*100)+' cm':Math.round(m*1000)+' mm',[L+m*S/2,Y-15],ink,12);
}
let labelScope='',placements={};
function track(useDepth){
 const p=topLayer,fit=D.path.map(screen),a=screen(D.release),b=screen(D.apex),radius=mode==='all'||mode==='top'||mode==='source'?3.2:4.2;
 if($('showPath').checked){
   const v=screen(add(D.release,[0,0,delta[2]]));
   if(el<1.52){
     line(p,[a,v,b],white,3);line(p,[a,v,b],slate,1.2,[4,4]);
     line(p,[a,b],white,3.1);line(p,[a,b],slate,1.3,[5,3]);
   }
   line(p,fit,white,5);line(p,fit,navy,2.6);
   circle(p,a,4.7,navy,white,1.5);circle(p,b,4.7,navy,white,1.5);
 }
 points(p,screen,radius);
 currentBall(p,screen);
 if(!$('showPath').checked)return;
 const occupied=[[0,0,Math.min(270,w-5),49],[0,h-92,97,h],[w-135,h-58,w,h]];
 const traces=fit.concat(displayed().map(screen));
 const scope=[D.id,mode,w,h,az,el,S,...shift,$('sceneMode').value,useDepth,enabled().map(l=>l.id)].join('|');
 if(scope!==labelScope){labelScope=scope;placements={}}
 function label(q,str,dy){
   if(q[0]<0||q[0]>w||q[1]<0||q[1]>h)return;
   let choice,score=Infinity;
   const half=str.length*7+3;
   for(const sign of [q[0]<w/2?-1:1,q[0]<w/2?1:-1])for(const off of [dy,0,-dy,dy*1.8]){
     const y=q[1]+off,x=q[0]+sign*(half+31);
     if(x-half<5||x+half>w-5||y<13||y>h-13)continue;
     const box=[x-half,y-11,x+half,y+11];
     const n=traces.filter(([a,b])=>a>box[0]-7&&a<box[2]+7&&b>box[1]-7&&b<box[3]+7).length;
     const collision=occupied.some(([l,t,r,b])=>l<box[2]&&r>box[0]&&t<box[3]&&b>box[1]);
     // Choose a quiet patch beside the trajectory. Hold the label still
     // through playback until the camera or the displayed layers change.
     let clutter=0;
     if(useDepth&&!placements[str]){
       for(let j=Math.ceil(box[1]);j<=box[3];j+=4)for(let i=Math.ceil(box[0]);i<=box[2];i+=4){
         if(nearest[i+j*w]>-Infinity)clutter++;
       }
     }
     const key=sign+'/'+off;
     const cost=n*5+(collision?1000:0)+(off===dy?0:1)+Math.min(4,.2*clutter)+(placements[str]===key?-4:0);
     if(cost<score){score=cost;choice=[x,y,box,sign,key]}
   }
   if(!choice||score>=1000)return;
   const [x,y,box,sign,key]=choice;occupied.push(box);placements[str]=key;
   const start=[q[0]+sign*6,q[1]+(y-q[1])*.15];
   const leader=[start,[x-sign*(half+10),y],[x-sign*half,y]];
   line(p,leader,white,3.8);line(p,leader,'#627986',1.2);text(p,str,[x,y],navy,14,'center',true);
 }
 label(b,'最高点',-26);label(a,'离手',23);
}
function render(){
 raf=0;dpr=Math.min(2,devicePixelRatio||1);
 [w,h]=planeSize(base);planeSize(topLayer);if(!w||!h)return;
 const canvas=$('cloud');if(canvas.width!==base.canvas.width||canvas.height!==base.canvas.height){canvas.width=base.canvas.width;canvas.height=base.canvas.height}
 orient();
 const source=mode==='source',wide=source||mode==='all'||mode==='top';
 const overview=D.overview[mode];
 const inset=source?Math.min(34,.075*w):overview?Math.min(118,w*.115):Math.min(125,w*.23);
 const scale=Math.min((w-inset)/Math.max(.01,origin[0]),(h-(wide?78:126))/Math.max(.01,origin[1]));
 S=zoom*scale;
 if(overview){
   // Use any spare space to keep the table centred without losing a player.
   const room=Math.max(0,(w-Math.min(48,.09*w))/scale-origin[0])/2;
   offset[0]=clamp(-tableShift,-room,room);
 }
 shift=[pan[0]-offset[0]*S,pan[1]-offset[1]*S];
 let radius=0;
 const dense=$('dense'),factor=D.camera?.ray0?Number($('density').value):1;
 const opacity=$('showCloud').checked?Number($('fade').value)/100*(wide?1:.49):0;
 dense.style.opacity=factor>1?opacity:0;
 canvas.style.opacity=factor===1?opacity:0;
 let layer;
 if($('showCloud').checked){
   const pitch=source?origin[0]*S/Math.sqrt(2*Math.max(F.n,1)):Math.sqrt(w*h/Math.max(F.n,1));
   radius=source?clamp(.52*pitch,1.25,7):clamp(pitch*.33,1.25,4.6)*clamp(Math.sqrt(S/230),.87,1.55);
   if(factor>1){
     const index=+$('slider').value;
     preparePhoto(F);preparePhoto(D.frames[index+1]);preparePhoto(D.frames[index+2]);
     layer=paintDense(F,factor);
   }else drawCloud(F,radius);
 }
 if($('showTable').checked)court(opacity>0?radius:0);
 const count=opacity>0?decode(F).n:0;
 const countLabel=count?(layer?'显示 '+layer.shown.toLocaleString('zh-CN')+' 点':count.toLocaleString('zh-CN')+' 个采样点'):'点云已隐藏';
 $('info').textContent=countLabel+' · '+(active<0?'此帧无球心':'球心 '+(active+1)+' / '+D.points.length);
 let guide='金环标出当前拟合球位。蓝线从离手延伸至最后一次清晰取点。';
 if(preset==='true')guide='沿水平位移与竖直轴构成的平面正投影，两个方向等比例。';
 if($('showPoints').checked||$('showRaw').checked)guide='网络测距存在逐帧纵深漂移。整段平移只能消除共同偏差。';
 if(!wide)guide+='　局部视图已淡化场景。';
 if(layer&&count)guide+='　'+count.toLocaleString('zh-CN')+' 个场景采样点，插值仅用于显示。';
 $('guide').textContent=guide;
 $('floorControl').hidden=!D.hasBackground||preset==='source';
 const method=!D.shoes?'':D.shoes.includes(0)?'站位取鞋底，遮挡时用深度头。':'站位取可见鞋底。';
 const explanation=method+'掌球约束只调整离手附近的手臂纵深。';
 $('armControl').hidden=!D.frames.some(f=>f.arm)||$('sceneMode').value==='original';
 $('sceneNote').dataset.reserve=explanation;
 $('sceneStatus').textContent=({
   corrected:explanation,
   original:'原始场景保留重建位置。切换场景不改变球心与弹道。',
   floor:'地胶采用原始位置，人物和球台保留校正位置。'
 })[$('sceneMode').value];
 if(F.f<=D.pointFrames.at(-1))track($('showTable').checked&&count>0);
 else $('guide').textContent='已过最后一次清晰取点，三维视图不外推球路。';
 compass();annotate();
 for(const el of document.querySelectorAll('[data-view]'))el.setAttribute('aria-pressed',el.dataset.view===preset?'true':'false');
 nativeView();
}
function refresh(){if(!raf)raf=requestAnimationFrame(render)}

function row(id,label,q){
 $(id).replaceChildren(...[label,...(q?q.map(v=>v.toFixed(3)):['—','—','—'])].map(val=>{
    const e=document.createElement('td');e.textContent=val;return e
 }));
}
function jump(i){
 i=clamp(i,0,D.frames.length-1);F=D.frames[i];active=D.pointFrames.indexOf(F.f);
 $('slider').value=i;$('frame').textContent='F'+F.f;
 $('pos').textContent=(i+1)+' / '+D.frames.length;
 $('back').disabled=i===0;$('fwd').disabled=i===D.frames.length-1;
 $('frameHeader').textContent='F'+F.f;
 row('cur','留一预测',D.predicted?.[active]);row('raw','网络测距',D.points[active]);row('fit','当前拟合',D.fitted[active]);
 const dist=$('dist');
 if(active<0)dist.textContent='本帧未参与球心拟合。';
 else{
   const error=Math.hypot(...diff(D.registered[active],D.fitted[active]));
   dist.innerHTML='整段平移后，测距点距曲线 <b>'+(100*error).toFixed(1)+' cm</b>';
 }
 refresh();
}
function pause(){clearInterval(moving);moving=0;$('play').textContent='播放'}
function play(){
 if(moving){pause();return}
 const [first,last]=$('flightOnly').checked?flightRange():[0,D.frames.length-1];
 if(freshPlay||+$('slider').value>=last||+$('slider').value<first)jump(first);
 freshPlay=false;
 $('play').textContent='暂停';
 moving=setInterval(()=>{jump(Number($('slider').value)+1);if(+$('slider').value>=last)pause()},1000/Number($('speed').value));
}
function step(d){pause();freshPlay=false;jump(Number($('slider').value)+d)}
function select(i){
 pause();freshPlay=true;i=(i+dataset.length)%dataset.length;D=dataset[i];$('cases').selectedIndex=i;
 delta=diff(D.apex,D.release);run=Math.hypot(delta[0],delta[1]);axis=run?[delta[0]/run,delta[1]/run,0]:[1,0,0];
 $('angle').textContent=deg(D.angle);$('ref').textContent=deg(D.ref);
 $('diff').textContent=D.ref==null?'—':deg(Math.abs(D.angle-D.ref));
 $('origin').textContent=D.split==='domestic'?'国内回放':D.split==='TTR'?'TTR':'参考值';
 $('run').textContent=(run*100).toFixed(1)+' cm';$('rise').textContent=(delta[2]*100).toFixed(1)+' cm';
 const cross=(D.angle>30)!==(D.ref>30);
 $('baseAngle').textContent='原始 '+deg(D.rawAngle)+'　'+(cross?'与 TTR 分处 30° 两侧':'校准 '+(D.dtime>0?'+':'')+D.dtime.toFixed(2)+' 帧');
 $('baseAngle').style.color=cross?'#93411b':'var(--muted)';
 $('caseid').textContent='ID '+D.id+'  ·  '+D.points.length+' 个重建球心';
 row('from','起点',D.release);row('to','最高点',D.apex);
 $('slider').max=D.frames.length-1;
 $('ticks').replaceChildren();
 let best=Infinity,target=0;
 D.frames.forEach((f,j)=>{
    const k=D.pointFrames.indexOf(f.f);if(k<0)return;
    const t=document.createElement('i');t.style.left=(100*j/Math.max(1,D.frames.length-1))+'%';$('ticks').append(t);
    const distance=Math.hypot(...diff(D.fitted[k],D.apex));
    if(distance<best){target=j;best=distance}
 });
 $('sceneLine').hidden=!D.canRestore;
 $('floorOption').hidden=!D.hasFloor;
 $('floorControl').hidden=!D.hasBackground;
 if(!D.canRestore||(!D.hasFloor&&$('sceneMode').value==='floor'))$('sceneMode').value='corrected';
 $('sourceView').hidden=!D.camera;jump(target);view(mode);
}
dataset.forEach((d,i)=>$('cases').add(new Option(String(i+1).padStart(2,'0')+'　'+d.name+(d.score?'　'+d.score.replace('-', '–'):'')+(d.split==='domestic'?'　国内':''),d.id)));
$('cases').onchange=()=>select($('cases').selectedIndex);
$('next').onclick=()=>select($('cases').selectedIndex+1);$('prior').onclick=()=>select($('cases').selectedIndex-1);
$('next').disabled=$('prior').disabled=dataset.length===1;
$('slider').oninput=()=>{pause();freshPlay=false;jump(+$('slider').value)};
$('flightOnly').onchange=()=>{pause();freshPlay=true};
$('play').onclick=play;$('back').onclick=()=>step(-1);$('fwd').onclick=()=>step(1);
$('speed').onchange=()=>{if(moving){pause();play()}};
$('reset').onclick=()=>view(mode);
$('sceneMode').onchange=()=>{
 if($('sceneMode').value==='floor')$('showFloor').checked=true;
 refresh();
};
$('showFloor').oninput=refresh;
$('contact').oninput=refresh;
$('density').onchange=refresh;
for(const e of document.querySelectorAll('[data-view]'))e.onclick=()=>{inspect=false;view(e.dataset.view)};
for(const e of document.querySelectorAll('.legend input'))e.oninput=()=>{
 $('fade').disabled=!$('showCloud').checked;
 if(preset&&zoom===1&&(mode==='true'||mode==='close')&&layers.some(l=>e.id===l.id))view(mode);
 else refresh();
};
const surface=$('over'),hands=new Map();
function magnify(mult,clientX,clientY){
 const box=surface.getBoundingClientRect(),before=zoom;
 zoom=clamp(zoom*mult,.15,24);
 const x=clientX-box.left-w/2,y=clientY-box.top-h/2;
 pan=[x-(x-pan[0])*zoom/before,y-(y-pan[1])*zoom/before];refresh();
}
surface.onwheel=e=>{e.preventDefault();magnify(Math.exp(-clamp(e.deltaY,-150,150)*.002),e.clientX,e.clientY)};
surface.oncontextmenu=e=>e.preventDefault();
surface.ondblclick=()=>view(mode==='all'||mode==='source'?'close':'source');
surface.onpointerdown=e=>{surface.setPointerCapture(e.pointerId);hands.set(e.pointerId,[e.clientX,e.clientY])};
surface.onpointermove=e=>{
 if(!hands.has(e.pointerId))return;
 const p=hands.get(e.pointerId),dx=e.clientX-p[0],dy=e.clientY-p[1];
 if(hands.size>1){
   const q=[...hands.values()].find(x=>x!==p);
   const old=Math.hypot(p[0]-q[0],p[1]-q[1]),distance=Math.hypot(e.clientX-q[0],e.clientY-q[1]);
   if(old>3&&distance>3)magnify(distance/old,(p[0]+q[0])/2,(p[1]+q[1])/2);
   pan[0]+=dx/2;pan[1]+=dy/2;
 }else if(e.shiftKey||e.buttons===2||e.buttons===4){pan[0]+=dx;pan[1]+=dy}
 else{az+=dx*.007;el=clamp(el+dy*.006,-Math.PI/2,Math.PI/2);preset=''}
 hands.set(e.pointerId,[e.clientX,e.clientY]);refresh();
};
surface.onlostpointercapture=surface.onpointercancel=surface.onpointerup=e=>hands.delete(e.pointerId);
addEventListener('keydown',e=>{
 if(e.altKey||e.metaKey||e.ctrlKey||e.target.matches('select,input:not(#slider)'))return;
 if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();step(e.key==='ArrowLeft'?-1:1)}
 if(e.code==='Space'&&!e.target.matches('button')&&!e.repeat){e.preventDefault();play()}
});
document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});
new ResizeObserver(refresh).observe($('stage'));
addEventListener('resize',refresh);mode='all';select(0);
</script>
</body></html>
"""


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--source", type=Path, default=Path("."))
    args.add_argument("--output", type=Path, default=Path("viewer.html"))
    opts = args.parse_args()
    build(opts.source, opts.output)

