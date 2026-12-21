import numpy as np, cv2, json, subprocess as sp
from pathlib import Path

D = Path(__file__).resolve().parent


def probe(name):
    return json.loads(
        sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_data_hash",
                "sha256",
                "-show_streams",
                "-show_format",
                "-show_chapters",
                "-of",
                "json",
                name,
            ],
            cwd=D,
        )
    )


def ff(*args):
    return sp.check_output(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-y", *args], cwd=D
    )


seg = ["input7", "match7", "end7"]
videos = [probe(s + ".mp4")["streams"][0] for s in seg]
assert len(set(v["extradata_hash"] for v in videos)) == 1
sizes = [int(v["nb_frames"]) for v in videos]
print("frames", sizes)
assert sizes == [1500, 715, 891]
x = 435
w, a, b, e = map(int, np.cumsum([0] + sizes))
bound = [
    (0, "模型输入 · 近景与全景"),
    (192, "两路时空编码"),
    (x, "B 第 499 帧 · 球心查询"),
    (594, "交叉注意力与八层解码"),
    (823, "从球心查询到稠密点云"),
    (982, "动态点云插值 · 近景抬手"),
    (1173, "动态点云插值 · 全景抛球与击球"),
    (1360, "两路点云与逆深度"),
    (a, "跨机位特征匹配"),
    (a + 250, "点云配准与融合"),
    (a + 562, "球台尺度与空间坐标"),
    (b, "离手窗口 · A 488 与 B 493"),
    (b + 159, "三维球心轨迹"),
    (b + 272, "轨迹拟合与留出核对"),
    (b + 391, "离手点回推"),
    (b + 477, "近景手部点云"),
    (b + 583, "三维场景回放"),
    (b + 732, "离手点到最高点的连线与竖直方向的夹角"),
    (e, ""),
]
meta = ";FFMETADATA1\ntitle=OpenD4RT · 双机位发球重建\ncomment=A 451–492 · B 493–535 · B499 cross-attention · 64 input frames · bidirectional point interpolation for display only · 30 fps\n"
for (i, txt), (j, _) in zip(bound, bound[1:]):
    print("%d:%05.2f" % (i // 1800, i / 30 % 60), txt)
    meta += f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={round(i / 30 * 1000)}\nEND={round(j / 30 * 1000)}\ntitle={txt}\n"
(D / "meta7.txt").write_text(meta, encoding="utf8")
(D / "join7.txt").write_text(
    "".join(f"file '{k}.mp4'\nduration {n / 30:.9f}\n" for k, n in zip(seg, sizes)),
    encoding="utf8",
)
destination = D.parents[1] / "outputs"
destination.mkdir(exist_ok=True)
out = str(destination / "dual.mp4")
ff(
    "-f",
    "concat",
    "-safe",
    "0",
    "-i",
    "join7.txt",
    "-f",
    "ffmetadata",
    "-i",
    "meta7.txt",
    "-map",
    "0:v",
    "-map_metadata",
    "1",
    "-map_chapters",
    "1",
    "-c:v",
    "copy",
    "-movflags",
    "+faststart",
    out,
)
p = probe(out)
v = p["streams"][0]
print(
    v["width"],
    v["height"],
    v["duration"],
    v["nb_frames"],
    v["avg_frame_rate"],
    len(p["chapters"]),
    p["format"]["size"],
    flush=True,
)
assert int(v["nb_frames"]) == e and len(p["chapters"]) == len(bound) - 1
assert (
    v["avg_frame_rate"] == "30/1"
    and len(p["streams"]) == 2
    and abs(float(v["duration"]) - e / 30) < 0.001
)
p = sp.Popen(
    [
        "ffmpeg",
        "-v",
        "error",
        "-xerror",
        "-i",
        out,
        "-vf",
        "scale=336:189:flags=area",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-",
    ],
    cwd=D,
    stdout=sp.PIPE,
)
scenes = []
flux = []
last = None
pic = []
tstamps = [
    12,
    69,
    113,
    143,
    205,
    260,
    321,
    394,
    490,
    532,
    617,
    697,
    768,
    851,
    899,
    980,
    1077,
    1142,
    1258,
    1318,
    1413,
    1483,
    1568,
    1669,
    1789,
    1862,
    1925,
    2005,
    2063,
    2190,
    2301,
    2443,
    2542,
    2629,
    2735,
    2840,
    2911,
    2943,
    2980,
    3087,
]
for i in range(e):
    buf = p.stdout.read(336 * 189 * 3)
    assert len(buf) == 336 * 189 * 3
    frame = np.frombuffer(buf, np.uint8).reshape(189, 336, 3)
    if i in tstamps:
        pic.append(frame)
    if frame.std() < 3:
        raise ValueError(i)
    if i:
        flux.append(cv2.absdiff(frame, last).mean())
    last = frame
assert not p.stdout.read() and p.wait() == 0
cv2.imwrite(
    str(D / "proof7.jpg"),
    np.vstack([np.hstack(pic[j : j + 4]) for j in range(0, 40, 4)]),
    [1, 96],
)
flux = np.r_[0.0, flux]
print(
    "Top frame deltas >192",
    [(int(x), round(float(flux[x]), 2)) for x in np.argsort(-flux[192:])[:15] + 192],
)
for x in [192, 435, 810, 972, 1401, 1500, 1750, 2215, 2376, 2692, 2798]:
    print("seam", x, flux[x - 2 : x + 3].round(2))
print(
    "Isolated flashes",
    [
        (i, round(float(flux[i]), 2))
        for i in range(193, e - 2)
        if min(flux[i], flux[i + 1]) > max(4 * (flux[i - 1] + flux[i + 2]), 4)
    ],
)
print("Full decode passed")
