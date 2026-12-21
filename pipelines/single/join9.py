from pathlib import Path
import cv2, json, numpy as np, subprocess as sp

D = Path(__file__).resolve().parent
O = D.parents[1] / "outputs"


def probe(p):
    return json.loads(
        sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-show_chapters",
                "-show_format",
                "-show_data_hash",
                "sha256",
                "-of",
                "json",
                p,
            ],
            cwd=D,
        )
    )


def ff(*args):
    sp.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-xerror", "-y", *args],
        cwd=D,
        check=True,
    )


def make(seg, chap, name, frames):
    v = [probe(k + ".mp4")["streams"][0] for k in seg]
    assert len(set(k["extradata_hash"] for k in v)) == 1
    n = [int(a["nb_frames"]) for a in v]
    assert sum(n) == frames, (n, frames)
    meta = ";FFMETADATA1\ntitle=OpenD4RT · 单机位抛球轨迹重建\ncomment=Native timing F055-185 at 30 fps. Single-camera projected angle from release to apex. 32 selected frames, eight decoder layers. Frame labels are zero-based.\n"
    for (at, title), (end, _) in zip(chap, chap[1:]):
        meta += f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={round(at * 1000)}\nEND={round(end * 1000)}\ntitle={title}\n"
    (D / "chap.txt").write_text(meta, encoding="utf8")
    (D / "clips.txt").write_text(
        "".join(f"file '{k}.mp4'\nduration {r / 30:.9f}\n" for k, r in zip(seg, n)),
        encoding="utf8",
    )
    O.mkdir(parents=True, exist_ok=True)
    out = O / (name + ".mp4")
    ff(
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        "clips.txt",
        "-f",
        "ffmetadata",
        "-i",
        "chap.txt",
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
    pr = probe(out)
    a = pr["streams"][0]
    print(
        seg,
        n,
        pr["format"]["size"],
        a["duration"],
        a["avg_frame_rate"],
        len(pr["chapters"]),
        flush=True,
    )
    assert (
        a["avg_frame_rate"] == "30/1"
        and int(a["nb_frames"]) == frames
        and float(a["duration"]) == frames / 30
        and len(pr["chapters"]) == len(chap) - 1
        and (a["width"], a["height"]) == (1920, 1080)
    )
    assert all(float(m["end_time"]) > float(m["start_time"]) for m in pr["chapters"])
    return out


def verify(out, n):
    w, h = 400, 225
    proc = sp.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-i",
            out,
            "-vf",
            f"scale={w}:{h}:flags=area",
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
    test = [
        0.1,
        1.97,
        4.12,
        7.9,
        9.13,
        12.66,
        15.16,
        16.85,
        18.06,
        19.34,
        21.89,
        24.73,
        26.34,
        27.55,
        30.23,
        31.77,
        33.22,
        34.84,
        36.67,
        39.56,
        41.88,
        44.22,
        45.8,
        47.89,
        49.76,
        51.88,
        53.16,
        54.92,
        56.22,
        57.3,
        58.66,
        59.63,
        61.16,
        62.42,
        64.93,
        66.14,
        67.21,
        68.48,
        69.98,
        70.87,
        71.94,
        72.84,
        74.44,
        77.25,
    ]
    idx = set(round(t * 30) + 180 for t in test) | {
        0,
        41,
        51,
        64,
        93,
        130,
        154,
        171,
        1316,
        1342,
        1358,
        1391,
    }
    diff = [0]
    shots = []
    last = None
    for i in range(n):
        buf = proc.stdout.read(w * h * 3)
        assert len(buf) == w * h * 3
        im = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        if i in idx:
            shots.append(im)
        if i:
            diff.append(cv2.absdiff(im, last).mean())
        if im.std() < 4:
            raise ValueError(i)
        last = im
    assert not proc.stdout.read() and proc.wait() == 0
    if n > 1200:
        cv2.imwrite(
            str(D / "proof9.jpg"),
            np.vstack([np.hstack(shots[j : j + 4]) for j in range(0, len(shots), 4)]),
            [1, 96],
        )
        diff = np.array(diff)
        print(
            "seams",
            [
                (i, diff[i - 1 : i + 2].round(2))
                for i in [131, 180, 930, 1165, 1419, 1751, 2130]
            ],
        )
        print(
            "deltas",
            [
                (round(i / 30, 2), round(diff[i], 2))
                for i in np.argsort(-diff[162:])[:12] + 162
            ],
        )
        print(
            "review",
            [
                (i, round(float(diff[i]), 1))
                for i in range(157, n - 2)
                if min(diff[i], diff[i + 1]) > max(4 * (diff[i - 1] + diff[i + 2]), 4)
            ],
        )
    print("decode", n, "OK")


if __name__ == "__main__":
    ch = [
        (0, "发球与接发球 · 原速"),
        (6, "模型输入与局部放大"),
        (11.45, "OpenD4RT 时空编码"),
        (17, "第 105 帧球心查询"),
        (22.38, "八层交叉注意力"),
        (31, "单机位动态点云"),
        (38.83, "边线与中线标定"),
        (47.3, "由球掌相对运动定位离手点"),
        (58.35, "球心与时间间隔"),
        (63.62, "轨迹拟合"),
        (66.84, "第 105、112 帧留出核验"),
        (71, "重建场景回放"),
        (76.46, "离手点至最高点的连线夹角"),
        (83.4, ""),
    ]
    out = make(["lead9", "net32", "world9", "end9"], ch, "single", 2502)
    verify(out, 2502)
    print(out)
