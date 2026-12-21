from quiet7 import *
import narrative as n6, subframe6 as sub, reel6 as r6
import numpy as np

apply7(n6, sub, r6)
for mod in (tk, mo, cc, n6, sub, r6):
    mod.label = plotlabel
    mod.stamp = stamp7
origPCA = r6.pca6


@lru_cache(None)
def pca7(k, lvl):
    img, pc = origPCA(k, lvl)
    # Maintain the spatial orientation of the previous display and map intensity to one scale.
    val = pc @ np.array([0.2126, 0.7152, 0.0722])
    lo, hi = np.percentile(val, [2, 98])
    pic = tint(((val - lo) / max(hi - lo, 1.0e-8)).reshape(16, 16))
    return cv2.resize(pic, (512, 512), interpolation=cv2.INTER_NEAREST), pc


@lru_cache(None)
def feat7(k, n, l):
    x = n6.zdata[k][n][l].reshape(256, -1)
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-7)
    y = x - x.mean(0)
    w, v = np.linalg.eigh(y @ y.T)
    pc = v[:, -1]
    pc = pc if pc[np.argmax(abs(pc))] > 0 else -pc
    mn, mx = np.percentile(pc, [2, 98])
    img = tint(((pc - mn) / (mx - mn)).reshape(16, 16))
    # Undo the previous secondary tint before the renderer applies it.
    return cv2.resize(
        (img.astype(float) - [15, 21, 42]) / [0.76, 0.81, 0.74],
        (320, 320),
        interpolation=cv2.INTER_NEAREST,
    )


@lru_cache(None)
def vec7(k, name, l=-1, head=-1, n=40):
    d = n6.zdata[k][name]
    if l >= 0:
        d = d[l]
    if head >= 0:
        d = d[head]
    u = d.ravel().reshape(-1, n)
    md = np.median(u)
    return tint(
        0.5 + 0.48 * np.tanh((u - md) / (2.3 * np.percentile(abs(u - md), 60) + 1.0e-7))
    )


@lru_cache(None)
def heat7(l):
    z = n6.zdata["b"]["cross_attention"][l, 0, 512:768].reshape(16, 16)
    q = np.clip((np.log10(np.maximum(z, 1.0e-10)) + 8) / 7.2, 0, 1)
    pic = cv2.resize(r6.native6("b", 5), (992, 768), interpolation=cv2.INTER_CUBIC)
    val = cv2.resize(q, (992, 768), interpolation=cv2.INTER_NEAREST)[:, :, None]
    color = tint(val[:, :, 0])
    return np.uint8(pic * (0.63 - 0.44 * val) + color * (0.37 + 0.44 * val))


def lead7(im, p, c=white, width=2):
    pathdraw(im, p, TEXT, width + 2)
    pathdraw(im, p, white, width)


def waveform(im, ps, n, tone=TEXT):
    if len(ps) == 0:
        return
    coated(im, ps, BLUE, 4, 0, white)
    for p in ps[:-1]:
        f.dot(im, p, 5, TEXT, white, 1)
    circle(im, ps[-1], 17)
    f.dot(im, ps[-1], 4, white, TEXT, 1)


def header7(im, txt, a=1, x=960, y=74):
    txt = (
        txt.replace("球心查询    /    Query", "球心查询")
        .replace("交叉注意力    /    Cross-Attention", "交叉注意力")
        .replace("逐点查询    /    四维重建", "逐点查询与四维重建")
        .replace("OpenD4RT    /    时空编码", "OpenD4RT 时空编码")
        .replace("近景    /    掌上球心与抬手", "近景抬手")
        .replace("全景    /    抛球与击球", "全景抛球与击球")
    )
    plotlabel(im, [x, y], txt, a, 34, TEXT, "mm", True)


for m in (r6, sub, n6):
    m.vector_img = vec7
    m.pca6 = pca7
    m.feature = feat7
    m.heat6 = heat7
    m.lightstroke = lead7
    m.marker6 = circle
    m.head6 = header7
    m.draw_ribbons = waveform
r6.vec = lambda im, p, wh, key, a, t: n6.vec(im, p, wh, key, a, t, False)


def encode7(start, end, out):
    tk.frame = sub.reelSmooth
    tk.encode(start, end, out + ".mp4")


if __name__ == "__main__":
    import sys

    encode7(float(sys.argv[1]), float(sys.argv[2]), sys.argv[3])
