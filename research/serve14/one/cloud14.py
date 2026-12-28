import sys

sys.path.insert(0, "d4")
import hand_part
from viz import *

ROOT = D / "d4"


class Shot:
    def __init__(self, k, depth):
        src = np.load(ROOT / f"motion_{k}.npz")
        z = np.load(ROOT / f"model/{k}_surface.npz")
        self.pts = z["xyz"][..., [0, 2, 1]] * np.float32([1, 1, -1])
        self.pts[..., 1] -= depth
        self.frames = z["frames"]
        self.Z = depth
        self.xy = z["box"][:2]
        self.wh = z["box"][2:] - self.xy
        self.q = src["qi"]
        self.uv = src["uv"]
        h, w = self.pts.shape[1:3]
        uv = np.mgrid[:h, :w][::-1].transpose(1, 2, 0) / [w - 1, h - 1]
        self.grid = uv
        self.source = ((uv * 255 + 0.5) * self.wh / 256 + self.xy - 0.5).astype("f4")
        with np.load(ROOT / f"model/{k}_temporal.npz") as v:
            self.real = v["track_xyz_3d"][self.q, np.arange(len(self.q))][
                :, [0, 2, 1]
            ] * [1, 1, -1] - [0, depth, 0]
            self.track = (
                (v["track_uv_2d"][:, : len(self.q)] * 255 + 0.5) * self.wh / 256
                + self.xy
                - 0.5
            )

    @lru_cache(70)
    def colors(self, j):
        return (
            cv2.remap(rgb(self.frames[j]), self.source, None, cv2.INTER_LINEAR).astype(
                "f4"
            )
            / 255
        )

    def view(self, j):
        x, y = self.xy
        w, h = self.wh
        return rgb(self.frames[j])[y : y + h, x : x + w]

    def render(self, j, cam, dia, lift=1):
        p = self.pts[j]
        if lift < 1:
            q = cam.dist / cam.focal
            plane = np.zeros_like(p)
            plane[..., 0] = (self.grid[..., 0] - 0.5) * 1920 * q
            plane[..., 2] = (0.5 - self.grid[..., 1]) * 960 * q
            p = mix(plane, p, lift)
        gl.begin(cam)
        g = gl.Geo(p, gl.Z, self.colors(j).reshape(-1, 3))
        g.render(2, 1.0, 1.0, dia * cam.dist)
        g.release()
        return gl.finish()


e = Shot("e", 4.94)
s = Shot("s", 4.35)


def camicon(im, pos, w=75, c=INK, flip=False):
    # Perspective frame and camera centre
    pts = (
        A([[0, 0], [0.75, -0.38], [1, -0.27], [1, 0.3], [0.75, 0.40]])
        * [(-w if flip else w), w]
        + pos
    )
    line(im, pts[[1, 2, 3, 4, 1]], c, 3)
    for i in range(1, 5):
        line(im, pts[[0, i]], c, 2)
    dot(im, pts[0], 5, c)
    line(
        im,
        [
            pts[1] * 0.66 + pts[2] * 0.34,
            pts[1] + [w * 0.125, -0.072 * w],
            pts[1] * 0.25 + pts[2] * 0.75,
        ],
        c,
        2,
    )


def timebar(im, x0, x1, y, j, count=32):
    xx = np.linspace(x0, x1, count)
    line(im, [[x0, y], [x1, y]], LIGHT, 2)
    line(im, [[x0, y], [xx[j], y]], BLUE, 3)
    for i, x in enumerate(xx):
        dot(im, [x, y], 8 if i == j else 4, BLUE if i <= j else LIGHT)


def rawpic(im, j, where, detail=0, mark=0):
    a, b, c, d = where
    box = np.r_[e.xy, e.wh]
    if detail > 0:
        box = mix(box, np.r_[s.xy, s.wh], detail)
    sc = A([c - a, d - b]) / box[2:]
    mat = np.column_stack([np.diag(sc), sc * (0.5 - box[:2]) - 0.5])
    arr = cv2.warpAffine(
        rgb(int(e.frames[j])), mat, (round(c - a), round(d - b)), flags=cv2.INTER_CUBIC
    )
    im.paste(Image.fromarray(arr), (round(a), round(b)))

    def transform(pt):
        return (pt + 0.5 - box[:2]) * sc + [a, b]

    if mark > 0:
        top = transform(s.xy - 0.5)
        bot = transform(s.xy + s.wh - 0.5)

        def win(tmp):
            line(tmp, [top, [bot[0], top[1]], bot, [top[0], bot[1]], top], INK, 6)
            line(tmp, [top, [bot[0], top[1]], bot, [top[0], bot[1]], top], WHITE, 3)

        layer(im, win, mark)
    return transform


def keymap():
    return createcam(
        [
            (0, -90, 0, 4.94, 0, 0, 0, 2960, 960, 540),
            (1.15, -90, 0, 4.94, 0, 0, 0, 2960, 960, 540),
            (2.65, -80, 4, 5.46, 0, 0, 0.02, 2350, 940, 535),
            (4.45, -76, 5, 6.4, 0, 0, 0.02, 1650, 1325, 518),
            (7.2, -87, 2, 6.28, 0, 0, 0.05, 1710, 1325, 518),
            (10.8, -103, 5, 6.25, 0, 0, 0.055, 1680, 1324, 518),
            (12.95, -95, 3, 6.0, 0, 0, 0.01, 1700, 1310, 515),
        ]
    )


camera = keymap()


def start(t):
    if t <= 4.2:
        j = 14
    elif t <= 10.8:
        j = min(31, max(0, round(31 * (t - 4.2) / 6.6)))
    else:
        j = 14
    c = camera(t)
    im = e.render(j, c, 5.9 - 2.15 * sm(t, 1.6, 4.46), sm(t, 0.08, 1.54))
    if t < 0.97:
        src = page()
        paste(src, e.view(j), [0, 60, 1920, 1020])
        im = Image.blend(src, im, sm(t, 0.1, 0.96))
    heading(
        im, "OpenD4RT 逐帧重建动态场景", sm(t, 2.86, 3.49) * (1 - sm(t, 11.14, 11.67))
    )
    a = sm(t, 3.7, 4.21)
    sm(t, 10.8, 11.38)

    def overlay(tmp):
        rawpic(tmp, j, [58, 337, 750, 683], mark=sm(t, 10.95, 11.46))
        camicon(tmp, [222, 770], 67)
        label(tmp, [313, 770], f"原片    第 {e.frames[j]} 帧", 31, INK, "lm")
        label(tmp, [1330, 913], "第 17 帧相机坐标系     每帧 131,072 点", 29, SL)
        timebar(tmp, 80, 723, 873, j)
        label(tmp, [402, 936], f"模型输入    {j + 1} / 32", 27, SL)

    layer(im, overlay, a)
    if 4.2 < t < 4.48 or 10.8 < t < 11.14:
        k = 4.2 if t < 6 else 10.8
        old = start(k)
        im = Image.blend(old, im, sm(t, k, k + (0.28 if t < 6 else 0.34)))
    return im


ids = np.arange(8, 22)
assert np.array_equal(e.q, ids)


def detail(t):
    tau = sm(t, 11.55, 12.98)
    i = 14 if t < 13.1 else min(21, 8 + int((t - 13.1) * 14 / 5.43))
    im = page()
    heading(im, "沿原片球心查询局部点云", sm(t, 11.55, 12.16))
    rect = mix([58, 337, 750, 683], [104, 198, 754, 848], tau)
    trans = rawpic(im, i, rect, tau, window(t, 10.8, 12.63, 0.3))
    cam = gl.Cam(
        -90 - 7.8 * math.sin((t - 12.5) * 0.87), 3.6, 5.25, [0, 0, 0.0], 1550, 1378, 491
    )
    model = s.render(i, cam, 5.3)
    im.paste(model.crop((830, 130, 1920, 884)), (830, 130))
    a = sm(t, 12.6, 13.05)
    text(im, [1378, 917], "局部点云与同帧查询位置", a, 30)

    def show(tmp):
        ring(tmp, trans(s.uv[i - 8]), 26)
        ring(tmp, cam(s.real[i - 8]), 21)
        label(tmp, [430, 917], f"原片    第 {e.frames[i]} 帧", 30)

    layer(im, show, a)
    layer(im, lambda tmp: timebar(tmp, 117, 745, 992, i - 8, 14), sm(t, 13.3, 13.68))
    text(im, [1378, 990], f"球心查询    {i - 7} / 14", sm(t, 13.28, 13.6), 27, SL)
    if t < 12.34:
        im = Image.blend(start(min(t, 11.86)), im, sm(t, 11.55, 12.32))
    return im


def draw(t):
    if t < 11.55:
        return start(t)
    if 13.1 <= t < 13.4:
        return Image.blend(detail(13.09), detail(t), sm(t, 13.10, 13.4))
    if t < 18.65:
        return detail(t)
    return Image.blend(detail(18.63), hand_part.draw(0.25), sm(t, 18.65, 19.4))


if __name__ == "__main__":
    if "preview" in sys.argv:
        preview(draw, [12.96, 13.46, 14.4, 15.57, 17, 18.56], "d4/one/close")
    else:
        encode("d4/one/cloud14", draw, 19.4)
