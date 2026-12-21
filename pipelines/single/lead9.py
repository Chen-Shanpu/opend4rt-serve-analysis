from studio import *

START = 55
END = 185
COUNT = END + 1 - START
LEAD = 180


def original():
    cap = cv2.VideoCapture(
        str(Path(os.environ.get("SERVE_VIDEO", E / "input.mp4")).expanduser().resolve())
    )
    assert cap.get(cv2.CAP_PROP_FPS) == 30
    src = []
    for i in range(END + 1):
        ok, pic = cap.read()
        if i >= START:
            assert ok
            src.append(pic[214:958, :, ::-1].copy())
    cap.release()
    assert len(src) == COUNT
    for j, k in enumerate(ids):
        assert np.array_equal(src[int(k) - START], frame(j))
    return src


rgb = original()


def lead(t):
    k = int(round(t * 30))
    im = page()
    if k < COUNT:
        q = quad(960, 540, 1012)
        tile(im, rgb[k], q, 1, 0.52)
        return im
    a = k - COUNT
    # Bring the first measured sample forward as the continuous take docks at the left.
    z = sm(a, 0, 38)
    x, y = mix([960, 540], [523, 531], z)
    h = mix(1012, 844, z)
    q = quad(x, y, h)
    u = sm(a, 4, 29)
    rise = sm(a, 4, 17) * (1 - sm(a, 18, 34))
    if u < 1:
        tail = quad(x + rise * 143, y - rise * 19, h - rise * 53, 9 * rise)
        tile(im, rgb[-1], tail, 1 - sm(a, 17, 29), 0.52)
    if u > 0:
        q = quad(x - rise * 24, y + rise * 10, h, -6 * rise)
        tile(im, frame(0), q, sm(a, 4, 12), 0.52)
    area = A([142, 472, 396, 726])
    qa = frombox(area, q)
    b = sm(a, 24, 48)
    qb = mix(qa, plane([1334, 532], 708, 708), b)
    if b:

        def inset(tmp):
            links(tmp, qa, qb)
            tracebox(tmp, qa)
            tile(tmp, zoom(ids[0], area), qb, 1, 0.53)

        layer(im, sm(a, 24, 31), inset)
        a0 = sm(a, 32, 48)
        tag(im, x, 61, "原片第 %03d 帧" % ids[0], a0)
        title(im, [1334, 100], "抛球与击球", a0)
        label(im, [1334, 947], "局部放大", a0, 28, SL)
        ruler(im, 238, 784, 1000, 32, 0, a0)
        label(im, [518, 1040], "模型输入     01 / 32", a0, 25, SL)
    return im


if __name__ == "__main__":
    if "--render" not in sys.argv:
        check(
            lead,
            [0, 1.33, 1.66, 2.13, 3.02, 4.3, 4.7, 4.91, 5.19, 5.47, 5.76, 5.97],
            "lead9pre",
            484,
        )
    if "--render" in sys.argv:
        write(lead, 0, 6, "lead9")
