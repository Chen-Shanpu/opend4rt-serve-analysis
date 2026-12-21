from pathlib import Path
import numpy as np
import cv2
from scipy.special import ndtr
from scipy.optimize import least_squares

D = Path(__file__).resolve().parent
import os

V = Path(os.environ.get("SERVE_VIDEO", D.parent / "input.mp4")).expanduser().resolve()


def read(i0=85, i1=120):
    v = cv2.VideoCapture(str(V))
    v.set(1, i0)
    a = [v.read()[1] for _ in range(i0, i1 + 1)]
    v.release()
    return np.array(a, dtype=np.uint8)


def gray(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def estimate_drift(pics, start=85):
    ref = gray(pics[100 - start])
    # Only background and table structure, excluding the servers' arms and shoes.
    mask = np.zeros_like(ref)
    for x, y, r, b in [
        (55, 523, 112, 571),
        (96, 435, 115, 699),
        (105, 431, 349, 464),
        (96, 681, 171, 722),
        (303, 457, 310, 513),
        (115, 523, 293, 536),
        (492, 440, 515, 519),
        (115, 724, 189, 855),
    ]:
        mask[y:b, x:r] = 255
    out = []
    for i, p in enumerate(pics, start):
        cc, M = cv2.findTransformECC(
            ref,
            gray(p),
            np.float32([[1, 0, 0], [0, 1, 0]]),
            cv2.MOTION_TRANSLATION,
            (3, 80, 1e-6),
            mask,
            5,
        )
        out.append([i, cc, *M[:, 2]])
    return np.array(out)


def stripe(img, x, y, w, hori=False, mode="wide", step=1):
    # Fit a Gaussian point spread function integrated over the observed white strip.
    # The two shoulders have separate intensities. The outer edge is not assumed to coincide
    # with the maximum intensity, which is biased in the presence of asymmetric backgrounds.
    radius = max(7, round(w / 2 + 7))
    row, col, plane = (x, y, img.T) if hori else (y, x, img)
    xx = np.arange(round(col) - radius, round(col) + radius + 1)
    profile = plane[int(row) - step : int(row) + step + 1, xx].mean(0)
    peak = profile[radius - 3 : radius + 4].max()
    if peak < 78:
        return None
    a, b = profile[:3].mean(), profile[-3:].mean()

    def res(par):
        c, ww, s, l, h, r = par
        pred = (
            l
            + (h - l) * ndtr((xx - c + ww / 2) / s)
            + (r - h) * ndtr((xx - c - ww / 2) / s)
        )
        extra = [(l - a) * 0.67, (r - b) * 0.67]
        if mode == "wide":
            extra.extend([(s - 1.2) * 9, (h - 248) * 0.18])
        if mode == "narrow":
            extra.extend([(s - 1.18) * 12, (ww - w) * 26, (h - 248) * 0.15])
        if mode == "soft":
            extra.extend([(s - 1.22) * 10, (ww - w) * 10])
        return np.r_[pred - profile, extra]

    p = [col, w, 1.15, a, max(peak, 240), b]
    lo = [col - 3.8, max(0.5, w - 2), 0.60, 0, 70, 0]
    hi = [col + 3.8, w + 2.3, 2.6, 255, 285, 255]
    r = least_squares(
        res, p, bounds=(lo, hi), loss="soft_l1", f_scale=7, ftol=1e-6, xtol=1e-7
    )
    c, ww, s, l, h, r = r.x
    rms = np.sqrt(np.mean(res([c, ww, s, l, h, r])[: len(xx)] ** 2))
    return np.array([row, c, ww, s, l, h, r, rms])


def extract(img):
    data = {
        k: []
        for k in (
            "left",
            "right",
            "centre",
            "far",
            "near",
            "net",
            "netpole_l",
            "netpole_r",
            "fascia_l",
            "fascia_r",
        )
    }
    for i in range(449, 695, 3):
        if 522 <= i <= 579:
            continue
        for n, x, w in [
            ("left", 108.4 - 0.032 * (i - 440), 5.5),
            ("right", 500.4 + 0.043 * (i - 440), 5.5),
            ("centre", 304.57 + 0.005 * (i - 440), 1.7),
        ]:
            row = stripe(img, x, i, w, mode="soft" if n == "centre" else "wide")
            if row is not None:
                data[n].append(row)
    for i in range(117, 494, 3):
        if abs(i - 305) < 9:
            continue
        for n, y, w in [
            ("far", 441.6 + 0.005 * (i - 305), 1.82),
            ("near", 700.2 + 0.005 * (i - 305), 2.0),
            ("net", 530.4 + 0.005 * (i - 305), 2.3),
        ]:
            row = stripe(img, i, y, w, True, "soft" if n == "net" else "narrow")
            if row is not None:
                data[n].append(row)
    # Dark net posts and apron against a brighter floor.
    for i in range(534, 560, 2):
        for n, x in [("netpole_l", 67.0), ("netpole_r", 543.0)]:
            row = stripe(255 - img, x, i, 13.2, mode="wide")
            if row is not None:
                data[n].append(row)
    return {k: np.array(v) for k, v in data.items() if len(v)}


def good(k, V):
    m = V[:, 7] < 11
    if k in ["left", "right"]:
        m &= (V[:, 2] > 4.4) & (V[:, 2] < 6.8) & (V[:, 5] > 208)
    if k in ["far", "near"]:
        m &= (V[:, 5] > 202) & (V[:, 2] < 2.7) & (V[:, 2] > 1.45)
    if k == "centre":
        m &= (V[:, 4] < 84) & (V[:, 6] < 85) & (V[:, 5] > 159)
    if k == "net":
        m &= (V[:, 5] > 142) & (V[:, 4] < 100) & (V[:, 6] < 100)
    return V[m]


def ref(k, x):
    if k in ["near", "far", "net"]:
        return 305
    return 560


def report(data):
    for k, a in data.items():
        b = good(k, a)
        x0 = ref(k, 0)
        x = b[:, 0] - x0
        y = b[:, 1]
        r = least_squares(
            lambda u: u[0] + u[1] * x - y,
            np.polyfit(x, y, 1)[::-1],
            loss="soft_l1",
            f_scale=0.15,
        )
        print(
            k,
            len(b),
            "center %.3f slope %.6f med abs residual %.3f"
            % (r.x[0], r.x[1], np.median(np.abs(r.fun))),
            "med [width,PSF,left,peak,right,rms]",
            np.median(b[:, 2:], axis=0).round(3),
        )
        print(
            " local residual median 6 bins",
            [
                round(float(np.median(r.fun[m])), 3) if len(m) else None
                for m in np.array_split(np.arange(len(x)), 6)
            ],
        )


if __name__ == "__main__":
    pics = read()
    print("ECC", np.max(np.abs(estimate_drift(pics)[:, 2:]), axis=0))
    img = np.median(np.array(list(map(gray, pics))), axis=0)
    data = extract(img)
    np.savez(D / "stripes.npz", **data)
    report(data)
