"""The shot after the table registration. Render with python end6.py."""

from motion import *
from scipy.interpolate import PchipInterpolator

# Use elapsed time from an integer frame index. The incoming cut is exactly
# 41.5 in motion.movie, the frame following 41 + 14/30 in ch4b.
START = 53.1
FRAMES = 825
CHAPTERS = [0, 159, 322, 411, 517, 665]


def cam_params(cam):
    x, y, z = cam.R[2]
    return A(
        [
            np.degrees(np.arctan2(y, x)),
            np.degrees(np.arcsin(z)),
            cam.dist,
            *cam.target,
            cam.focal,
            *cam.center,
        ]
    )


def bridge_camera(k):
    # Continue the preceding orbit. A common camera and background also
    # underlie the two crops and the emerging metric point cloud.
    # Decelerate the original pan with a continuous first derivative.
    u = np.clip((k - 0.23) / 0.40, 0.0, 1.0)
    clock = k if k < 0.23 else 0.23 + 0.40 * (u - 0.5 * u * u)
    outgoing = take.cam_path(29.66 + 0.98 * clock)
    if k < 0.23:
        return outgoing
    v = sm(k, 0.23, 1.48)
    w = sm(k, 3.24, 5.34)
    p = mix(
        cam_params(outgoing), [-94, 21, 8.05, -0.13, -0.34, 0.01, 2070, 961, 547], v
    )
    p = mix(p, cam_params(pick(k + START)), w)
    return s.Cam(*p[:3], p[3:6], *p[6:])


def overlay(im, alpha, paint):
    if alpha <= 0.001:
        return
    if alpha >= 0.999:
        paint(im)
        return
    out = im.copy()
    paint(out)
    im.paste(f.fade(im, out, alpha))


def exposure_pair(t, cam):
    k = t - START
    s.begin(cam)
    s.draw_table()
    show = sm(k, 4.36, 5.26)
    if show > 0:
        pts, rgb, ok, actor = surface_b(0)
        sel = ok & actor
        starmap(pts[sel], rgb[sel], cam, show, 9.75)
    im = s.finish()
    overlay(
        im,
        1 - sm(k, 0.08, 0.63),
        lambda pic: take.worldaxes(pic, cam, on(29.66 + 0.98 * k, 29.1, 33.9, 0.82)),
    )
    cover = sm(k, 0.40, 1.32) * (1 - sm(k, 3.97, 5.29))
    im = f.fade(im, page(), cover)
    if k < 0.28:
        return im
    enter = sm(k, 0.28, 1.39)
    leave = sm(k, 3.72, 5.34)
    close = sm(k, 1.03, 2.62)
    clock = mix(47.96, 49.77, sm(k, 1.05, 2.96))
    for j in [0, 1]:
        end = panel_geom(clock, j)
        q = mix(
            plane([1770 if j else 150, 518], 169, 169, (-1 if j else 1) * 17, 3),
            end,
            enter,
        )
        if j:
            final = plane([298, 491], 456, 456, -5 + 8 * sm(t, 58, 63.3))
            q = mix(q, final, leave)
            box = mix(mix(bc0, bc1, close), [620, 211, 812, 403], leave)
            opacity = sm(k, 0.37, 1.01)
        else:
            q = mix(q, plane([-327, 499], 381, 381, 7), sm(k, 3.72, 4.93))
            box = mix(ac0, ac1, close)
            opacity = sm(k, 0.30, 0.95) * (1 - sm(k, 3.82, 4.85))
        if opacity <= 0.001:
            continue
        matpic(im, 493 if j else 488, box, q, opacity, 0.61)
        x = q.mean(0)[0]
        if not j:
            overlay(
                im,
                sm(k, 0.84, 1.37) * (1 - sm(k, 3.66, 4.38)),
                lambda pic: drawA(pic, clock, box, q),
            )
        else:
            overlay(
                im,
                sm(k, 1.02, 1.37) * (1 - sm(k, 3.76, 4.19)),
                lambda pic: drawB(pic, clock, box, q, 493),
            )
            pt = rmap(f.obs[0], box, q)[0]
            overlay(im, sm(k, 3.87, 4.18), lambda pic: halo(pic, pt, 14))
        xx = mix(x - 118, 184, leave) if j else x - 118
        yy = mix(82, 181, leave) if j else 82
        a = sm(k, 0.78, 1.28) * (1 if j else 1 - sm(k, 3.63, 4.26))
        overlay(im, a, lambda pic: stamp(pic, xx, yy, j, "493" if j else "488", 30))
        label(
            im,
            [x, 971],
            ["最后一帧完整亮斑", "球缘与手部已分开"][j],
            on(k, 1.14, 3.97, 0.45),
            32,
            pal[j],
            "mm",
            True,
        )
    return im


def near_projection(im, t, cam):
    a = on(t, 63.62, 67.25, 0.51)
    if a < 0.001:
        return

    def paint(layer):
        u = sm(t, 63.64, 64.52)
        q = plane([308, 502], 465, 465, -7 + 12 * u, 0)
        box = mix(ac1, ac0, sm(t, 66.53, 67.23))
        matpic(layer, 488, box, q, 1, 0.61)
        rr = frames["488"]
        p = rmap(rr["uv"], box, q)[0]
        contour(layer, rmap(rr["core"]["contour_uv"], box, q))
        contour(
            layer, rmap(rr["finger_side"]["ridge_uv"], box, q), (88, 248, 212), False
        )
        sym(layer, p, cb, 7)
        stamp(layer, 197, 183, 0, "488", 30)

        def guides(annot):
            g = sm(t, 64.22, 65.79)
            if g > 0:
                ray0 = cam(A(R0["ray_examples_xyz_m"]))
                l, r = ray0[0], ray0[-1]
                seg = np.linalg.norm(l - p)
                progress = g * (seg + np.linalg.norm(r - l))
                coated(annot, [p, mix(p, l, min(1, progress / seg))], ca, 3, 9)
                if progress > seg:
                    coated(
                        annot,
                        [l, mix(l, r, (progress - seg) / np.linalg.norm(r - l))],
                        ca,
                        4,
                    )
            x = rmap(sol["a_reprojected_uv"], box, q)[0]

            def mark(temp):
                sym(temp, x, ca, 9)
                pathdraw(temp, [x, p], white, 2)
                pathdraw(temp, [x, x + [-103, 63]], white, 2)
                tx(temp, *(x + [-118, 63]), "回投", 26, white, True, "rm")

            overlay(annot, sm(t, 65.08, 65.52), mark)
            label(annot, [305, 812], "最后一帧完整亮斑", 1, 27, navy, "mm", True)
            label(
                annot,
                [305, 881],
                f"A 回投偏差    {sol['a_error_px']:.2f} px",
                sm(t, 65.25, 65.67),
                26,
                slate,
            )

        overlay(layer, 1 - sm(t, 66.46, 66.98), guides)

    overlay(im, a, paint)


# Camera interpolation is in physical and optical coordinates. The same
# projective transform is applied to the table, trajectories and hand.
palm_camera = s.camera(
    [
        [66.67, *cam_params(pick(66.67))],
        [66.80, *cam_params(pick(66.80))],
        [67.25, -89.2, 13.8, 3.81, -0.274, -1.319, 0.264, 2110, 1260, 605],
        [67.99, -97.8, 9.3, 1.81, -0.258, -1.468, 0.265, 2325, 1357, 557],
        [68.55, -88.3, 9.1, 1.74, -0.258, -1.468, 0.272, 2350, 1357, 560],
        [69.17, -79.1, 9.65, 1.98, -0.258, -1.446, 0.285, 2310, 1333, 562],
        [69.89, -83.55, 13.9, 4.39, -0.288, -1.182, 0.275, 2139, 1231, 608],
        [70.32, *cam_params(pick(67.32))],
        [70.49, *cam_params(pick(67.49))],
    ]
)
src_a = A(ev["shot_a"]["frame_ids"])
step_a = PchipInterpolator(
    [66.80, 67.35, 68.16, 68.72, 69.02, 69.35], src_a[[0, 3, 9, 11, 12, 13]]
)
path_a = PchipInterpolator(src_a, arm_xyz, axis=0)
