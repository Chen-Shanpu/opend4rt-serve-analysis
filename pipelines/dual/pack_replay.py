from motion import *
import base64, table3d


def pack(xyz, rgb):
    a = np.column_stack([xyz.reshape(-1, 3), rgb.reshape(-1, 3)])
    out = np.zeros((len(a), 10), "u1")
    out[:, :6] = np.rint(a[:, :3] * 4096).astype("<i2").view("u1").reshape(-1, 6)
    out[:, 6:9] = np.uint8(np.clip(a[:, 3:] * 255, 0, 255))
    return base64.b64encode(out.tobytes()).decode()


def save():
    full = []
    for k in "ab":
        for j, idx in enumerate(views[k]["frames"]):
            mask = views[k]["vis"][j] > 0
            mask &= np.indices(mask.shape).sum(0) % 2 == 0
            points = native_pts(views[k]["xyz"][j][mask])
            rgb = truecolors(k, j)[mask]
            rgb8 = f.native(idx)
            box = [736, 114, 1440, 600] if k == "a" else [486, 114, 1114, 602]
            px = f.crop(
                rgb8, box, 568, round(568 * (box[3] - box[1]) / (box[2] - box[0]))
            )
            ob = None
            point = None
            metric = None
            cal = None
            if j in inp[k]["qi"]:
                n = inp[k]["qi"].tolist().index(j)
                ob = grid_map(inp[k]["uv"][n], box, [0, 0, 1, 1]).tolist()
                point = native_pts(roll[k]["track_xyz_3d"][j, n]).tolist()
                if k == "b":
                    p, clr, good, person = surface_b(j)
                    metric = pack(p[person & good], clr[person & good])
                    cal = xyzb[j]
                else:
                    raw = views["a"]["xyz"][j]
                    c0 = truecolors("a", j)
                    p = (raw - A(ev["shot_a"]["raw_xyz"][-1])) @ RotA * ev["shot_a"][
                        "local_scale_m_per_unit"
                    ] + p0
                    cal = arm_xyz[n]
                    m = (
                        (views[k]["vis"][j] > 0)
                        & ((c0[..., 0] + 0.07 > c0[..., 2]) | (c0[..., 2] < 0.26))
                        & (p[..., 2] > 0.023)
                        & (np.linalg.norm(p - cal, axis=2) < 0.37)
                    )
                    metric = pack(p[m], c0[m])
            _, jpg = cv2.imencode(".jpg", px[:, :, ::-1], [1, 90])
            full.append(
                dict(
                    idx=int(idx),
                    k=k,
                    ob=ob,
                    xyz=point,
                    cal=cal.tolist() if cal is not None else None,
                    cloud=pack(points, rgb),
                    metric=metric,
                    jpg=base64.b64encode(jpg).decode(),
                )
            )

    def mesh(m):
        N = m["normal"]
        color = (
            m["color"]
            * (0.78 + 0.24 * np.clip(N @ np.array([-0.16, -0.42, 0.8]), -0.6, 1))[
                :, None
            ]
        )
        if m["group"] == "gold":
            color += (
                0.36
                * np.exp(-(((N[:, 2] - 0.45) * 6) ** 2))[:, None]
                * np.array([1, 0.82, 0.56])
            )
        return pack(m["pos"], color)

    payload = dict(
        p=p0.tolist(),
        ap=peak.tolist(),
        theta=sol["apex_chord_deg"],
        times=btime.tolist(),
        pred=ballpath(np.linspace(0, btime[-1], 152)).tolist(),
        raw=full,
        mesh=[mesh(m) for m in table3d.meshes()],
    )
    txt = (
        (D / "inspect4.html")
        .read_text(encoding="utf8")
        .replace(
            "/*SOURCE*/", json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        )
    )
    out = D.parents[1] / "outputs" / "dual-replay.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(txt, encoding="utf8")
    print(out)
    print(len(txt))


if __name__ == "__main__":
    save()
