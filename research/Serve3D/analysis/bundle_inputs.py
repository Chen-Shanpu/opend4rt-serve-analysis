"""Create or verify the local data-only archive for the ServeAngle analysis.

Uses only the standard library. Reads a frozen V5 archive without importing
its code. The sole output is Serve3D/ServeAngle_data.zip.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

PROJECT = Path(__file__).resolve().parents[1]
ROOT = "TTR_endline_v5"
SOURCE = PROJECT.parent / ROOT
DEST = PROJECT / "ServeAngle_data.zip"
IDS = ("605123610", "603250915", "602895134", "603353676", "I11", "I13")
ARCHIVES = {"native_crops.zip": "png", "viewer_textures.zip": "webp"}
SCRIPTS = set("""
align4.py anchors.py cache_cpu.py contact_layer.py depth_profile.py export_clouds.py
flight4.py hand4.py infer4.py motion.py probe.py ray_holdout.py reconstruct.py
reprojection.py run.py test_evidence.py test_geometry.py test_hand4.py
test_validation.py timing.py toss.py macao/calibrate.py macao/geo.py macao/newcase.py
""".split())
ROOT_DATA = set("""
anchors.npz arm.json comparison.csv contour.json depth_profile.csv exposure.json
frozen.json metrics.json model.yaml palm4.json reference.csv reprojection.csv
validation.json variants.csv
""".split())
FOLDERS = {
    "cases": {".json"}, "clouds": {".npz"}, "contact": {".npz", ".json"},
    "export": {".csv"}, "inputs": {".npz"}, "placement": {".npz"},
    "raw": {".npz", ".json"}, "ray_check": {".npz"},
    "sources": {".json"}, "tracks": {".npz", ".json"},
    "domestic": {".npz", ".json", ".yaml", ".csv"},
    "macao": {".npz", ".json", ".yaml", ".csv"},
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def allowed(name):
    p = PurePosixPath(name)
    if (p.is_absolute() or ".." in p.parts or not p.parts or p.as_posix() != name
            or "\\" in name or ":" in name):
        return False
    if name in ROOT_DATA | SCRIPTS | ARCHIVES.keys() | {"sources/README.md"}:
        return True
    if p.parent.as_posix() == "macao/evidence" and p.suffix in {".jpg", ".png"}:
        return p.name in {"score.jpg", "panel.png"} or p.name in {
            f"{i:03d}.png" for i in range(4, 36)}
    return p.suffix in FOLDERS.get(p.parts[0], set())


def parse_manifest(data):
    result = {}
    for line in data.decode("utf-8-sig").splitlines():
        digest, name = line.split("  ", 1)
        require(len(digest) == 64 and name not in result, f"Malformed checksum: {name}")
        result[name] = digest
    return result


def add(z, name, data):
    entry = ZipInfo(f"{ROOT}/{name}", date_time=(1980, 1, 1, 0, 0, 0))
    entry.create_system = 3
    entry.external_attr = 0o100644 << 16
    z.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=6)


def build():
    hashes = parse_manifest((SOURCE / "SHA256SUMS").read_bytes())
    chosen = sorted(n for n in hashes if allowed(n))
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name in chosen:
            path = (SOURCE / name).resolve(strict=True)
            require(path.is_relative_to(SOURCE.resolve()), f"External path: {name}")
            data = path.read_bytes()
            require(sha256(data).hexdigest() == hashes[name], f"Changed input: {name}")
            add(archive, name, data)
        manifest = "".join(f"{hashes[n]}  {n}\n" for n in chosen)
        add(archive, "SHA256SUMS", manifest.encode("utf8"))
    return buffer.getvalue()


def verify(blob):
    with ZipFile(BytesIO(blob)) as z:
        def read(name):
            return z.read(f"{ROOT}/{name}")
        hashes = parse_manifest(read("SHA256SUMS"))
        names = set(hashes)
        require(len(z.namelist()) == len(names) + 1 and
                set(z.namelist()) == {f"{ROOT}/{n}" for n in names | {"SHA256SUMS"}},
                "Duplicate, unlisted or missing ZIP entry")
        required = ROOT_DATA | SCRIPTS | set(ARCHIVES)
        required.update(f"macao/evidence/{i:03d}.png" for i in range(4,36))
        required.update({"macao/geometry.npz", "macao/M01_prediction.json",
                         "macao/native_projection.csv", "domestic/605498321_prediction.json"})
        for k in IDS:
            required.update(f"{p}/{k}.npz" for p in ("clouds", "contact", "placement",
                                                       "ray_check", "tracks"))
            required.add(f"tracks/{k}.json")
        for prefix in ("macao/", "domestic/"):
            required.update(prefix+n for n in ("result.json", "held.npz", "trajectory.csv",
                                                 "cloud.npz", "anchors.npz", "palm4.json", "contour.json"))
        require(required <= names, f"Missing: {sorted(required-names)}")
        for name in hashes:
            require(allowed(name), f"Unexpected file: {name}")
            data = read(name)
            require(sha256(data).hexdigest() == hashes[name], f"Hash mismatch: {name}")
            if name in ARCHIVES:
                ext = ARCHIVES[name]
                expected = {f"{k}/{i:02d}.{ext}" for k in IDS for i in range(32)}
                if ext == "png":
                    expected.add("meta.json")
                with ZipFile(BytesIO(data)) as sub:
                    require(len(sub.namelist()) == len(expected) and set(sub.namelist()) == expected
                            and sub.testzip() is None, f"Invalid image collection: {name}")
            if name.endswith(".npz"):
                with ZipFile(BytesIO(data)) as npz:
                    require(all(p.endswith(".npy") for p in npz.namelist()) and npz.testzip() is None,
                            f"Invalid array collection: {name}")
        cases = [("", k) for k in IDS] + [("macao/", "M01"), ("domestic/", "605498321")]
        for prefix, k in cases:
            meta = json.loads(read(f"{prefix}raw/{k}.json"))
            for folder, key in (("inputs", "source_hash"), ("raw", "result_hash")):
                require(hashes[f"{prefix}{folder}/{k}.npz"] == meta[key], f"{k}: {key}")
            json.loads(read(f"{prefix}cases/{k}.json"))
        frozen = json.loads(read("frozen.json"))
        for name, digest in frozen["solver"].items():
            require(hashes[name] == digest, f"Frozen solver mismatch: {name}")
        for name in ("macao/M01_prediction.json", "domestic/605498321_prediction.json"):
            require(json.loads(read(name))["ttr_calibration_sha256"] == hashes["frozen.json"],
                    f"Frozen calibration mismatch: {name}")
        size = sum(e.file_size for e in z.infolist())
        print(f"{len(names)+1} entries, {size:,} unpacked bytes, {len(blob):,} compressed bytes")
        print(f"{sum(n.endswith('.npz') for n in names)} NPZ, {len(SCRIPTS)} Python scripts")
        print("ZIP SHA256", sha256(blob).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="Check existing ZIP without a source tree")
    args = p.parse_args()
    if args.check:
        verify(DEST.read_bytes())
    else:
        bundle = build()
        verify(bundle)
        DEST.write_bytes(bundle)
        require(sha256(DEST.read_bytes()).digest() == sha256(bundle).digest(), "Write verification failed")
