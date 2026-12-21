"""Run or print the case-specific analysis stages, always from the right directory."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

from tools.verify_model import REVISION

ROOT = Path(__file__).resolve().parent


def pipeline(case: str, repo: Path, device: str) -> dict[str, list[list[str]]]:
    """Each dict key is a resume point. Each command receives its own Python process."""
    gpu = ["--repo", str(repo), "--device", device]
    verify = ["../../tools/verify_model.py", str(repo)]
    if case == "single":
        return {
            "prepare": [["makein.py"]],
            "measure": [
                ["calib/validate.py"],
                ["hand/hand.py"],
                ["pixelcheck.py"],
                ["solve.py"],
                ["calib/bounds.py"],
                ["tests.py"],
            ],
            "infer": [
                verify,
                ["model/run_e.py", *gpu, "--revision", REVISION],
            ],
            "validate": [["model/verify_e.py"]],
            "render": [
                [script + ".py", "--render"]
                for script in ("lead9", "net", "world9", "end9")
            ],
            "export": [["join9.py"]],
        }
    if case != "dual":
        raise ValueError(case)
    return {
        "prepare": [["prepare.py"]],
        "static": [verify, ["gpu.py", "static", *gpu]],
        "register": [
            [script + ".py"]
            for script in (
                "align",
                "fit",
                "release",
                "geomlink",
                "geomfusion",
                "motion_input",
            )
        ],
        "dynamic": [verify, ["gpu.py", "dynamic", *gpu]],
        "measure": [["dyncheck.py"]],
        "render": [
            ["first7.py", "0", "50", "input7"],
            ["match7.py"],
            ["fit7.py"],
        ],
        "export": [
            ["join7.py"],
            [
                "check6.py",
                "../../outputs/dual.mp4",
                "--a",
                "60",
                "135",
                "1800",
                "810",
                "--b",
                "404",
                "108",
                "1112",
                "864",
                "--source",
            ],
        ],
        "replay": [["pack_replay.py"]],
    }


def stages_between(plan, first=None, last=None):
    names = list(plan)
    first = first or names[0]
    last = last or names[-1]
    if (
        first not in names
        or last not in names
        or names.index(first) > names.index(last)
    ):
        raise ValueError("Expected an ordered range in: " + ", ".join(names))
    return names[names.index(first) : names.index(last) + 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["single", "dual"])
    parser.add_argument("--plan", action="store_true", help="Print commands only")
    parser.add_argument(
        "--from-stage", metavar="NAME", help="Start at this stage, inclusive"
    )
    parser.add_argument("--until", metavar="NAME", help="Stop after this stage")
    parser.add_argument("--repo", type=Path, default=ROOT / "vendor" / "Open-d4rt")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    cwd = ROOT / "pipelines" / args.case
    plan = pipeline(args.case, args.repo.expanduser().resolve(), args.device)
    try:
        stages = stages_between(plan, args.from_stage, args.until)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Working directory: {cwd}", flush=True)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    if args.case == "single" and env.get("SERVE_VIDEO"):
        env["SERVE_VIDEO"] = str(Path(env["SERVE_VIDEO"]).expanduser().resolve())
    for stage in stages:
        for cmd in plan[stage]:
            print(f"[{stage}] python {shlex.join(cmd)}", flush=True)
            if not args.plan:
                status = subprocess.run(
                    [sys.executable, *cmd], cwd=cwd, env=env
                ).returncode
                if status:
                    parser.exit(1, f"Stopped at {stage} ({cmd[0]}, exit {status}).\n")


if __name__ == "__main__":
    main()
