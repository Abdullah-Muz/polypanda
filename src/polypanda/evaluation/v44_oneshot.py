"""v4.4 tooling (NOT pre-registered): what a one-shot evaluator does just before its shot is taken:
check that the presentation's renderer works (`renderer_problems`), then take its run-once marker
(`take_marker`)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROBE = ("import mujoco\n"
         "m = mujoco.MjModel.from_xml_string('<mujoco/>')\n"
         "r = mujoco.Renderer(m, 8, 8)\n"
         "r.update_scene(mujoco.MjData(m))\n"
         "r.render()\n"
         "r.close()\n")


def renderer_problems(probe: str = PROBE, timeout: float = 120.0) -> list[str]:
    """Why no offscreen renderer can be made here (empty: one renders). The rendered judge first
    needs one at the first presentation, after the marker. Tried in a process of its own, with this
    one's environment, because MuJoCo may abort a process that has no display."""
    try:
        r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        why = f"no answer in {timeout:g} s"
    else:
        if r.returncode == 0:
            return []
        last = (r.stderr.strip().splitlines() or ["no message"])[-1]
        why = f"exit {r.returncode}: {last[:200]}"
    return [f"no offscreen renderer with MUJOCO_GL={os.environ.get('MUJOCO_GL', '(unset)')}: the "
            f"rendered judge cannot run; set MUJOCO_GL=egl ({why})"]


def take_marker(path: Path, line: str) -> None:
    """The run-once marker, created exclusively before any physics (FileExistsError if another run
    took it meanwhile)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w") as f:
        f.write(line + "\n")
