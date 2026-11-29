"""Launcher script so users can start the Streamlit GUI directly via `python main.py`."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

GUI_DIR = Path(__file__).resolve().parent
APP_FILE = GUI_DIR / "app.py"


def main() -> int:
    if not APP_FILE.is_file():
        print(f"Error: Could not find app.py at {APP_FILE}", file=sys.stderr)
        return 1

    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    paths = [str(GUI_DIR)]
    if existing_pythonpath:
        paths.append(existing_pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(paths)

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP_FILE),
    ]

    try:
        completed = subprocess.run(cmd, cwd=str(GUI_DIR), env=env, check=False)
        return completed.returncode
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())