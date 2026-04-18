"""
Shared helpers for the pipeline runner entry points.

These helpers keep the branch-specific runner scripts small and consistent:
they resolve scripts relative to the project root, inject the selected branch
through environment variables, and stream child output live to the terminal.
"""

import os
import subprocess
import sys
import time
from pathlib import Path


def safe_echo(text):
    """Print text using the active stdout encoding without Unicode failures."""
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    safe_text = text.encode(encoding, errors="replace").decode(
        encoding,
        errors="replace",
    )
    print(safe_text, end="")


def build_runner_env(branch):
    """Return the environment used by child pipeline scripts."""
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["ACTIVE_BRANCH_OVERRIDE"] = branch
    return env


def run_python_script(script_name, branch, base_dir=None, line_handler=None):
    """Run a pipeline script and stream merged stdout/stderr in real time."""
    script_dir = Path(base_dir) if base_dir is not None else Path(__file__).parent
    script_path = script_dir / script_name
    if not script_path.exists():
        return None, 0.0, script_path

    start_time = time.time()
    proc = subprocess.Popen(
        [sys.executable, str(script_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=build_runner_env(branch),
        cwd=script_dir,
    )

    output_handler = line_handler or safe_echo
    try:
        for line in proc.stdout or []:
            output_handler(line)
        proc.wait()
    except KeyboardInterrupt:
        safe_echo("\n[INTERRUPTED] Stopping child process...\n")
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        return 130, time.time() - start_time, script_path

    return proc.returncode, time.time() - start_time, script_path
