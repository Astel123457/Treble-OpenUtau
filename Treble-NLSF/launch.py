"""Treble NLSF cross-platform launcher.

Double-click the platform wrapper (Treble NLSF.bat / .command / launch.sh) or
run `python launch.py`. Checks that a suitable Python and the dependencies are
available; if they are not, ASKS before installing them into a local .venv.
Then opens the real-time UI. Extra arguments go to the UI (e.g. --no-audio or
a score file).

No third-party packages are needed for this script itself.
"""
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REQUIREMENTS = os.path.join(HERE, "requirements.txt")
VENV = os.path.join(HERE, ".venv")
DEPS = ["numpy", "scipy", "numba", "matplotlib", "soundfile", "sounddevice",
        "pyqtgraph", "PySide6", "onnx", "onnxruntime", "yaml", "zmq"]
MIN_PY = (3, 10)


def log(msg):
    print(f"Treble NLSF: {msg}", flush=True)


def venv_python():
    for p in (os.path.join(VENV, "Scripts", "python.exe"),
              os.path.join(VENV, "bin", "python")):
        if os.path.exists(p):
            return p
    return None


def clean_env():
    """Environment for child processes: editors/shells sometimes inject a
    library path that shadows the system libstdc++ and breaks Qt/audio and
    even numpy imports; drop it when it points at one."""
    env = dict(os.environ)
    ld = env.get("LD_LIBRARY_PATH", "")
    if any(k in ld for k in ("vscode", "Code", "VSCODE", ".vscode-oss")):
        env.pop("LD_LIBRARY_PATH", None)
    return env


def run_probe(python, code, **kw):
    return subprocess.run([python, "-c", code], capture_output=True,
                          env=clean_env(), **kw)


# terminal emulators that can run a command and stay open for its output
TERMINALS = [("konsole", "-e"), ("gnome-terminal", "--"), ("xfce4-terminal", "-e"),
             ("mate-terminal", "-e"), ("tilix", "-e"), ("terminator", "-e"),
             ("xterm", "-e"), ("alacritty", "-e"), ("kitty", None)]


def need_console():
    """The install question needs a console. When launched without one
    (double-click, desktop icon), re-run inside a terminal emulator so the
    question and the install progress are visible. Returns True when the
    original process should exit (the terminal copy does the asking)."""
    if sys.stdin.isatty():
        return False
    for name, flag in TERMINALS:
        exe = shutil.which(name)
        if not exe:
            continue
        cmd = [exe] + ([flag] if flag else []) + [
            sys.executable, os.path.abspath(__file__)] + sys.argv[1:]
        try:
            subprocess.Popen(cmd, cwd=HERE, env=clean_env(),
                             start_new_session=True)
            return True
        except OSError:
            continue
    return False


def probe(python):
    """(ok, version) — ok means python runs, is new enough, and has the deps."""
    code = (
        f"import sys; assert sys.version_info >= {MIN_PY}; import "
        + ", ".join(DEPS)
    )
    try:
        r = run_probe(python, code, timeout=120)
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def python_version(python):
    try:
        r = run_probe(python, "import sys; print('%d.%d' % sys.version_info[:2])",
                      text=True, timeout=30)
        return r.stdout.strip() or "?"
    except (OSError, subprocess.SubprocessError):
        return "?"


def system_pythons():
    """Candidate system interpreters, best first."""
    out = []
    if sys.version_info >= MIN_PY:
        out.append(sys.executable)
    for cmd in ([["py", "-3"]] if os.name == "nt" else []) + [
            ["python3"], ["python"]]:
        try:
            r = subprocess.run(cmd + ["-c", "import sys; print(sys.executable)"],
                               capture_output=True, text=True, timeout=30,
                               env=clean_env())
            if r.returncode == 0 and r.stdout.strip():
                out.append(r.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            pass
    seen, uniq = set(), []
    for p in out:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq


def install(python):
    """Create .venv with `python` (unless one already exists) and install the
    requirements. Returns the venv python or None."""
    if not venv_python():
        log("creating .venv ...")
        r = subprocess.run([python, "-m", "venv", VENV], env=clean_env())
        if r.returncode != 0:
            log("could not create .venv (ensure python3-venv / the venv module "
                "is installed)")
            return None
    log("installing dependencies (this can take a few minutes, and needs "
        "internet) ...")
    r = subprocess.run([venv_python(), "-m", "pip", "install", "-q",
                        "-r", REQUIREMENTS], env=clean_env())
    if r.returncode != 0:
        log("dependency install failed — see the pip output above")
        return None
    return venv_python()


def main():
    args = sys.argv[1:]
    vp = venv_python()
    candidates = ([vp] if vp else []) + system_pythons()
    for py in candidates:
        if probe(py):
            return run(py, args)

    # nothing usable: offer to install
    usable = [p for p in candidates if python_version(p) != "?"]
    if not usable:
        log("no Python 3.10+ found. Install Python from https://www.python.org/"
            "downloads/ (on Windows tick 'Add Python to PATH'), then run this "
            "again.")
        if need_console():
            return 0
        if sys.stdin.isatty():
            input("Press Enter to close ...")
        return 1
    py = usable[0]
    log(f"Python {python_version(py)} found, but the required packages are "
        "missing.")
    if need_console():
        return 0
    if not sys.stdin.isatty():
        log("run this from a terminal to answer the install question")
        return 1
    try:
        answer = input("Install them now into a local .venv folder? [Y/n] "
                       ).strip().lower()
    except EOFError:
        answer = "n"
    if answer not in ("", "y", "yes"):
        log("aborted — nothing was installed")
        return 1
    py = install(py)
    if not py:
        return 1
    return run(py, args)


def run(python, args):
    log("starting the UI ...")
    r = subprocess.run([python, "-m", "nlsf", "ui"] + args, cwd=HERE,
                       env=clean_env())
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
