"""SolarMind as a Windows desktop application.

    SolarMind.exe            (installed by `pip install -e .`, see [project.gui-scripts])
    python -m solarmind.desktop

One double-click:
1. starts the API (uvicorn) and the dashboard (Streamlit) as hidden background processes,
   on free local ports, so it never clashes with a copy you started by hand;
2. opens SolarMind in its own app window (Microsoft Edge in app mode: no tabs, no address
   bar; Edge ships with Windows 11), showing a splash screen until the dashboard is ready;
3. when you close the window, stops both servers.

Logs go to %LOCALAPPDATA%\\SolarMind\\logs. No extra dependencies.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from solarmind.config import PROJECT_ROOT

APP_NAME = "SolarMind AI"
HOME = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "SolarMind"
LOGS = HOME / "logs"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

EDGE_CANDIDATES = [
    Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft/Edge/Application/msedge.exe",
    Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Microsoft/Edge/Application/msedge.exe",
    Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Google/Chrome/Application/chrome.exe",
]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def browser() -> Path:
    for path in EDGE_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError("Microsoft Edge (or Chrome) is needed to show the SolarMind window.")


def python_exe() -> str:
    """The console-less interpreter next to this one (pythonw.exe), for the background servers."""
    exe = Path(sys.executable)
    quiet = exe.with_name("pythonw.exe")
    return str(quiet if quiet.exists() else exe)


def start_servers(api_port: int, ui_port: int) -> list[subprocess.Popen]:
    LOGS.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "SOLARMIND_API_URL": f"http://127.0.0.1:{api_port}", "PYTHONUTF8": "1"}
    commands = {
        "api": [python_exe(), "-m", "uvicorn", "solarmind.api.main:app", "--host", "127.0.0.1",
                "--port", str(api_port)],
        "dashboard": [python_exe(), "-m", "streamlit", "run", str(PROJECT_ROOT / "app" / "streamlit_app.py"),
                      "--server.port", str(ui_port), "--server.address", "127.0.0.1",
                      "--server.headless", "true", "--browser.gatherUsageStats", "false",
                      "--client.toolbarMode", "minimal"],
    }
    procs = []
    for name, cmd in commands.items():
        log = open(LOGS / f"{name}.log", "w", encoding="utf-8")       # noqa: SIM115 - lives as long as the process
        procs.append(subprocess.Popen(cmd, cwd=PROJECT_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                      creationflags=NO_WINDOW))
    return procs


def splash(ui_url: str) -> Path:
    """A small branded page that waits for the dashboard, then hands over to it."""
    icon = (PROJECT_ROOT / "app" / "assets" / "icon.svg").read_text(encoding="utf-8")
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{APP_NAME}</title>
<style>
  html,body{{height:100%;margin:0;background:#0B0E15;color:#ECE6D8;font-family:Georgia,serif}}
  main{{height:100%;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:18px}}
  svg{{width:96px;height:96px;animation:spin 18s linear infinite}}
  h1{{font-weight:600;font-size:34px;margin:0;letter-spacing:.3px}} h1 i{{color:#E9B248;font-size:20px}}
  p{{font-family:Segoe UI,sans-serif;color:#9A927F;margin:0;font-size:14px}}
  @keyframes spin{{to{{transform:rotate(360deg)}}}}
</style></head><body><main>{icon}<h1>SolarMind <i>AI</i></h1>
<p id="msg">Starting the forecasting engine and the dashboard…</p></main>
<script>
  const target = "{ui_url}";
  const started = Date.now();
  async function poll() {{
    try {{ await fetch(target + "/_stcore/health", {{mode: "no-cors", cache: "no-store"}}); location.replace(target); }}
    catch (e) {{
      if (Date.now() - started > 90000)
        document.getElementById("msg").textContent = "This is taking longer than usual. Logs: {LOGS.as_posix()}";
      setTimeout(poll, 400);
    }}
  }}
  poll();
</script></body></html>"""
    path = HOME / "splash.html"
    path.write_text(html, encoding="utf-8")
    return path


def open_window(url: str, profile: Path) -> subprocess.Popen:
    """Edge in app mode with its own profile, so this process lives exactly as long as the window."""
    return subprocess.Popen([
        str(browser()), f"--app={url}", f"--user-data-dir={profile}", "--window-size=1480,960",
        "--no-first-run", "--no-default-browser-check", "--disable-sync", "--disable-extensions",
        "--disable-features=msEdgeSidebarV2,msImplicitSignin,msHubApps,Translate",
    ])


def stop(procs: list[subprocess.Popen]) -> None:
    for p in procs:
        if p.poll() is None:
            p.terminate()
    deadline = time.monotonic() + 5
    for p in procs:
        try:
            p.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            p.kill()


def main() -> None:
    HOME.mkdir(parents=True, exist_ok=True)
    api_port, ui_port = free_port(), free_port()
    ui_url = f"http://127.0.0.1:{ui_port}"
    procs = start_servers(api_port, ui_port)
    profile = Path(tempfile.mkdtemp(prefix="window-", dir=HOME))
    try:
        window = open_window(splash(ui_url).as_uri(), profile)
        window.wait()                                     # returns when the user closes the window
    finally:
        stop(procs)
        shutil.rmtree(profile, ignore_errors=True)


if __name__ == "__main__":
    main()
