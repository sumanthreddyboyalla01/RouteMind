"""Cross-platform policy-compliant launcher for RouteMind local services."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

import psutil

REPO_ROOT = Path(__file__).resolve().parent.parent
PID_FILE = REPO_ROOT / "data" / "routemind_pids.json"
LOG_DIR = REPO_ROOT / "data" / "logs"


def _venv_python() -> Path:
    win_py = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
    if win_py.exists():
        return win_py
    unix_py = REPO_ROOT / ".venv" / "bin" / "python"
    if unix_py.exists():
        return unix_py
    return Path(sys.executable)


def _no_proxy_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def check_environment(quiet: bool = False) -> int:
    py = _venv_python()
    checks: dict[str, tuple[bool, str]] = {}
    checks["python_venv"] = (py.exists(), f"{sys.version.split()[0]} ({py})")

    deps_ok = all(importlib.util.find_spec(m) is not None for m in ("fastapi", "uvicorn", "psutil", "numpy"))
    checks["backend_deps"] = (deps_ok, "fastapi, uvicorn, psutil, numpy" if deps_ok else "Missing core Python packages")

    router_meta = REPO_ROOT / "models" / "router" / "v1" / "metadata.json"
    checks["router_v1"] = (router_meta.exists(), "Present" if router_meta.exists() else "Missing models/router/v1/metadata.json")

    dist_idx = REPO_ROOT / "frontend" / "dist" / "index.html"
    checks["frontend_dist"] = (dist_idx.exists(), "Built" if dist_idx.exists() else "Run npm run build in frontend/")

    try:
        req = urllib.request.Request("http://127.0.0.1:11434/api/tags")
        with _no_proxy_opener().open(req, timeout=3) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        names = [m.get("name") for m in payload.get("models", [])]
        checks["ollama"] = (True, f"Online; models={', '.join(str(n) for n in names)}")
    except Exception:
        checks["ollama"] = (False, "Offline on 127.0.0.1:11434 (degraded/Recorded Demo mode available)")

    if not quiet:
        print(f"=== RouteMind Environment Check ({REPO_ROOT}) ===")
        for name, (ok, detail) in checks.items():
            tag = "[OK]" if ok else "[WARN]"
            print(f"{tag:<7} {name:<16} {detail}")

    core_ok = checks["python_venv"][0] and checks["backend_deps"][0] and checks["router_v1"][0]
    return 0 if core_ok else 1


def _record_proc_entry(proc: subprocess.Popen, role: str) -> dict[str, object]:
    try:
        ct = float(psutil.Process(proc.pid).create_time())
    except Exception:
        ct = time.time()
    return {
        "pid": int(proc.pid),
        "create_time": ct,
        "role": role,
        "repo_root": str(REPO_ROOT.resolve()),
    }


def start_server(port: int = 8000, dev: bool = False, demo_only: bool = False, wait_s: float = 30.0) -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    py = _venv_python()

    if demo_only:
        dist_demo_idx = REPO_ROOT / "frontend" / "dist-demo" / "index.html"
        if not dist_demo_idx.exists():
            print("dist-demo not built yet; run `npm run build:demo` inside frontend/ first.")
            return 1
        npm_bin = "npm.cmd" if os.name == "nt" else "npm"
        out_f = (LOG_DIR / "demo.stdout.log").open("wb")
        err_f = (LOG_DIR / "demo.stderr.log").open("wb")
        proc = subprocess.Popen(
            [npm_bin, "run", "preview:demo"],
            cwd=str(REPO_ROOT / "frontend"),
            stdout=out_f,
            stderr=err_f,
        )
        PID_FILE.write_text(
            json.dumps({"demo": _record_proc_entry(proc, "demo"), "demo_url": "http://127.0.0.1:4173"}, indent=2),
            encoding="utf-8",
        )
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            try:
                with _no_proxy_opener().open("http://127.0.0.1:4173", timeout=1):
                    print(f"RouteMind Recorded Demo running at http://127.0.0.1:4173 (PID={proc.pid})")
                    return 0
            except Exception:
                time.sleep(0.25)
        print(f"RouteMind Recorded Demo launched at http://127.0.0.1:4173 (PID={proc.pid})")
        return 0

    try:
        with _no_proxy_opener().open(f"http://127.0.0.1:{port}/api/v1/health", timeout=2):
            print(f"Backend already listening on http://127.0.0.1:{port}. Run `python scripts/launch.py stop` first.")
            return 0
    except Exception:
        pass

    out_f = (LOG_DIR / "backend.stdout.log").open("wb")
    err_f = (LOG_DIR / "backend.stderr.log").open("wb")
    backend_proc = subprocess.Popen(
        [str(py), "-m", "uvicorn", "backend.api.main:app", "--host", "127.0.0.1", "--port", str(port), "--workers", "1"],
        cwd=str(REPO_ROOT),
        stdout=out_f,
        stderr=err_f,
    )
    tracked: dict[str, object] = {
        "backend": _record_proc_entry(backend_proc, "backend"),
        "backend_url": f"http://127.0.0.1:{port}",
        "frontend": None,
        "frontend_url": None,
    }
    if dev:
        npm_bin = "npm.cmd" if os.name == "nt" else "npm"
        fe_out = (LOG_DIR / "frontend.stdout.log").open("wb")
        fe_err = (LOG_DIR / "frontend.stderr.log").open("wb")
        fe_proc = subprocess.Popen(
            [npm_bin, "run", "dev"],
            cwd=str(REPO_ROOT / "frontend"),
            stdout=fe_out,
            stderr=fe_err,
        )
        tracked["frontend"] = _record_proc_entry(fe_proc, "frontend")
        tracked["frontend_url"] = "http://127.0.0.1:5173"

    PID_FILE.write_text(json.dumps(tracked, indent=2), encoding="utf-8")
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if backend_proc.poll() is not None:
            print(f"Backend exited early with code {backend_proc.returncode}. Check {LOG_DIR / 'backend.stderr.log'}")
            return 1
        try:
            with _no_proxy_opener().open(f"http://127.0.0.1:{port}/api/v1/health", timeout=2):
                print(f"RouteMind Online at http://127.0.0.1:{port} (OpenAPI: http://127.0.0.1:{port}/api/docs)")
                if dev:
                    print("Vite Dev Server at http://127.0.0.1:5173")
                return 0
        except Exception:
            time.sleep(0.4)
    print("Timed out waiting for backend health.")
    return 1


def _is_expected_routemind_process(proc: psutil.Process, entry: dict[str, object]) -> bool:
    """Verify PID identity via create_time + cmdline/cwd to prevent killing reused PIDs cleanly."""
    try:
        exp_ct = entry.get("create_time")
        if exp_ct is not None and abs(float(proc.create_time()) - float(exp_ct)) > 2.5:
            return False
        pname = proc.name().lower()
        if not any(tok in pname for tok in ("python", "uvicorn", "node", "cmd")):
            return False
        repo_norm = str(Path(str(entry.get("repo_root") or REPO_ROOT)).resolve()).lower()
        cmd = " ".join(proc.cmdline() or []).lower()
        try:
            cwd = str(Path(proc.cwd()).resolve()).lower()
        except Exception:
            cwd = ""
        role_marker = ("backend.api.main" in cmd) or ("vite" in cmd) or ("preview:demo" in cmd) or ("npm" in cmd)
        return (repo_norm in cmd or repo_norm in cwd) and (role_marker or repo_norm in cwd)
    except Exception:
        return False


def stop_server() -> int:
    if not PID_FILE.exists():
        print("No active RouteMind PID file found.")
        return 0
    data = json.loads(PID_FILE.read_text(encoding="utf-8"))
    for key in ("backend", "frontend", "demo"):
        entry = data.get(key)
        if isinstance(entry, int):
            entry = {"pid": entry, "repo_root": str(REPO_ROOT.resolve())}
        elif not isinstance(entry, dict):
            legacy_pid = data.get(f"{key}_pid")
            if legacy_pid:
                entry = {"pid": legacy_pid, "repo_root": str(REPO_ROOT.resolve())}
        if not entry or not entry.get("pid"):
            continue
        pid = int(entry["pid"])
        try:
            proc = psutil.Process(pid)
            if not _is_expected_routemind_process(proc, entry):
                print(f"Skipped PID={pid} ({key}): identity/create_time/cwd did not match RouteMind.")
                continue
            for child in proc.children(recursive=True):
                try:
                    child.terminate()
                except Exception:
                    pass
            proc.terminate()
            proc.wait(timeout=5)
            print(f"Stopped {key}={pid} ({proc.name().lower()}).")
        except psutil.NoSuchProcess:
            pass
        except Exception as exc:
            print(f"Could not stop {key}={pid}: {exc}")
    PID_FILE.unlink(missing_ok=True)
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="RouteMind policy-compliant cross-platform launcher.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    p_start = sub.add_parser("start")
    p_start.add_argument("--port", type=int, default=8000)
    p_start.add_argument("--dev", action="store_true")
    sub.add_parser("demo")
    sub.add_parser("stop")
    args = parser.parse_args(argv)
    if args.cmd == "check":
        return check_environment()
    if args.cmd == "start":
        return start_server(port=args.port, dev=args.dev)
    if args.cmd == "demo":
        return start_server(demo_only=True)
    return stop_server()


if __name__ == "__main__":
    raise SystemExit(main())
