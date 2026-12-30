# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""macOS launchd LaunchAgent managers for `niveshak watch`, `niveshak scan` and `niveshak flush-alerts`."""

from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
from pathlib import Path

from niveshak.config import ROOT
from niveshak.watch.notify import find_webex_cli

LABEL = "com.niveshak.watch"
PLIST_PATH = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"

SCAN_LABEL = "com.niveshak.scan"
SCAN_PLIST_PATH = Path.home() / "Library" / "LaunchAgents" / f"{SCAN_LABEL}.plist"

FLUSH_LABEL = "com.niveshak.alerts.flush"
FLUSH_PLIST_PATH = Path.home() / "Library" / "LaunchAgents" / f"{FLUSH_LABEL}.plist"
FLUSH_INTERVAL_MINUTES = 15

KERNEL_DECIDE_LABEL = "com.niveshak.kernel.decide"
KERNEL_DECIDE_PLIST_PATH = Path.home() / "Library" / "LaunchAgents" / f"{KERNEL_DECIDE_LABEL}.plist"

KERNEL_EXECUTE_LABEL = "com.niveshak.kernel.execute"
KERNEL_EXECUTE_PLIST_PATH = Path.home() / "Library" / "LaunchAgents" / f"{KERNEL_EXECUTE_LABEL}.plist"

_LEGACY_SWARM_DECIDE_LABEL = "com.niveshak.swarm.decide"
_LEGACY_SWARM_DECIDE_PLIST = Path.home() / "Library" / "LaunchAgents" / f"{_LEGACY_SWARM_DECIDE_LABEL}.plist"
_LEGACY_SWARM_EXECUTE_LABEL = "com.niveshak.swarm.execute"
_LEGACY_SWARM_EXECUTE_PLIST = Path.home() / "Library" / "LaunchAgents" / f"{_LEGACY_SWARM_EXECUTE_LABEL}.plist"

_WEEKDAY_NAMES = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun", 0: "Sun"}


def _build_env(
    root: Path,
    *,
    uv_bin: str | None = None,
    webex_bin: str | None = None,
    ssl_cert_file: str | None = None,
) -> tuple[str, dict[str, str]]:
    uv = uv_bin or shutil.which("uv") or "/opt/homebrew/bin/uv"
    webex = webex_bin or find_webex_cli()

    path_parts = [str(Path(uv).parent)]
    if webex:
        wdir = str(Path(webex).parent)
        if wdir not in path_parts:
            path_parts.append(wdir)
    for std in ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"):
        if std not in path_parts:
            path_parts.append(std)

    env_vars = {
        "PATH": ":".join(path_parts),
        "HOME": str(Path.home()),
    }
    ca = ssl_cert_file or os.environ.get("SSL_CERT_FILE")
    if not ca:
        default_ca = root / "benchmarks" / "results" / "raw" / "ca-bundle.pem"
        if default_ca.is_file():
            ca = str(default_ca)
    if ca:
        env_vars["SSL_CERT_FILE"] = ca
    return uv, env_vars


def build_plist(
    portfolio_path: Path,
    *,
    hour: int = 18,
    minute: int = 30,
    repo_root: Path | None = None,
    uv_bin: str | None = None,
    webex_bin: str | None = None,
    ssl_cert_file: str | None = None,
    no_llm: bool = False,
) -> dict:
    """Build a valid macOS launchd LaunchAgent dictionary running Mon–Fri at hour:minute local time."""
    root = (repo_root or ROOT).resolve()
    uv, env_vars = _build_env(root, uv_bin=uv_bin, webex_bin=webex_bin, ssl_cert_file=ssl_cert_file)
    pf = portfolio_path.resolve()

    args = [uv, "run", "niveshak", "watch", "--portfolio", str(pf)]
    if no_llm:
        args.append("--no-llm")

    log_file = str(root / "data" / "watch.log")
    return {
        "Label": LABEL,
        "ProgramArguments": args,
        "WorkingDirectory": str(root),
        "EnvironmentVariables": env_vars,
        # launchd Weekday: 1 = Monday .. 5 = Friday
        "StartCalendarInterval": [{"Weekday": wd, "Hour": int(hour), "Minute": int(minute)} for wd in range(1, 6)],
        "StandardOutPath": log_file,
        "StandardErrorPath": log_file,
        "RunAtLoad": False,
    }


def build_scan_plist(
    portfolio_path: Path | None = None,
    *,
    universe: str = "nifty500",
    cadence: str = "weekly",
    weekday: int = 5,
    day: int = 1,
    hour: int = 19,
    minute: int = 0,
    prefilter: bool | None = None,
    repo_root: Path | None = None,
    uv_bin: str | None = None,
    webex_bin: str | None = None,
    ssl_cert_file: str | None = None,
) -> dict:
    """Build a macOS launchd LaunchAgent plist for weekly or monthly `niveshak scan --notify`."""
    root = (repo_root or ROOT).resolve()
    uv, env_vars = _build_env(root, uv_bin=uv_bin, webex_bin=webex_bin, ssl_cert_file=ssl_cert_file)

    args = [uv, "run", "niveshak", "scan", universe, "--notify"]
    if prefilter is True:
        args.append("--prefilter")
    elif prefilter is False:
        args.append("--no-prefilter")
    if portfolio_path is not None:
        args += ["--portfolio", str(portfolio_path.resolve())]

    cad = cadence.lower().strip()
    if cad == "monthly":
        cal = {"Day": max(1, min(28, int(day))), "Hour": int(hour), "Minute": int(minute)}
    else:
        cal = {"Weekday": int(weekday), "Hour": int(hour), "Minute": int(minute)}

    log_file = str(root / "data" / "scan.log")
    return {
        "Label": SCAN_LABEL,
        "ProgramArguments": args,
        "WorkingDirectory": str(root),
        "EnvironmentVariables": env_vars,
        "StartCalendarInterval": cal,
        "StandardOutPath": log_file,
        "StandardErrorPath": log_file,
        "RunAtLoad": False,
    }


def build_flush_plist(
    *,
    repo_root: Path | None = None,
    uv_bin: str | None = None,
    webex_bin: str | None = None,
    ssl_cert_file: str | None = None,
) -> dict:
    """Build the LaunchAgent plist that retries undelivered Telegram alerts every few minutes, every day."""
    root = (repo_root or ROOT).resolve()
    uv, env_vars = _build_env(root, uv_bin=uv_bin, webex_bin=webex_bin, ssl_cert_file=ssl_cert_file)
    log_file = str(root / "data" / "alerts_flush.log")
    return {
        "Label": FLUSH_LABEL,
        "ProgramArguments": [uv, "run", "niveshak", "flush-alerts"],
        "WorkingDirectory": str(root),
        "EnvironmentVariables": env_vars,
        "StartInterval": FLUSH_INTERVAL_MINUTES * 60,
        "StandardOutPath": log_file,
        "StandardErrorPath": log_file,
        "RunAtLoad": True,
    }


def render_plist_bytes(plist_dict: dict) -> bytes:
    return plistlib.dumps(plist_dict, fmt=plistlib.FMT_XML, sort_keys=True)


def _load_plist(label: str, target: Path, data: dict, schedule_desc: str) -> tuple[Path, bool, str]:
    target.parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "data").mkdir(parents=True, exist_ok=True)
    target.write_bytes(render_plist_bytes(data))

    launchctl = shutil.which("launchctl")
    if not launchctl:
        return target, False, "launchctl not found (non-macOS environment); plist written only."
    domain = f"gui/{os.getuid()}"
    subprocess.run([launchctl, "bootout", f"{domain}/{label}"], capture_output=True, text=True, check=False)
    proc = subprocess.run([launchctl, "bootstrap", domain, str(target)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        return target, False, f"launchctl bootstrap failed ({proc.returncode}): {err}"
    return target, True, f"loaded ({domain}/{label}, {schedule_desc})"


def install_schedule(
    portfolio_path: Path,
    *,
    hour: int = 18,
    minute: int = 30,
    no_llm: bool = False,
    plist_path: Path | None = None,
) -> tuple[Path, bool, str]:
    """Write the daily watch LaunchAgent plist and load it via `launchctl`."""
    target = plist_path or PLIST_PATH
    data = build_plist(portfolio_path, hour=hour, minute=minute, no_llm=no_llm)
    return _load_plist(LABEL, target, data, f"Mon–Fri {hour:02d}:{minute:02d} local time")


def install_scan_schedule(
    portfolio_path: Path | None = None,
    *,
    universe: str = "nifty500",
    cadence: str = "weekly",
    weekday: int = 5,
    day: int = 1,
    hour: int = 19,
    minute: int = 0,
    prefilter: bool | None = None,
    plist_path: Path | None = None,
) -> tuple[Path, bool, str]:
    """Write the weekly/monthly opportunity-scan LaunchAgent plist and load it via `launchctl`."""
    target = plist_path or SCAN_PLIST_PATH
    data = build_scan_plist(
        portfolio_path, universe=universe, cadence=cadence, weekday=weekday, day=day, hour=hour, minute=minute,
        prefilter=prefilter,
    )
    if cadence.lower() == "monthly":
        desc = f"Monthly day {day} at {hour:02d}:{minute:02d} local time ({universe})"
    else:
        desc = f"Weekly {_WEEKDAY_NAMES.get(int(weekday), f'day {weekday}')} {hour:02d}:{minute:02d} local time ({universe})"
    return _load_plist(SCAN_LABEL, target, data, desc)


def install_flush_schedule(*, plist_path: Path | None = None) -> tuple[Path, bool, str]:
    """Write the queued-alert retry LaunchAgent plist and load it via `launchctl`."""
    target = plist_path or FLUSH_PLIST_PATH
    return _load_plist(FLUSH_LABEL, target, build_flush_plist(), f"every {FLUSH_INTERVAL_MINUTES} minutes")


def _uninstall_one(label: str, target: Path) -> tuple[bool, str]:
    launchctl = shutil.which("launchctl")
    if launchctl:
        subprocess.run([launchctl, "bootout", f"gui/{os.getuid()}/{label}"], capture_output=True, text=True, check=False)
    if target.exists():
        target.unlink()
        return True, f"unloaded and removed {target}"
    return True, "not installed (no plist found)"


def uninstall_schedule(plist_path: Path | None = None) -> tuple[bool, str]:
    return _uninstall_one(LABEL, plist_path or PLIST_PATH)


def uninstall_scan_schedule(plist_path: Path | None = None) -> tuple[bool, str]:
    return _uninstall_one(SCAN_LABEL, plist_path or SCAN_PLIST_PATH)


def uninstall_flush_schedule(plist_path: Path | None = None) -> tuple[bool, str]:
    return _uninstall_one(FLUSH_LABEL, plist_path or FLUSH_PLIST_PATH)


def _status_one(label: str, target: Path, log_name: str) -> dict:
    info: dict = {
        "label": label,
        "plist_path": str(target),
        "installed": target.exists(),
        "loaded": False,
        "schedule": None,
        "log_path": str(ROOT / "data" / log_name),
        "log_tail": [],
    }
    if target.exists():
        try:
            d = plistlib.loads(target.read_bytes())
            intervals = d.get("StartCalendarInterval")
            if isinstance(intervals, list) and intervals:
                h, m = intervals[0].get("Hour", 0), intervals[0].get("Minute", 0)
                info["schedule"] = f"Mon–Fri {h:02d}:{m:02d} local time"
            elif isinstance(intervals, dict):
                h, m = intervals.get("Hour", 0), intervals.get("Minute", 0)
                if "Day" in intervals:
                    info["schedule"] = f"Monthly day {intervals['Day']} at {h:02d}:{m:02d} local time"
                elif "Weekday" in intervals:
                    wn = _WEEKDAY_NAMES.get(int(intervals["Weekday"]), str(intervals["Weekday"]))
                    info["schedule"] = f"Weekly {wn} {h:02d}:{m:02d} local time"
            elif d.get("StartInterval"):
                info["schedule"] = f"Every {int(d['StartInterval']) // 60} minutes"
        except Exception:  # noqa: BLE001
            pass
    launchctl = shutil.which("launchctl")
    if launchctl:
        proc = subprocess.run([launchctl, "print", f"gui/{os.getuid()}/{label}"], capture_output=True, text=True, check=False)
        info["loaded"] = proc.returncode == 0
    log_file = Path(info["log_path"])
    if log_file.exists():
        lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
        info["log_tail"] = lines[-10:]
    return info


def schedule_status(plist_path: Path | None = None) -> dict:
    return _status_one(LABEL, plist_path or PLIST_PATH, "watch.log")


def scan_schedule_status(plist_path: Path | None = None) -> dict:
    return _status_one(SCAN_LABEL, plist_path or SCAN_PLIST_PATH, "scan.log")


def flush_schedule_status(plist_path: Path | None = None) -> dict:
    return _status_one(FLUSH_LABEL, plist_path or FLUSH_PLIST_PATH, "alerts_flush.log")


def build_kernel_decide_plist(
    *,
    hour: int = 20,
    minute: int = 0,
    repo_root: Path | None = None,
    uv_bin: str | None = None,
    webex_bin: str | None = None,
    ssl_cert_file: str | None = None,
    no_llm: bool = False,
) -> dict:
    """Build LaunchAgent plist for evening `niveshak kernel decide` (Mon-Fri 20:00 IST)."""
    root = (repo_root or ROOT).resolve()
    uv, env_vars = _build_env(root, uv_bin=uv_bin, webex_bin=webex_bin, ssl_cert_file=ssl_cert_file)
    args = [uv, "run", "niveshak", "kernel", "decide"]
    if no_llm:
        args.append("--no-llm")
    log_file = str(root / "data" / "kernel_decide.log")
    return {
        "Label": KERNEL_DECIDE_LABEL,
        "ProgramArguments": args,
        "WorkingDirectory": str(root),
        "EnvironmentVariables": env_vars,
        "StartCalendarInterval": [{"Weekday": wd, "Hour": int(hour), "Minute": int(minute)} for wd in range(1, 6)],
        "StandardOutPath": log_file,
        "StandardErrorPath": log_file,
        "RunAtLoad": False,
    }


def build_kernel_execute_plist(
    *,
    times: list[tuple[int, int]] | None = None,
    repo_root: Path | None = None,
    uv_bin: str | None = None,
    webex_bin: str | None = None,
    ssl_cert_file: str | None = None,
) -> dict:
    """Build LaunchAgent plist for morning `niveshak kernel execute` (Mon-Fri 09:30, 11:00, 14:00 IST)."""
    root = (repo_root or ROOT).resolve()
    uv, env_vars = _build_env(root, uv_bin=uv_bin, webex_bin=webex_bin, ssl_cert_file=ssl_cert_file)
    slots = times or [(9, 30), (11, 0), (14, 0)]
    intervals = [
        {"Weekday": wd, "Hour": int(h), "Minute": int(m)}
        for wd in range(1, 6)
        for (h, m) in slots
    ]
    log_file = str(root / "data" / "kernel_execute.log")
    return {
        "Label": KERNEL_EXECUTE_LABEL,
        "ProgramArguments": [uv, "run", "niveshak", "kernel", "execute"],
        "WorkingDirectory": str(root),
        "EnvironmentVariables": env_vars,
        "StartCalendarInterval": intervals,
        "StandardOutPath": log_file,
        "StandardErrorPath": log_file,
        "RunAtLoad": False,
    }


def install_kernel_schedules(
    *,
    decide_hour: int = 20,
    decide_minute: int = 0,
    execute_times: list[tuple[int, int]] | None = None,
    no_llm: bool = False,
    decide_plist_path: Path | None = None,
    execute_plist_path: Path | None = None,
) -> tuple[tuple[Path, bool, str], tuple[Path, bool, str]]:
    if decide_plist_path is None and _LEGACY_SWARM_DECIDE_PLIST.exists():
        _uninstall_one(_LEGACY_SWARM_DECIDE_LABEL, _LEGACY_SWARM_DECIDE_PLIST)
    if execute_plist_path is None and _LEGACY_SWARM_EXECUTE_PLIST.exists():
        _uninstall_one(_LEGACY_SWARM_EXECUTE_LABEL, _LEGACY_SWARM_EXECUTE_PLIST)
    slots = execute_times or [(9, 30), (11, 0), (14, 0)]
    d_res = _load_plist(
        KERNEL_DECIDE_LABEL,
        decide_plist_path or KERNEL_DECIDE_PLIST_PATH,
        build_kernel_decide_plist(hour=decide_hour, minute=decide_minute, no_llm=no_llm),
        f"Mon–Fri {decide_hour:02d}:{decide_minute:02d} local time",
    )
    times_lbl = ", ".join(f"{h:02d}:{m:02d}" for h, m in slots)
    e_res = _load_plist(
        KERNEL_EXECUTE_LABEL,
        execute_plist_path or KERNEL_EXECUTE_PLIST_PATH,
        build_kernel_execute_plist(times=slots),
        f"Mon–Fri {times_lbl} local time",
    )
    return d_res, e_res


def uninstall_kernel_schedules(
    *,
    decide_plist_path: Path | None = None,
    execute_plist_path: Path | None = None,
) -> tuple[tuple[bool, str], tuple[bool, str]]:
    if decide_plist_path is None and _LEGACY_SWARM_DECIDE_PLIST.exists():
        _uninstall_one(_LEGACY_SWARM_DECIDE_LABEL, _LEGACY_SWARM_DECIDE_PLIST)
    if execute_plist_path is None and _LEGACY_SWARM_EXECUTE_PLIST.exists():
        _uninstall_one(_LEGACY_SWARM_EXECUTE_LABEL, _LEGACY_SWARM_EXECUTE_PLIST)
    return (
        _uninstall_one(KERNEL_DECIDE_LABEL, decide_plist_path or KERNEL_DECIDE_PLIST_PATH),
        _uninstall_one(KERNEL_EXECUTE_LABEL, execute_plist_path or KERNEL_EXECUTE_PLIST_PATH),
    )


def kernel_schedule_status(
    *,
    decide_plist_path: Path | None = None,
    execute_plist_path: Path | None = None,
) -> dict[str, dict]:
    d_st = _status_one(KERNEL_DECIDE_LABEL, decide_plist_path or KERNEL_DECIDE_PLIST_PATH, "kernel_decide.log")
    e_st = _status_one(KERNEL_EXECUTE_LABEL, execute_plist_path or KERNEL_EXECUTE_PLIST_PATH, "kernel_execute.log")
    target = execute_plist_path or KERNEL_EXECUTE_PLIST_PATH
    if target.exists():
        try:
            d = plistlib.loads(target.read_bytes())
            ivs = d.get("StartCalendarInterval")
            if isinstance(ivs, list) and ivs:
                uniq = sorted({(int(x.get("Hour", 0)), int(x.get("Minute", 0))) for x in ivs})
                e_st["schedule"] = "Mon–Fri " + ", ".join(f"{h:02d}:{m:02d}" for h, m in uniq) + " local time"
        except Exception:  # noqa: BLE001
            pass
    return {"decide": d_st, "execute": e_st}


build_swarm_decide_plist = build_kernel_decide_plist
build_swarm_execute_plist = build_kernel_execute_plist
install_swarm_schedules = install_kernel_schedules
uninstall_swarm_schedules = uninstall_kernel_schedules
swarm_schedule_status = kernel_schedule_status
