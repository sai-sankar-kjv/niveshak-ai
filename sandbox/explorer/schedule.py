"""Staggered macOS launchd LaunchAgent managers for Explorer (21:00, 08:30, 09:33/11:03/14:03 IST).

Shutdown safety: `uninstall_explorer_schedules(self_last=...)` always unloads OTHER plists first and the currently
running plist LAST so `launchctl bootout` never sends SIGTERM to the active process before DB commit & Telegram send.
"""

from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
from pathlib import Path
from typing import Any

from niveshak.config import ROOT
from niveshak.watch.schedule import _build_env

EVENING_LABEL = "com.niveshak.explorer.evening"
PREMARKET_LABEL = "com.niveshak.explorer.premarket"
EXECUTE_LABEL = "com.niveshak.explorer.execute"

ALL_EXPLORER_LABELS = (EVENING_LABEL, PREMARKET_LABEL, EXECUTE_LABEL)


def plist_path_for(label: str, *, launch_agents_dir: Path | None = None) -> Path:
    base = launch_agents_dir or (Path.home() / "Library" / "LaunchAgents")
    return base / f"{label}.plist"


def build_explorer_plists(
    *,
    repo_root: Path | None = None,
    evening_hm: tuple[int, int] = (21, 0),
    premarket_hm: tuple[int, int] = (8, 30),
    execute_times: list[tuple[int, int]] | None = None,
    uv_bin: str | None = None,
    ssl_cert_file: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Build staggered macOS LaunchAgent plists for Explorer (Mon-Fri IST)."""
    root = (repo_root or ROOT).resolve()
    uv, env_vars = _build_env(root, uv_bin=uv_bin, ssl_cert_file=ssl_cert_file)
    exec_slots = execute_times or [(9, 33), (11, 3), (14, 3)]
    log_dir = root / "data" / "sandbox"

    def _base(label: str, subcmd: str, cal: list[dict[str, int]], log_name: str) -> dict[str, Any]:
        lf = str(log_dir / log_name)
        return {
            "Label": label,
            "ProgramArguments": [uv, "run", "python", "-m", "sandbox.explorer", subcmd],
            "WorkingDirectory": str(root),
            "EnvironmentVariables": env_vars,
            "StartCalendarInterval": cal,
            "StandardOutPath": lf,
            "StandardErrorPath": lf,
            "RunAtLoad": False,
        }

    ev_cal = [{"Weekday": wd, "Hour": int(evening_hm[0]), "Minute": int(evening_hm[1])} for wd in range(1, 6)]
    pm_cal = [{"Weekday": wd, "Hour": int(premarket_hm[0]), "Minute": int(premarket_hm[1])} for wd in range(1, 6)]
    ex_cal = [
        {"Weekday": wd, "Hour": int(h), "Minute": int(m)}
        for wd in range(1, 6)
        for (h, m) in exec_slots
    ]
    return {
        EVENING_LABEL: _base(EVENING_LABEL, "evening", ev_cal, "explorer_evening.log"),
        PREMARKET_LABEL: _base(PREMARKET_LABEL, "premarket", pm_cal, "explorer_premarket.log"),
        EXECUTE_LABEL: _base(EXECUTE_LABEL, "execute", ex_cal, "explorer_execute.log"),
    }


def install_explorer_schedules(
    *,
    repo_root: Path | None = None,
    launch_agents_dir: Path | None = None,
    config_path: Path | None = None,
) -> dict[str, tuple[Path, bool, str]]:
    """Write and bootstrap Explorer's 3 staggered LaunchAgents reading times from `sandbox/explorer/config.yaml`."""
    from sandbox.explorer.store import load_explorer_config

    scfg = (load_explorer_config(config_path).get("schedule") or {})
    ev_hm = tuple(scfg.get("evening") or (21, 0))
    pm_hm = tuple(scfg.get("premarket") or (8, 30))
    ex_slots = [tuple(x) for x in (scfg.get("execute_times") or [(9, 33), (11, 3), (14, 3)])]
    plists = build_explorer_plists(
        repo_root=repo_root,
        evening_hm=(int(ev_hm[0]), int(ev_hm[1])),
        premarket_hm=(int(pm_hm[0]), int(pm_hm[1])),
        execute_times=[(int(h), int(m)) for h, m in ex_slots],
    )
    (Path(repo_root or ROOT) / "data" / "sandbox").mkdir(parents=True, exist_ok=True)
    launchctl = shutil.which("launchctl")
    domain = f"gui/{os.getuid()}"
    out: dict[str, tuple[Path, bool, str]] = {}

    for label, data in plists.items():
        target = plist_path_for(label, launch_agents_dir=launch_agents_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(plistlib.dumps(data, fmt=plistlib.FMT_XML, sort_keys=True))
        if not launchctl:
            out[label] = (target, False, "launchctl not found; plist written only")
            continue
        subprocess.run([launchctl, "bootout", f"{domain}/{label}"], capture_output=True, text=True, check=False)
        proc = subprocess.run([launchctl, "bootstrap", domain, str(target)], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            out[label] = (target, False, f"bootstrap failed ({proc.returncode}): {err}")
        else:
            out[label] = (target, True, f"loaded ({domain}/{label})")
    return out


def uninstall_explorer_schedules(
    self_last: str | None = None,
    *,
    launch_agents_dir: Path | None = None,
    bootout_fn=None,
) -> list[tuple[str, bool, str]]:
    """Unload & delete all Explorer LaunchAgents, ordering `self_last` VERY LAST to avoid premature self-SIGTERM."""
    ordered = [lbl for lbl in ALL_EXPLORER_LABELS if lbl != self_last]
    if self_last and self_last in ALL_EXPLORER_LABELS:
        ordered.append(self_last)

    launchctl = shutil.which("launchctl")
    domain = f"gui/{os.getuid()}"
    results: list[tuple[str, bool, str]] = []

    for label in ordered:
        target = plist_path_for(label, launch_agents_dir=launch_agents_dir)
        if target.exists():
            target.unlink()
        if bootout_fn is not None:
            bootout_fn(label)
            results.append((label, True, "unloaded (custom hook)"))
        elif launchctl:
            subprocess.run([launchctl, "bootout", f"{domain}/{label}"], capture_output=True, text=True, check=False)
            results.append((label, True, f"booted out {domain}/{label}"))
        else:
            results.append((label, True, "plist removed (no launchctl)"))
    return results


def explorer_schedule_status(*, launch_agents_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    status: dict[str, dict[str, Any]] = {}
    for label in ALL_EXPLORER_LABELS:
        p = plist_path_for(label, launch_agents_dir=launch_agents_dir)
        status[label] = {"installed": p.exists(), "plist": str(p)}
    return status
