"""Shared manifest writer for experiment reproducibility.

Every experiment script writes a JSON sidecar next to its CSV outputs with
the git hash, UTC timestamp, full parameter set, and seeds, so any result
file can be traced back to the exact code + config that produced it.
"""

from __future__ import annotations

import datetime
import json
import subprocess
from pathlib import Path
from typing import Any


def git_hash(repo_root: Path | None = None) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root) if repo_root else None,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def write_manifest(
    output_path: str | Path,
    params: dict[str, Any],
    seeds: list[int] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    output_path = Path(output_path)
    manifest = {
        "output": output_path.name,
        "git_hash": git_hash(output_path.parent),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "params": params,
        "seeds": seeds,
    }
    if extra:
        manifest.update(extra)
    manifest_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    return manifest_path
