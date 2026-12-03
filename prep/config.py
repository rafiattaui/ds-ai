"""Config loading, seeding, and run headers shared by every pipeline step."""

from __future__ import annotations

import json
import platform
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml


def load_config(path: str | Path, subsample: int | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if subsample is not None:
        cfg["data"]["subsample"] = subsample
    return cfg


def data_dir(cfg: dict) -> Path:
    """data/full for the whole corpus, data/sub<N> for a dev subsample, so runs never clobber each other."""
    n = cfg["data"].get("subsample")
    d = Path(cfg["data"]["root"]) / (f"sub{n}" if n else "full")
    d.mkdir(parents=True, exist_ok=True)
    return d


def set_seed(seed: int) -> np.random.Generator:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
    return np.random.default_rng(seed)


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_header(cfg: dict, step: str, **extra) -> dict:
    return {
        "step": step,
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "machine": platform.machine(),  # architecture only; no hostname (the repo is public)
        "config": cfg,
        **extra,
    }


def write_meta(path: Path, header: dict) -> None:
    path.write_text(json.dumps(header, indent=2, default=str), encoding="utf-8")
