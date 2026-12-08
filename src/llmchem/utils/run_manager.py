"""Shared run-directory + manifest management.

Every runner script in `runners/` should create its output directory through
this module rather than rolling its own path logic, so that every run in
`runs/` is discoverable, self-documenting, and reproducible from its manifest
alone (git commit, resolved config, seed, host info, timing) without needing
to read the experiment log.

Layout produced for one run:

    runs/<experiment>/<run_id>/
        manifest.json     # what/when/how — see RunManager.finish()
        config.snapshot.yaml
        logs/run.log
        raw/               # large per-item generations, if any
        results.jsonl      # one JSON object per scored item (the common case)
        figures/

`<run_id>` is `{UTC timestamp}_{short git hash}_{slug}` so runs sort
chronologically and are traceable to the exact code that produced them.
"""

from __future__ import annotations

import json
import logging
import platform
import socket
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNS_ROOT = REPO_ROOT / "runs"


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        commit = out.stdout.strip()
        return commit if commit else "no-git"
    except Exception:
        return "no-git"


def _git_dirty() -> bool:
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return bool(out.stdout.strip())
    except Exception:
        return False


def _slugify(text: str) -> str:
    keep = [c.lower() if c.isalnum() else "-" for c in text]
    slug = "".join(keep)
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug.strip("-")


def new_run_dir(experiment: str, slug: str = "") -> Path:
    """Allocate `runs/<experiment>/<run_id>/` (with logs/raw/figures subdirs) and
    return its path. Does not write the manifest — see RunManager for that.
    """
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    commit = _git_commit()
    parts = [ts, commit]
    if slug:
        parts.append(_slugify(slug))
    run_id = "_".join(parts)

    run_dir = RUNS_ROOT / _slugify(experiment) / run_id
    for sub in ("logs", "raw", "figures"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    return run_dir


@dataclass
class RunManager:
    """Context-manager-friendly wrapper around one run directory.

    Example
    -------
        with RunManager("intervention_sweep", config=cfg, slug=cfg.model) as run:
            run.log.info("starting sweep")
            ...
            run.write_jsonl("results.jsonl", records)
        # manifest.json is written automatically on exit, success or failure.
    """

    experiment: str
    config: dict[str, Any] = field(default_factory=dict)
    slug: str = ""
    notes: str = ""

    run_dir: Path = field(init=False)
    log: logging.Logger = field(init=False)
    _start: datetime = field(init=False)
    _status: str = field(init=False, default="running")
    _error: str | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.run_dir = new_run_dir(self.experiment, self.slug)
        self._start = datetime.now(UTC)

        self.log = logging.getLogger(f"llmchem.run.{self.run_dir.name}")
        self.log.setLevel(logging.INFO)
        handler = logging.FileHandler(self.run_dir / "logs" / "run.log")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        self.log.addHandler(handler)
        stream = logging.StreamHandler(sys.stdout)
        stream.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        self.log.addHandler(stream)

        if self.config:
            self._write_yaml_snapshot()

        self.log.info("run started: %s", self.run_dir)

    # -- convenience I/O ----------------------------------------------------

    def path(self, *parts: str) -> Path:
        return self.run_dir.joinpath(*parts)

    def write_jsonl(self, name: str, records: list[dict[str, Any]]) -> Path:
        out = self.path(name)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w") as f:
            for rec in records:
                f.write(json.dumps(rec, default=str) + "\n")
        return out

    def write_json(self, name: str, obj: Any) -> Path:
        out = self.path(name)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w") as f:
            json.dump(obj, f, indent=2, default=str)
        return out

    def _write_yaml_snapshot(self) -> None:
        try:
            import yaml

            with (self.run_dir / "config.snapshot.yaml").open("w") as f:
                yaml.safe_dump(self.config, f, sort_keys=False)
        except ImportError:
            with (self.run_dir / "config.snapshot.json").open("w") as f:
                json.dump(self.config, f, indent=2, default=str)

    # -- lifecycle ------------------------------------------------------------

    def _host_info(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": platform.python_version(),
        }
        try:
            import torch

            info["torch"] = torch.__version__
            info["cuda_available"] = torch.cuda.is_available()
            if torch.cuda.is_available():
                info["gpu"] = torch.cuda.get_device_name(0)
        except ImportError:
            pass
        return info

    @staticmethod
    def _models_info() -> list[dict[str, Any]]:
        """The models loaded through `llmchem.models.hf.load_model` in this process: Hub id, the
        revision asked for and the commit actually loaded. Read from `sys.modules`, so a run that
        loaded no model does not import torch or transformers just to write its manifest."""
        module = sys.modules.get("llmchem.models.hf")
        if module is None:
            return []
        try:
            return list(module.loaded_models())
        except Exception:  # noqa: BLE001 -- bookkeeping must never fail a run
            return []

    def finish(self, status: str = "success", extra: dict[str, Any] | None = None) -> Path:
        self._status = status
        end = datetime.now(UTC)
        manifest = {
            "experiment": self.experiment,
            "run_id": self.run_dir.name,
            "status": self._status,
            "error": self._error,
            "started_at": self._start.isoformat(),
            "finished_at": end.isoformat(),
            "duration_seconds": (end - self._start).total_seconds(),
            "git_commit": _git_commit(),
            "git_dirty": _git_dirty(),
            "host": self._host_info(),
            "models": self._models_info(),
            "notes": self.notes,
            "extra": extra or {},
        }
        with (self.run_dir / "manifest.json").open("w") as f:
            json.dump(manifest, f, indent=2, default=str)
        self.log.info(
            "run finished: status=%s duration=%.1fs", status, manifest["duration_seconds"]
        )
        try:  # best-effort phone alert (failure always; success only if long); never raises
            from llmchem.utils.notify import notify_run_finished

            notify_run_finished(
                self.experiment,
                self.run_dir.name,
                status,
                manifest["duration_seconds"],
                self._error,
            )
        except Exception:  # noqa: BLE001 -- a notification problem must never fail a run
            pass
        for h in list(self.log.handlers):
            h.close()
            self.log.removeHandler(h)
        return self.run_dir / "manifest.json"

    # -- context manager protocol --------------------------------------------

    def __enter__(self) -> RunManager:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc is not None:
            self._error = f"{exc_type.__name__}: {exc}"
            self.finish(status="failed")
            return False
        self.finish(status="success")
        return False


@contextmanager
def run(
    experiment: str, config: dict[str, Any] | None = None, slug: str = ""
) -> Iterator[RunManager]:
    """Functional alias for `with RunManager(...) as run:`."""
    mgr = RunManager(experiment=experiment, config=config or {}, slug=slug)
    try:
        yield mgr
    except Exception as e:
        mgr._error = f"{type(e).__name__}: {e}"
        mgr.finish(status="failed")
        raise
    else:
        mgr.finish(status="success")
